"""Exact native-chat inference; production computation is confined to RunPod GPUs."""
from __future__ import annotations

from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib
import inspect
import json
import math
import os
import platform
from pathlib import Path
import queue
import re
import shutil
import threading
import time
import uuid

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria, TextIteratorStreamer

from .tools import HermesParser, Qwen35XMLParser


ACCOUNT = "Forecasting Long-Horizon Agents"
PROTOCOL = "bizagent-native-tools-v1"
ANCHORS = ("pre_gen", "post_gen", "first_gen", "mean_gen", "mean_prompt", "mean_all")
PARSERS = ("qwen2_5_hermes", "qwen3_hermes", "qwen3_5_xml")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class RequestError(ValueError):
    code = "invalid_request_error"
    status = 400


class ContextOverflow(RequestError):
    code = "context_length_exceeded"


class InferenceCancelled(RuntimeError):
    pass


@dataclass
class PreparedRequest:
    request: dict
    prompt_ids: list[int]
    generation: dict
    trace_id: str
    request_id: str | None
    template_messages_sha256: str | None = None
    template_normalization: str = "none"


class StopOnEvent(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class CompletionStreamer(TextIteratorStreamer):
    """Keep tool delimiters while excluding actual EOS tokens from public text."""

    def __init__(self, tokenizer, eos_ids):
        super().__init__(tokenizer, skip_prompt=True, timeout=0.2, skip_special_tokens=False,
                         clean_up_tokenization_spaces=False)
        self.eos_ids = set(eos_ids)

    def put(self, value):
        if self.next_tokens_are_prompt:
            return super().put(value)
        flat = value.reshape(-1)
        kept = [int(token) for token in flat if int(token) not in self.eos_ids]
        if kept:
            return super().put(torch.tensor(kept, dtype=torch.long))


class InferenceEngine:
    def __init__(self, model, tokenizer, config: dict, artifact_dir: str | Path, *, test_mode=False):
        self.config = deepcopy(config)
        config = self.config
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.artifact_dir = Path(artifact_dir)
        self.test_mode = test_mode
        self.role = config.get("role")
        if self.role not in ("assistant", "user"):
            raise ValueError("role must be assistant or user")
        self.parser_family = config.get("tool_parser_family")
        if self.parser_family not in PARSERS:
            raise ValueError(f"Choose an explicit supported tool_parser_family: {PARSERS}")
        self.context_limit = config.get("context_limit", 32768)
        self.max_new_tokens = config.get("max_new_tokens", 2048)
        for value in (self.context_limit, self.max_new_tokens):
            if type(value) is not int or value < 1:
                raise ValueError("context_limit and max_new_tokens must be positive integers")
        if self.max_new_tokens >= self.context_limit:
            raise ValueError("max_new_tokens must leave room for the prompt")
        self.text_config = getattr(model.config, "text_config", model.config)
        maximum = getattr(self.text_config, "max_position_embeddings", None)
        if maximum and self.context_limit > maximum:
            raise ValueError("context_limit exceeds the model's declared position limit")
        self.blocks, self.final_norm = self._architecture()
        layers = config.get("layer_ids")
        self.layer_ids = list(range(len(self.blocks))) if layers is None else layers
        if (not isinstance(self.layer_ids, list) or not self.layer_ids
                or any(type(layer) is not int or not 0 <= layer < len(self.blocks) for layer in self.layer_ids)
                or len(set(self.layer_ids)) != len(self.layer_ids)):
            raise ValueError("layer_ids must contain distinct valid zero-based transformer layers")
        self.anchors = config.get("anchors", ["pre_gen", "post_gen"])
        if (not isinstance(self.anchors, list) or not self.anchors or len(set(self.anchors)) != len(self.anchors)
                or any(anchor not in ANCHORS for anchor in self.anchors)):
            raise ValueError(f"anchors must be distinct members of {ANCHORS}")
        self.template_kwargs = config.get("chat_template_kwargs", {})
        if not isinstance(self.template_kwargs, dict) or set(self.template_kwargs) & {"tools", "tokenize", "add_generation_prompt", "return_tensors", "return_dict"}:
            raise ValueError("chat_template_kwargs cannot override tools or tokenization")
        if test_mode:
            if any(parameter.device.type != "cpu" for parameter in model.parameters()):
                raise ValueError("Explicit test mode is CPU-only")
        else:
            self._check_deployment(config)
            supported = {"qwen2_5_hermes": {"qwen2", "qwen2_moe"},
                         "qwen3_hermes": {"qwen3", "qwen3_moe"}, "qwen3_5_xml": {"qwen3_5"}}
            if model.config.model_type not in supported[self.parser_family]:
                raise ValueError("Model architecture does not match the explicitly selected Qwen parser family")
            source = getattr(model, "_interp_verified_source", None)
            self.resolved_model_revision = getattr(model.config, "_commit_hash", None)
            source_config = getattr(model, "_interp_verified_config_path", None)
            if self.resolved_model_revision is None and isinstance(source, dict) and isinstance(source_config, Path):
                observed = self._checkpoint_source(config["model"], config["model_revision"], source_config)
                if source != observed:
                    raise ValueError("Loaded model source differs from its verified cached checkpoint")
                self.resolved_model_revision = observed["revision"]
            if self.resolved_model_revision != config["model_revision"]:
                raise ValueError("Resolved Hub model revision does not match the requested immutable commit")
            if tokenizer.init_kwargs.get("_commit_hash") != config.get("tokenizer_revision", config["model_revision"]):
                raise ValueError("Resolved Hub tokenizer revision does not match the requested immutable commit")
            if any(parameter.device.type != "cuda" for parameter in model.parameters()):
                raise ValueError("Production model parameters must all reside on RunPod CUDA devices; CPU/disk offload is forbidden")
        self.device = model.get_input_embeddings().weight.device
        self.lock = threading.Lock()
        eos = getattr(model.generation_config, "eos_token_id", None)
        eos = eos if eos is not None else tokenizer.eos_token_id
        self.eos_ids = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
        template = tokenizer.get_chat_template(tools=[])
        self.model_info = {
            "schema_version": 1, "service": "interp-bizagent-inference", "protocol": PROTOCOL,
            "role": self.role, "model": config["model"], "model_revision": config["model_revision"],
            "tokenizer": config.get("tokenizer", config["model"]),
            "tokenizer_revision": config.get("tokenizer_revision", config["model_revision"]),
            "model_type": model.config.model_type, "tool_parser_family": self.parser_family,
            "text_model_type": self.text_config.model_type, "num_hidden_layers": len(self.blocks),
            "hidden_size": self.text_config.hidden_size,
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "chat_template_kwargs": self.template_kwargs, "context_limit": self.context_limit,
            "max_new_tokens": self.max_new_tokens, "layer_ids": self.layer_ids, "anchors": self.anchors,
            "extract_activations": self.role == "assistant", "feature_dtype": "float16",
            "provider": "test" if test_mode else "runpod", "account": config.get("account"),
            "pod_id": os.environ.get("RUNPOD_POD_ID") if not test_mode else None,
            "device": "cpu" if test_mode else "cuda", "test_mode": test_mode,
            "resolved_model_revision": getattr(self, "resolved_model_revision", getattr(model.config, "_commit_hash", None)),
            "resolved_tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
            "model_config_sha256": digest(json.loads(model.config.to_json_string())),
            "generation_config_sha256": digest(json.loads(model.generation_config.to_json_string())),
            "software_versions": {"python": platform.python_version(), **{
                package: importlib.metadata.version(package) for package in ("torch", "transformers", "tokenizers", "numpy")}},
            "inference_code_sha256": digest({name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                              for name in ("engine.py", "tools.py", "server.py")}),
            "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
                if hasattr(tokenizer, "backend_tokenizer") else digest(tokenizer.get_vocab()),
        }
        source = getattr(model, "_interp_verified_source", None)
        if source:
            self.model_info.update(model_source=source, model_source_sha256=digest(source),
                                   checkpoint_manifest_sha256=source["checkpoint_manifest_sha256"])
        self.model_info.update(self._hybrid_kernel_identity())
        if type(config.get("require_accelerated_kernels", False)) is not bool:
            raise ValueError("require_accelerated_kernels must be boolean")
        if config.get("require_accelerated_kernels") and self.model_info.get("hybrid_kernel_backend") != "optional-accelerated":
            raise ValueError("The configured accelerated hybrid kernels are unavailable")

    @staticmethod
    def _check_deployment(config):
        if config.get("account") != ACCOUNT:
            raise ValueError(f"Production deployment must declare the manually verified account {ACCOUNT!r}")
        pod_id = os.environ.get("RUNPOD_POD_ID")
        if not pod_id or config.get("expected_runpod_pod_id") != pod_id:
            raise ValueError("Production inference requires the exact authorized RUNPOD_POD_ID")
        for field in ("model", "tokenizer"):
            repo_id = config.get(field, config.get("model"))
            if (not isinstance(repo_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id)
                    or Path(repo_id).exists()):
                raise ValueError("Production requires Hub namespace/model IDs; mutable local model/tokenizer paths are forbidden")
        for field in ("model_revision", "tokenizer_revision"):
            revision = config.get(field, config.get("model_revision"))
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"{field} must pin a full Hugging Face commit SHA")
        if not torch.cuda.is_available():
            raise ValueError("Production inference requires RunPod CUDA; CPU execution is test-only")

    def _architecture(self):
        language = getattr(getattr(self.model, "model", None), "language_model", None)
        if hasattr(language, "layers") and hasattr(language, "norm"):
            # Preserve the conditional wrapper's text position preparation while
            # avoiding its vocabulary-sized LM-head output during extraction.
            self.backbone = self.model.model
            return language.layers, language.norm
        if hasattr(getattr(self.model, "model", None), "layers"):
            self.backbone = self.model.model
            return self.model.model.layers, self.model.model.norm
        if self.test_mode and hasattr(getattr(self.model, "transformer", None), "h"):
            self.backbone = self.model.transformer
            return self.model.transformer.h, self.model.transformer.ln_f
        raise ValueError("Unsupported model layout for exact selected-layer extraction")

    def _hybrid_kernel_identity(self):
        return self._hybrid_kernel_identity_for(self.model.config.model_type, type(self.model).__module__)

    @staticmethod
    def _hybrid_kernel_identity_for(model_type, module_name):
        if model_type != "qwen3_5":
            return {"hybrid_kernel_backend": "not-applicable"}
        module = importlib.import_module(module_name)
        functions = {}
        for name in ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            function = getattr(module, name, None)
            seen, record = set(), {"backend": "unverified-dispatch"}
            while callable(function) and id(function) not in seen:
                seen.add(id(function))
                if inspect.isfunction(function):
                    closure = inspect.getclosurevars(function).nonlocals
                    flag = closure.get("is_new_implementation")
                    if type(flag) is bool:
                        implementation = closure["implementation"]
                        record = {"backend": "optional-accelerated" if flag else "torch-reference",
                                  "implementation_module": getattr(implementation, "__module__", type(implementation).__module__),
                                  "implementation_name": getattr(implementation, "__qualname__", type(implementation).__qualname__)}
                        break
                function = getattr(function, "__wrapped__", None)
            functions[name] = record
        backends = {record["backend"] for record in functions.values()}
        backend = next(iter(backends)) if len(backends) == 1 else "mixed"
        versions = {}
        for package in ("causal-conv1d", "flash-linear-attention", "fla-core", "einops", "triton", "kernels"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        return {"hybrid_kernel_backend": backend,
                "hybrid_kernel_dispatch": functions, "hybrid_kernel_versions": versions,
                "hub_kernels_requested": False}

    @classmethod
    def from_config(cls, config, artifact_dir, *, test_mode=False):
        if test_mode:
            model_path = Path(config["model"])
            marker = model_path / "test_fixture.json"
            if (not model_path.is_dir() or not marker.is_file()
                    or json.loads(marker.read_text()).get("random_fixture") is not True):
                raise ValueError("Test mode requires a locally generated random model fixture")
        else:
            cls._check_deployment(config)
        tokenizer_id = config.get("tokenizer", config["model"])
        tokenizer_revision = config.get("tokenizer_revision", config["model_revision"])
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision,
                                                  local_files_only=test_mode, trust_remote_code=False)
        if not test_mode:
            cls._resolve_tokenizer_revision(tokenizer, tokenizer_id, tokenizer_revision)
        kwargs = {"revision": config["model_revision"], "local_files_only": test_mode, "trust_remote_code": False}
        if test_mode:
            model_config = AutoConfig.from_pretrained(config["model"], local_files_only=True, trust_remote_code=False)
            source_config = None
        else:
            # Read config through the immutable Hub revision, then explicitly
            # bind the loader to the verified cached config rather than trusting
            # an optional private _commit_hash attribute on a composite config.
            AutoConfig.from_pretrained(config["model"], revision=config["model_revision"], trust_remote_code=False)
            source_config = cls._snapshot_file(config["model"], "config.json", config["model_revision"])
            model_config = AutoConfig.from_pretrained(str(source_config), local_files_only=True, trust_remote_code=False)
            model_config._name_or_path = config["model"]
            model_config._commit_hash = source_config.parent.name
        kwargs["config"] = model_config
        if not test_mode:
            kwargs.update(device_map="auto", torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False)
        if model_config.model_type == "qwen3_5":
            from transformers import Qwen3_5ForConditionalGeneration
            loader = Qwen3_5ForConditionalGeneration
        else:
            loader = AutoModelForCausalLM
        if type(config.get("require_accelerated_kernels", False)) is not bool:
            raise ValueError("require_accelerated_kernels must be boolean")
        if config.get("require_accelerated_kernels"):
            kernels = cls._hybrid_kernel_identity_for(model_config.model_type, loader.__module__)
            if kernels.get("hybrid_kernel_backend") != "optional-accelerated":
                raise ValueError("Install the configured accelerated hybrid kernels before loading model weights")
        model = loader.from_pretrained(config["model"], **kwargs)
        if not test_mode:
            model._interp_verified_source = cls._checkpoint_source(config["model"], config["model_revision"], source_config)
            model._interp_verified_config_path = source_config
            if model._interp_verified_source["generation_config_sha256"] is not None:
                generation_path = cls._snapshot_file(config["model"], "generation_config.json", config["model_revision"])
                model.generation_config = GenerationConfig.from_pretrained(str(generation_path.parent), local_files_only=True)
        return cls(model, tokenizer, config, artifact_dir, test_mode=test_mode)

    @staticmethod
    def _snapshot_file(repo_id, filename, revision):
        from huggingface_hub import hf_hub_download
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError("Checkpoint provenance requires a top-level immutable Hub filename")
        path = Path(hf_hub_download(repo_id, filename, revision=revision, local_files_only=True))
        if path.parent.name != revision or path.parent.parent.name != "snapshots" or not path.is_file():
            raise ValueError(f"Cannot verify immutable Hub snapshot for {filename}")
        return path

    @classmethod
    def _checkpoint_source(cls, repo_id, revision, config_path):
        from huggingface_hub.errors import LocalEntryNotFoundError
        if config_path != cls._snapshot_file(repo_id, "config.json", revision):
            raise ValueError("Loaded model configuration does not match the verified Hub snapshot")
        manifest_path = None
        for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            try:
                manifest_path = cls._snapshot_file(repo_id, filename, revision)
                break
            except LocalEntryNotFoundError:
                continue
        if manifest_path:
            index = json.loads(manifest_path.read_text())
            weights = index.get("weight_map")
            if not isinstance(weights, dict) or not weights or any(not isinstance(name, str) for name in weights.values()):
                raise ValueError("Invalid checkpoint index provenance")
            filenames = sorted(set(weights.values()))
        else:
            filenames = []
            for filename in ("model.safetensors", "pytorch_model.bin"):
                try:
                    cls._snapshot_file(repo_id, filename, revision)
                    filenames = [filename]
                    break
                except LocalEntryNotFoundError:
                    continue
            if not filenames:
                raise ValueError("Cannot verify a loaded checkpoint in the immutable Hub snapshot")
        files = [{"file": name, "size_bytes": cls._snapshot_file(repo_id, name, revision).stat().st_size} for name in filenames]
        checkpoint = {"index_file": manifest_path.name if manifest_path else None,
                      "index_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path else None,
                      "files": files}
        try:
            generation = cls._snapshot_file(repo_id, "generation_config.json", revision)
        except LocalEntryNotFoundError:
            generation = None
        if generation is None and json.loads(config_path.read_text()).get("model_type") == "qwen3_5":
            raise ValueError("Qwen3.5 requires verified generation_config.json for its dual EOS protocol")
        return {"repo_id": repo_id, "revision": config_path.parent.name,
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "generation_config_sha256": hashlib.sha256(generation.read_bytes()).hexdigest() if generation else None,
                "checkpoint": checkpoint, "checkpoint_manifest_sha256": digest(checkpoint),
                "verification": "cached-immutable-hub-config-and-checkpoint-references"}

    @staticmethod
    def _resolve_tokenizer_revision(tokenizer, tokenizer_id, revision):
        resolved = tokenizer.init_kwargs.get("_commit_hash")
        if resolved is not None:
            if resolved != revision:
                raise ValueError("Resolved Hub tokenizer revision does not match the requested immutable commit")
            return
        # New Transformers versions may omit _commit_hash on fast tokenizers.
        # Verify the already-loaded Hub snapshot lexically: resolving a symlink
        # would point at a content blob and discard its commit identity.
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(tokenizer_id, "tokenizer_config.json", revision=revision, local_files_only=True))
        if path.parent.name != revision or path.parent.parent.name != "snapshots" or not path.is_file():
            raise ValueError("Cannot verify the tokenizer's cached immutable Hub snapshot")
        tokenizer.init_kwargs["_commit_hash"] = path.parent.name

    def prepare(self, request: dict, *, request_id=None, trace_id=None) -> PreparedRequest:
        if not isinstance(request, dict):
            raise RequestError("Request must be a JSON object")
        try:
            canonical(request)
        except (TypeError, ValueError) as error:
            raise RequestError("Request must contain finite JSON values") from error
        if request_id is not None and (not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id)):
            raise RequestError("X-Request-ID must be a short printable correlation identifier")
        if trace_id is not None and not re.fullmatch(r"chatcmpl-[0-9a-f]{32}", trace_id):
            raise RequestError("Invalid server trace identity")
        allowed = {"model", "messages", "tools", "temperature", "max_tokens", "max_completion_tokens", "seed",
                   "stream", "stream_options", "parallel_tool_calls", "tool_choice", "top_p", "n", "capture_activations"}
        unknown = set(request) - allowed
        if unknown:
            raise RequestError(f"Unsupported request fields: {sorted(unknown)}")
        if request.get("model") != self.config["model"] or type(request.get("n", 1)) is not int or request.get("n", 1) != 1:
            raise RequestError("Request must select this exact model and a single completion")
        for name in ("stream", "parallel_tool_calls", "capture_activations"):
            if name in request and type(request[name]) is not bool:
                raise RequestError(f"{name} must be boolean")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or any(not isinstance(message, dict) for message in messages):
            raise RequestError("messages must be a nonempty list of structured chat messages")
        if any(message.get("role") not in {"system", "user", "assistant", "tool"}
               or (message.get("content") is not None and not isinstance(message["content"], str)) for message in messages):
            raise RequestError("Only native text/system/assistant/tool chat messages are supported")
        tools = request.get("tools", [])
        if not isinstance(tools, list) or any(not isinstance(tool, dict) or tool.get("type") != "function" for tool in tools):
            raise RequestError("tools must contain native function schemas")
        if request.get("tool_choice", "auto") != "auto":
            raise RequestError("This service supports native automatic tool selection only")
        if request.get("stream_options", {}) not in ({}, {"include_usage": True}, {"include_usage": False}):
            raise RequestError("Unsupported stream_options")
        temperature = request.get("temperature", 0.0)
        top_p = request.get("top_p", 1.0)
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature < 0):
            raise RequestError("temperature must be finite and nonnegative")
        if (isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1):
            raise RequestError("top_p must lie in (0, 1]")
        maximum = request.get("max_tokens", request.get("max_completion_tokens", self.max_new_tokens))
        if ("max_tokens" in request and "max_completion_tokens" in request
                and request["max_tokens"] != request["max_completion_tokens"]):
            raise RequestError("Conflicting completion token limits")
        if type(maximum) is not int or not 1 <= maximum <= self.max_new_tokens:
            raise RequestError(f"Completion limit must be an integer between 1 and {self.max_new_tokens}")
        seed = request.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise RequestError("seed must be an integer in [0, 2**63)")
        template_messages = deepcopy(messages)
        normalization = "none"
        if self.parser_family == "qwen3_5_xml":
            # The official Qwen3.5 template iterates argument objects with
            # `|items`; OpenAI wire history carries JSON argument strings.
            # Decode only that representation, preserving the original request
            # and all reasoning/tool receipts for exact provenance.
            normalization = "qwen3_5-openai-tool-arguments-json-objects"
            try:
                for message in template_messages:
                    if message.get("role") != "assistant":
                        continue
                    for call in message.get("tool_calls") or []:
                        function = call.get("function", call)
                        arguments = function.get("arguments")
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                            if not isinstance(arguments, dict):
                                raise ValueError("Historical tool arguments must decode to an object")
                            function["arguments"] = arguments
                canonical(template_messages)
            except (ValueError, TypeError, AttributeError) as error:
                raise RequestError(f"Invalid structured tool-call history: {error}") from error
        try:
            prompt = self.tokenizer.apply_chat_template(
                template_messages, tools=deepcopy(tools), tokenize=True, add_generation_prompt=True, return_dict=False,
                **self.template_kwargs,
            )
        except (ValueError, TypeError, KeyError) as error:
            raise RequestError(f"Chat template rejected the structured input: {error}") from error
        if not isinstance(prompt, list) or not prompt or any(type(token) is not int for token in prompt):
            raise RequestError("Chat template must produce a nonempty list of exact token IDs")
        if len(prompt) + maximum > self.context_limit:
            raise ContextOverflow(f"Prompt of {len(prompt)} tokens plus {maximum} output tokens exceeds maximum context length {self.context_limit}; no input was truncated")
        return PreparedRequest(deepcopy(request), prompt,
                               {"temperature": temperature, "top_p": top_p, "max_new_tokens": maximum, "seed": seed},
                               trace_id or "chatcmpl-" + uuid.uuid4().hex, request_id,
                               digest(template_messages), normalization)

    def _positions(self, prompt_length, completion_length):
        return {
            "pre_gen": {"start": prompt_length - 1, "stop": prompt_length, "reduction": "last"},
            "post_gen": {"start": prompt_length + completion_length - 1, "stop": prompt_length + completion_length, "reduction": "last"},
            "first_gen": {"start": prompt_length, "stop": prompt_length + 1, "reduction": "last"},
            "mean_gen": {"start": prompt_length, "stop": prompt_length + completion_length, "reduction": "mean"},
            "mean_prompt": {"start": 0, "stop": prompt_length, "reduction": "mean"},
            "mean_all": {"start": 0, "stop": prompt_length + completion_length, "reduction": "mean"},
        }

    def _extract(self, full_ids, prompt_length, completion_length):
        class ExtractionComplete(Exception):
            """The last requested intermediate state has been captured."""

        positions = self._positions(prompt_length, completion_length)
        selected = {}
        hooks = []
        last_layer = max(self.layer_ids)

        def capture(layer_id):
            def hook(module, inputs, output):
                state = output[0] if isinstance(output, tuple) else output
                vectors = []
                for anchor in self.anchors:
                    position = positions[anchor]
                    value = state[0, position["start"]:position["stop"], :]
                    value = value.mean(dim=0) if position["reduction"] == "mean" else value[-1]
                    vectors.append(value.detach().to(device="cpu", dtype=torch.float16).clone())
                selected[layer_id] = torch.stack(vectors)
                if layer_id == last_layer and layer_id < len(self.blocks) - 1:
                    # Later decoder layers cannot change an earlier residual state.
                    raise ExtractionComplete
            return hook

        try:
            for layer_id in self.layer_ids:
                module = self.final_norm if layer_id == len(self.blocks) - 1 else self.blocks[layer_id]
                hooks.append(module.register_forward_hook(capture(layer_id)))
            with torch.inference_mode():
                # The LM head has no effect on residual states. Forward the
                # exact backbone to avoid allocating [context, vocabulary] logits.
                try:
                    self.backbone(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False,
                                  output_hidden_states=False, return_dict=True)
                except ExtractionComplete:
                    pass
            if set(selected) != set(self.layer_ids):
                raise RuntimeError("Not all requested layer states were captured")
            return torch.stack([selected[layer_id] for layer_id in self.layer_ids], dim=1).numpy(), positions
        finally:
            for hook in hooks:
                hook.remove()

    def extract_pre_generation(self, prompt_ids):
        """Teacher-force exactly the saved prompt and compute its final-token state."""
        vocabulary_size = self.model.get_input_embeddings().num_embeddings
        if (self.anchors != ["pre_gen"] or not isinstance(prompt_ids, list) or not prompt_ids
                or len(prompt_ids) > self.context_limit
                or any(type(token) is not int or not 0 <= token < vocabulary_size for token in prompt_ids)):
            raise ValueError("Pre-generation replay requires in-context prompt IDs and the pre_gen anchor")
        with self.lock:
            inputs = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            features, _ = self._extract(inputs, len(prompt_ids), 0)
        if not np.isfinite(features).all():
            raise ValueError("Replay produced nonfinite activation features")
        return features

    def complete(self, prepared: PreparedRequest, *, on_delta=None, cancel_event=None):
        cancel = cancel_event or threading.Event()
        with self.lock:
            if cancel.is_set():
                raise InferenceCancelled("Client cancelled before generation")
            started = time.monotonic()
            input_ids = torch.tensor([prepared.prompt_ids], dtype=torch.long, device=self.device)
            prompt_text = self.tokenizer.decode(prepared.prompt_ids, skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
            parser_options = {"reasoning_open": prompt_text.rstrip().endswith("<think>"),
                              "allow_parallel": prepared.request.get("parallel_tool_calls", True)}
            parser = (Qwen35XMLParser(tools=prepared.request.get("tools", []), **parser_options)
                      if self.parser_family == "qwen3_5_xml" else HermesParser(**parser_options))
            streamer = CompletionStreamer(self.tokenizer, self.eos_ids)
            output = {}
            generation = prepared.generation
            kwargs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                      "max_new_tokens": generation["max_new_tokens"], "do_sample": generation["temperature"] > 0,
                      "return_dict_in_generate": True, "output_hidden_states": False,
                      "streamer": streamer, "stopping_criteria": [StopOnEvent(cancel)]}
            if generation["temperature"] > 0:
                kwargs.update(temperature=generation["temperature"], top_p=generation["top_p"])
            if self.tokenizer.pad_token_id is not None:
                kwargs["pad_token_id"] = self.tokenizer.pad_token_id

            def generate():
                try:
                    devices = sorted({parameter.device.index for parameter in self.model.parameters()
                                      if parameter.device.type == "cuda"})
                    rng_scope = torch.random.fork_rng(devices=devices) if generation["seed"] is not None else nullcontext()
                    with rng_scope, torch.inference_mode():
                        if generation["seed"] is not None:
                            torch.manual_seed(generation["seed"])
                            if devices:
                                torch.cuda.manual_seed_all(generation["seed"])
                        output["result"] = self.model.generate(**kwargs)
                except BaseException as error:
                    output["error"] = error
                finally:
                    streamer.end()

            worker = threading.Thread(target=generate, daemon=True)
            worker.start()
            try:
                while True:
                    try:
                        text = next(streamer)
                    except queue.Empty:
                        if not worker.is_alive() and "error" in output:
                            raise output["error"]
                        continue
                    except StopIteration:
                        break
                    for delta in parser.feed(text):
                        if on_delta:
                            on_delta(delta)
                worker.join()
                if "error" in output:
                    raise output["error"]
                if cancel.is_set():
                    raise InferenceCancelled("Client cancelled generation")
                for delta in parser.feed("", final=True):
                    if on_delta:
                        on_delta(delta)
            except BaseException:
                cancel.set()
                worker.join()
                raise
            generated = output.pop("result")
            full_ids = generated.sequences
            if full_ids.shape[0] != 1 or not torch.equal(full_ids[0, :len(prepared.prompt_ids)], input_ids[0]):
                raise RuntimeError("Generation changed the exact prompt token prefix")
            completion_ids = full_ids[0, len(prepared.prompt_ids):].tolist()
            if not completion_ids:
                raise RuntimeError("Model emitted no tokens")
            if len(completion_ids) > generation["max_new_tokens"]:
                raise RuntimeError("Model generation exceeded the admitted completion token budget")
            del generated
            if cancel.is_set():
                raise InferenceCancelled("Client cancelled before extraction")
            features, positions = (None, self._positions(len(prepared.prompt_ids), len(completion_ids)))
            if self.role == "assistant" and prepared.request.get("capture_activations", True):
                features, positions = self._extract(full_ids, len(prepared.prompt_ids), len(completion_ids))
                if not np.isfinite(features).all():
                    raise RuntimeError("Model produced nonfinite activation features")
            if cancel.is_set():
                raise InferenceCancelled("Client cancelled during extraction; artifacts were not committed")
            finish_reason = "length" if len(completion_ids) >= generation["max_new_tokens"] and completion_ids[-1] not in self.eos_ids else "tool_calls" if parser.message.get("tool_calls") else "stop"
            usage = {"prompt_tokens": len(prepared.prompt_ids), "completion_tokens": len(completion_ids),
                     "total_tokens": len(prepared.prompt_ids) + len(completion_ids)}
            response = {"id": prepared.trace_id, "trace_id": prepared.trace_id, "object": "chat.completion",
                        "created": int(time.time()), "model": self.config["model"],
                        "choices": [{"index": 0, "message": parser.message, "finish_reason": finish_reason}], "usage": usage}
            manifest = {
                "schema_version": 1, "protocol": PROTOCOL, "status": "completed",
                "trace_id": prepared.trace_id, "request_id": prepared.request_id, "role": self.role,
                "created_at": datetime.now(timezone.utc).isoformat(), "model_info": self.model_info,
                "request": prepared.request, "request_sha256": digest(prepared.request),
                "template_messages_sha256": prepared.template_messages_sha256,
                "template_normalization": prepared.template_normalization,
                "prompt_token_ids": prepared.prompt_ids, "completion_token_ids": completion_ids,
                "prompt_tokens": len(prepared.prompt_ids), "completion_tokens": len(completion_ids),
                "prompt_token_ids_sha256": digest(prepared.prompt_ids), "completion_token_ids_sha256": digest(completion_ids),
                "token_ids_hash_encoding": "json-utf8-sortkeys-compact", "generation": generation,
                "raw_completion_text": self.tokenizer.decode(completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "parsed_message": parser.message, "tool_parse_errors": parser.errors, "response": response,
                "eos_token_ids": self.eos_ids, "finish_reason": finish_reason, "usage": usage,
                "truncated": False, "extraction": "exact-full-sequence-forward-selected-layer-hooks" if features is not None else None,
                "layer_indexing": "zero-based transformer outputs; final layer includes final normalization",
                "model_config": json.loads(self.model.config.to_json_string()),
                "generation_config": json.loads(self.model.generation_config.to_json_string()),
                "layer_ids": self.layer_ids, "anchors": self.anchors,
                "anchor_positions": {anchor: positions[anchor] for anchor in self.anchors},
                "duration_seconds": time.monotonic() - started,
            }
            directory = self.artifact_dir / prepared.trace_id
            directory.mkdir(parents=True, mode=0o700, exist_ok=False)
            try:
                if features is not None:
                    feature_path = directory / "features.npz"
                    np.savez_compressed(feature_path, X=features, layer_ids=np.asarray(self.layer_ids), anchors=np.asarray(self.anchors))
                    manifest.update(feature_array_key="X", feature_shape=list(features.shape), feature_dtype="float16",
                                    features_sha256=hashlib.sha256(feature_path.read_bytes()).hexdigest(),
                                    feature_url=f"/v1/traces/{prepared.trace_id}/features.npz")
                temporary = directory / "manifest.json.tmp"
                temporary.write_text(canonical(manifest) + "\n", encoding="utf-8")
                if cancel.is_set():
                    raise InferenceCancelled("Client cancelled before artifact commit")
                temporary.replace(directory / "manifest.json")
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            return response, manifest
