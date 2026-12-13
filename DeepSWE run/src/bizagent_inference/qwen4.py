"""Replay exact prompt IDs through the official Qwen4 FP8 checkpoint."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import threading

import numpy as np
import torch

from src.benchmark.deepswe.common import digest, file_digest
from src.benchmark.deepswe.qwen4 import (REPRESENTATION, TEMPLATE, cached_snapshot, release,
                                       verify_kernel_snapshot, verify_snapshot)
from .engine import InferenceEngine


class Qwen4ReplayEngine:
    """Capture raw block outputs, retaining all four residual streams."""

    def __init__(self, model, config, *, test_mode=False):
        self.model = model.eval()
        self.config = dict(config)
        text = getattr(model.config, "text_config", model.config)
        language = getattr(getattr(model, "model", None), "language_model", None)
        if language is None:
            language = getattr(model, "model", model)
        self.backbone = language
        self.blocks = language.layers
        self.device = model.get_input_embeddings().weight.device
        self.layer_ids, self.anchors = config["layer_ids"], config["anchors"]
        self.context_limit = config["context_limit"]
        self.width = text.hidden_size * text.hc_count
        if (model.config.model_type not in ("qwen4_moe", "qwen4_moe_text")
                or config.get("representation") != REPRESENTATION or self.anchors != ["pre_gen"]
                or not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids)
                or any(type(layer) is not int or not 0 <= layer < len(self.blocks) for layer in self.layer_ids)
                or type(self.context_limit) is not int or not 0 < self.context_limit <= text.max_position_embeddings):
            raise ValueError("Invalid Qwen4 replay architecture, representation or checkpoint")
        if test_mode:
            if any(p.device.type != "cpu" for p in model.parameters()):
                raise ValueError("Random Qwen4 fixture checks must run on CPU")
        else:
            self._require_fp8(model)
        query_chunk = config.get("qsa_score_query_chunk_size", 0)
        if query_chunk:
            from .qwen4_qsa import install_query_chunking
            install_query_chunking(self.model, query_chunk)
        self.lock = threading.Lock()
        pinned = release()
        self.model_info = {
            "model": config["model"], "model_revision": config["model_revision"],
            "tokenizer": config["tokenizer"], "tokenizer_revision": config["tokenizer_revision"],
            "resolved_model_revision": config["model_revision"],
            "resolved_tokenizer_revision": config["tokenizer_revision"],
            "model_type": model.config.model_type, "text_model_type": text.model_type,
            "num_hidden_layers": len(self.blocks), "layer_ids": self.layer_ids, "anchors": self.anchors,
            "hidden_size": self.width, "base_hidden_size": text.hidden_size, "residual_streams": text.hc_count,
            "representation": REPRESENTATION, "feature_dtype": "float16", "context_limit": self.context_limit,
            "profile": "qwen4_fp8", "quantization": "random-cpu-fixture" if test_mode else "fp8",
            "chat_template_kwargs": TEMPLATE.copy(),
            "chat_template_sha256": pinned["files"]["encoding_qwen4.py"]["sha256"],
            "tokenizer_sha256": pinned["files"]["tiktoken.model"]["sha256"],
            "model_source_sha256": digest(pinned),
            "model_config_sha256": digest(json.loads(model.config.to_json_string())),
            "inference_code_sha256": digest({"qwen4_replay": file_digest(Path(__file__)),
                                             "qwen4_protocol": file_digest(Path(__file__).parents[1] /
                                                                         "benchmark/deepswe/qwen4.py")}),
            "tokenizer_mode": "qwen4", "tokenizer_source_sha256": digest({
                k: v for k, v in pinned["files"].items() if k != "config.json"}),
            "checkpoint_manifest_sha256": digest(pinned["weights"]),
            "fp8_kernel_sha256": digest(pinned["fp8_kernel"]),
            "quantization_config_sha256": digest(json.loads(model.config.to_json_string()).get("quantization_config", {})),
            "software_versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy")},
            "test_mode": test_mode,
        }
        self.model_info["software_versions"].update(
            {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
             if d.metadata["Name"].lower().startswith(("nvidia-", "cuda-"))
             or d.metadata["Name"].lower() in ("kernels", "triton", "accelerate", "safetensors", "huggingface-hub")})
        self.model_info["software_versions"]["torch_cuda_build"] = torch.version.cuda
        if query_chunk:
            self.model_info["qsa_score_query_chunk_size"] = query_chunk
            self.model_info["qsa_score_code_sha256"] = file_digest(Path(__file__).with_name("qwen4_qsa.py"))

    @staticmethod
    def _require_fp8(model):
        quantizer = getattr(model, "hf_quantizer", None)
        quantization = getattr(quantizer, "quantization_config", None)
        method = getattr(quantization, "quant_method", None)
        if (getattr(method, "value", method) != "fp8" or getattr(quantization, "dequantize", True)
                or not any(p.dtype == torch.float8_e4m3fn for p in model.parameters())
                or any(p.device.type != "cuda" for p in model.parameters())):
            raise ValueError("Qwen4 replay requires resident CUDA FP8 weights; BF16 fallback and offload are forbidden")

    @classmethod
    def from_config(cls, config, artifact_dir):
        from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

        pinned = release()
        if (config.get("model") != pinned["model"] or config.get("model_revision") != pinned["revision"]
                or config.get("tokenizer") != pinned["model"] or config.get("tokenizer_revision") != pinned["revision"]
                or config.get("quantization") != "fp8" or config.get("layer_ids") != [32]
                or config.get("representation") != REPRESENTATION or config.get("anchors") != ["pre_gen"]):
            raise ValueError("Qwen4 replay requires the pinned official FP8 checkpoint and representation")
        InferenceEngine._check_deployment(config)
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 9:
            raise ValueError("The Qwen4 profile requires one visible Hopper-or-newer CUDA GPU")
        if importlib.metadata.version("transformers") != pinned["transformers_version"]:
            raise ValueError("Use the pinned Qwen4 Transformers replay environment")
        kernel = pinned["fp8_kernel"]
        kernel_snapshot = verify_kernel_snapshot(cached_snapshot(kernel["repo_id"], kernel["revision"], kernel["files"]))
        # FP8 math requires this Hub kernel even with use_kernels=False. Load
        # verified local sources explicitly instead of resolving a mutable v4 tag
        # inside the first expensive forward pass.
        from kernels import get_local_kernel
        from transformers.integrations import finegrained_fp8
        module = get_local_kernel(kernel_snapshot, backend="cuda")
        finegrained_fp8._FINEGRAINED_FP8 = finegrained_fp8.FineGrainedFP8(
            matmul=module.matmul_2d, batched_matmul=module.matmul_batched, grouped_matmul=module.matmul_grouped)
        snapshot = verify_snapshot(cached_snapshot(pinned["model"], pinned["revision"],
                                                   {**pinned["files"], **pinned["weights"]}), weights=True)
        model_config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            str(snapshot), config=model_config, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", use_kernels=False)
        # Transformers can silently dequantize on unsupported hardware. Reject
        # that outcome rather than recording activations from a different model.
        return cls(model, config)

    def extract_pre_generation(self, prompt_ids):
        return self.extract_pre_generation_pooled(prompt_ids, layer_ids=self.layer_ids, poolings=["last_token"])

    def extract_pre_generation_pooled(self, prompt_ids, *, layer_ids, poolings):
        """Return [poolings, layers, hidden] using only the supplied prompt.

        Pool across token positions in float32, retaining every residual-stream
        coordinate. All requested layers share a single forward pass.
        """
        if (not isinstance(layer_ids, list) or not layer_ids or len(set(layer_ids)) != len(layer_ids)
                or any(type(layer) is not int or not 0 <= layer < len(self.blocks) for layer in layer_ids)
                or not isinstance(poolings, list) or not poolings or len(set(poolings)) != len(poolings)
                or any(pool not in ("last_token", "last_32_mean") for pool in poolings)):
            raise ValueError("Invalid comparison layers or prompt-token pooling")
        vocabulary = self.model.get_input_embeddings().num_embeddings
        if (not isinstance(prompt_ids, list) or not prompt_ids or len(prompt_ids) > self.context_limit
                or any(type(token) is not int or not 0 <= token < vocabulary for token in prompt_ids)):
            raise ValueError("Replay requires exact, in-context integer prompt IDs")
        selected, hooks = {}, []

        class Captured(Exception):
            pass

        def capture(layer):
            def hook(module, inputs, output):
                state = output[0] if isinstance(output, tuple) else output
                if state.shape != (1, len(prompt_ids), self.width):
                    raise ValueError("Qwen4 raw residual shape changed")
                vectors = [state[0, -1] if pool == "last_token" else state[0, -32:].float().mean(dim=0)
                           for pool in poolings]
                selected[layer] = torch.stack(vectors).detach().to("cpu", torch.float16).clone()
                if layer == max(layer_ids):
                    raise Captured
            return hook

        with self.lock:
            try:
                for layer in layer_ids:
                    hooks.append(self.blocks[layer].register_forward_hook(capture(layer)))
                ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                with torch.inference_mode():
                    try:
                        self.backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                      output_hidden_states=False, return_dict=True)
                    except Captured:
                        pass
                if set(selected) != set(layer_ids):
                    raise ValueError("Not all Qwen4 checkpoint states were captured")
                result = torch.stack([selected[layer] for layer in layer_ids], dim=1).numpy()
            finally:
                for hook in hooks:
                    hook.remove()
        if not np.isfinite(result).all():
            raise ValueError("Qwen4 replay produced nonfinite activations")
        return result
