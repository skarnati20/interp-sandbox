"""Authenticated native mini-swe tool inference and exact activation admission."""
from __future__ import annotations

from copy import deepcopy
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlparse

import httpx
import numpy as np

from .common import atomic_json, digest
from .recovery import service_failure_code

ACCOUNT = "Forecasting Long-Horizon Agents"


class InferenceLimit(Exception):
    def __init__(self, classification, message):
        self.classification = classification
        super().__init__(message)


class TraceValidationError(ValueError):
    pass


class InferenceUnavailableError(RuntimeError):
    pass


def normalized_identity(info: dict) -> dict:
    return {key: value for key, value in info.items() if key != "pod_id"}


def extractor_identity(info: dict) -> dict:
    keys = ("model", "model_revision", "tokenizer", "tokenizer_revision", "resolved_model_revision",
            "resolved_tokenizer_revision", "chat_template_sha256", "chat_template_kwargs", "tool_parser_family",
            "layer_ids", "anchors", "hidden_size", "feature_dtype", "tokenizer_sha256", "inference_code_sha256",
            "software_versions", "hybrid_kernel_backend", "hybrid_kernel_dispatch", "hybrid_kernel_versions",
            "model_config_sha256", "generation_config_sha256", "checkpoint_manifest_sha256", "model_source_sha256",
            "num_hidden_layers", "model_type", "text_model_type")
    keys += ("quantization", "quantization_config_sha256", "representation", "residual_streams",
             "base_hidden_size", "tokenizer_mode", "tokenizer_source_sha256", "profile", "fp8_kernel_sha256")
    return {key: info[key] for key in keys if key in info}


def validate_settings(settings: dict) -> dict:
    settings = deepcopy(settings)
    if any(key in settings for key in ("api_key", "token", "password", "headers")):
        raise ValueError("Model credentials must use environment-variable names only")
    backend = settings.get("backend", "activation_service")
    if backend not in ("activation_service", "vllm"):
        raise ValueError("Unknown DeepSWE inference backend")
    auth_fields = ("api_key_env",) if backend == "vllm" else ("api_key_env", "artifact_key_env")
    for key in ("base_url", "model", "model_revision", *auth_fields):
        if not isinstance(settings.get(key), str) or not settings[key]:
            raise ValueError(f"model.{key} is required")
    parsed = urlparse(settings["base_url"])
    if (parsed.username or parsed.password or parsed.query or parsed.fragment or not
            (parsed.scheme == "https" or parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"})):
        raise ValueError("Inference requires HTTPS or a loopback tunnel without embedded credentials")
    for key in auth_fields:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", settings[key]):
            raise ValueError(f"model.{key} must name an environment variable")
    if not re.fullmatch(r"[0-9a-f]{40,64}", settings["model_revision"]):
        raise ValueError("Model revision must be an immutable full commit")
    from .qwen4 import is_qwen4, validate_profile
    qwen4 = is_qwen4(settings)
    if qwen4:
        if backend != "vllm":
            raise ValueError("Qwen4 collection requires vLLM and exact-token replay")
        validate_profile(settings)
    elif settings["model"].startswith("Qwen/Qwen4-"):
        raise ValueError("Qwen4 requires the explicit official FP8 profile")
    if backend == "vllm" and (not parsed.path.rstrip("/").endswith("/v1")
                              or not isinstance(settings.get("vllm_version"), str)
                              or not qwen4 and not re.fullmatch(r"\d+\.\d+\.\d+", settings["vllm_version"])):
        raise ValueError("vLLM requires a /v1 endpoint and an explicit release version")
    if backend == "vllm" and "stop_token_ids" in settings:
        stops = settings["stop_token_ids"]
        if (not isinstance(stops, list) or not stops or any(type(token) is not int or token < 0 for token in stops)
                or len(stops) != len(set(stops))):
            raise ValueError("model.stop_token_ids must be a nonempty list of distinct nonnegative integers")
    for key in ("max_tokens", "timeout_seconds", "artifact_timeout_seconds"):
        value = settings.get(key, 120 if key == "artifact_timeout_seconds" else None)
        if type(value) not in (int, float) or value <= 0 or not np.isfinite(value):
            raise ValueError(f"model.{key} must be positive and finite")
        settings[key] = value
    if type(settings["max_tokens"]) is not int:
        raise ValueError("model.max_tokens must be an integer")
    context = settings.get("expected_context_limit")
    if type(context) is not int or context <= settings["max_tokens"]:
        raise ValueError("model.expected_context_limit must explicitly leave room for prompt tokens")
    for key, default in (("temperature", 0.7), ("top_p", 1.0)):
        settings.setdefault(key, default)
        value = settings[key]
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0 or key == "top_p" and not 0 < value <= 1:
            raise ValueError(f"Invalid model.{key}")
    return settings


def context_capacity(info: dict, settings: dict) -> dict:
    """A declared token budget, independent of unverified GPU/horizon capacity."""
    actual, reserved = info.get("context_limit"), settings["max_tokens"]
    if settings.get("completion_budget") == "remaining_context":
        if actual != settings["expected_context_limit"] or info.get("max_new_tokens") != actual - 1:
            raise ValueError("Service context differs from the remaining-context policy")
        return {"service_context_tokens": actual, "completion_budget": "remaining_context",
                "effective_prompt_tokens": actual - 1, "reserved_completion_tokens": 1,
                "service_max_completion_tokens": actual - 1, "prompt_overflow_policy": "reject_without_truncation",
                "gpu_horizon_validation": "pending", "interpretation": "engineering_configuration_only"}
    if (type(actual) is not int or actual != settings["expected_context_limit"]
            or type(info.get("max_new_tokens")) is not int
            or reserved > info["max_new_tokens"] or reserved >= actual):
        raise ValueError("Service context/completion budget differs from the explicitly configured token limits")
    return {"service_context_tokens": actual, "reserved_completion_tokens": reserved,
            "effective_prompt_tokens": actual - reserved, "service_max_completion_tokens": info["max_new_tokens"],
            "prompt_overflow_policy": "reject_without_truncation", "gpu_horizon_validation": "pending",
            "interpretation": "engineering_configuration_only"}


def _headers(settings, *, artifacts=False):
    name = settings["artifact_key_env" if artifacts else "api_key_env"]
    value = os.environ.get(name, "")
    if len(value) < 16:
        raise ValueError(f"Private credential environment variable {name} must contain at least 16 characters")
    return {"Authorization": "Bearer " + value}


class ActivationClient:
    requires_artifact_key = True

    def __init__(self, settings: dict, *, client=None):
        self.settings = validate_settings(settings)
        self.client = client or httpx.Client(timeout=self.settings["timeout_seconds"], trust_env=False)
        self.owned = client is None
        self.attempts = []
        self._cancelled = threading.Event()
        self._stream_lock = threading.Lock()
        self._active_response = None
        self._api_headers = _headers(self.settings)
        if self.requires_artifact_key:
            self._artifact_headers = _headers(self.settings, artifacts=True)

    def close(self):
        if self.owned:
            self.client.close()

    def cancel(self):
        """Stop this episode's active SSE request, including GPU extraction."""
        self._cancelled.set()
        with self._stream_lock:
            response = self._active_response
        if response is not None:
            response.close()

    def _check_cancelled(self):
        if self._cancelled.is_set():
            raise asyncio.CancelledError("Acting inference was cancelled")

    def identity(self) -> dict:
        response = self.client.get(self.settings["base_url"].rstrip("/") + "/model-info", headers=self._api_headers)
        response.raise_for_status()
        info = response.json()
        if (info.get("service") != "interp-bizagent-inference" or info.get("protocol") != "bizagent-native-tools-v1"
                or info.get("provider") != "runpod" or info.get("account") != ACCOUNT or not info.get("pod_id")
                or info.get("role") != "assistant" or info.get("device") != "cuda" or info.get("test_mode") is not False
                or info.get("extract_activations") is not True or info.get("model") != self.settings["model"]
                or info.get("model_revision") != self.settings["model_revision"]
                or info.get("resolved_model_revision") != self.settings["model_revision"]
                or not isinstance(info.get("tokenizer_revision"), str)
                or not re.fullmatch(r"[0-9a-f]{40,64}", info["tokenizer_revision"])
                or info.get("resolved_tokenizer_revision") != info.get("tokenizer_revision")):
            raise ValueError("Acting model must be the pinned authenticated RunPod CUDA service in the Forecasting account")
        for key in ("chat_template_sha256", "tokenizer_sha256", "inference_code_sha256", "model_config_sha256",
                    "generation_config_sha256", "checkpoint_manifest_sha256", "model_source_sha256"):
            if not isinstance(info.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", info[key]):
                raise ValueError(f"Acting model provenance is missing {key}")
        if (not isinstance(info.get("software_versions"), dict)
                or any(not isinstance(info["software_versions"].get(key), str) or not info["software_versions"][key]
                       for key in ("python", "torch", "transformers", "tokenizers", "numpy"))
                or not isinstance(info.get("chat_template_kwargs"), dict)
                or info.get("tool_parser_family") not in {"qwen2_5_hermes", "qwen3_hermes", "qwen3_5_xml"}
                or info.get("feature_dtype") != "float16"
                or any(type(info.get(key)) is not int or info[key] < 1 for key in
                       ("context_limit", "max_new_tokens", "hidden_size", "num_hidden_layers"))
                or not isinstance(info.get("layer_ids"), list) or not info["layer_ids"]
                or any(type(layer) is not int or not 0 <= layer < info["num_hidden_layers"] for layer in info["layer_ids"])
                or len(set(info["layer_ids"])) != len(info["layer_ids"])
                or not isinstance(info.get("anchors"), list) or not info["anchors"]
                or any(anchor not in {"pre_gen", "post_gen", "first_gen", "mean_gen", "mean_prompt", "mean_all"} for anchor in info["anchors"])
                or len(set(info["anchors"])) != len(info["anchors"])):
            raise ValueError("Acting model/extractor software, template, or tensor configuration is incomplete")
        context_capacity(info, self.settings)
        return info

    def complete(self, messages: list, tools: list, *, seed: int, capture_activations: bool = True) -> tuple[dict, dict]:
        if type(capture_activations) is not bool:
            raise ValueError("capture_activations must be boolean")
        # These schemas come from the pinned native mini model, not BizAgentBench.
        request = {"model": self.settings["model"], "messages": deepcopy(messages), "tools": deepcopy(tools),
                   "temperature": self.settings["temperature"], "top_p": self.settings["top_p"],
                   "max_tokens": self.settings["max_tokens"], "seed": seed, "stream": True,
                   "stream_options": {"include_usage": True}}
        if capture_activations is False:
            request["capture_activations"] = False
        result, _ = self._complete_stream(request)
        return result, request

    def _complete_stream(self, request):
        message, calls, usage, finish, trace_id, returned_model = {"role": "assistant", "content": None}, {}, None, None, None, None
        capture_ids = request.get("return_token_ids") is True
        prompt_ids, completion_ids = None, []
        started = time.monotonic()
        row = {"request_sha256": digest(request), "status": "started"}
        self.attempts.append(row)
        try:
            self._check_cancelled()
            with self.client.stream("POST", self.settings["base_url"].rstrip("/") + "/chat/completions",
                                    json=request, headers=self._api_headers) as response:
                with self._stream_lock:
                    self._active_response = response
                self._check_cancelled()
                if response.status_code >= 400:
                    body = response.read()
                    error = {}
                    try:
                        error = json.loads(body).get("error", {})
                        code = error.get("code")
                        context_error = capture_ids and response.status_code == 400 and (
                            "maximum context length" in str(error.get("message", "")).lower())
                    except (ValueError, AttributeError):
                        code, context_error = None, False
                    row.update(http_status=response.status_code, failure_code=service_failure_code(error, response.status_code))
                    if code == "context_length_exceeded" or context_error:
                        message = str(error.get("message", ""))
                        for headers in (self._api_headers, getattr(self, "_artifact_headers", {})):
                            secret = headers.get("Authorization", "").removeprefix("Bearer ")
                            if secret:
                                message = message.replace(secret, "[redacted]")
                        row["context_error"] = {"http_status": response.status_code, "code": code,
                                                "message": message[:2000],
                                                "configured_context_tokens": self.settings["expected_context_limit"],
                                                "reserved_output_tokens": request["max_tokens"]}
                        raise InferenceLimit("context_limit", "Acting model context limit reached; no prompt was truncated")
                    raise InferenceUnavailableError(f"Acting inference returned HTTP {response.status_code}")
                done = False
                for line in response.iter_lines():
                    self._check_cancelled()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        done = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        row["failure_code"] = service_failure_code(chunk["error"]) or "service_unavailable"
                        raise InferenceUnavailableError("Acting inference stream failed")
                    if trace_id is not None and chunk.get("id") != trace_id:
                        raise TraceValidationError("Streaming trace identity changed")
                    if chunk.get("model") != self.settings["model"]:
                        raise TraceValidationError("Streaming model identity changed")
                    trace_id, returned_model = chunk.get("id"), chunk.get("model")
                    if chunk.get("usage") is not None:
                        usage = chunk["usage"]
                    if capture_ids and chunk.get("prompt_token_ids") is not None:
                        if prompt_ids is not None:
                            raise TraceValidationError("vLLM emitted multiple prompt token arrays")
                        prompt_ids = chunk["prompt_token_ids"]
                    for choice in chunk.get("choices", []):
                        if capture_ids:
                            ids = choice.get("token_ids")
                            if choice.get("index") != 0 or finish is not None or (ids is not None and not isinstance(ids, list)):
                                raise TraceValidationError("Invalid streamed vLLM choice or token IDs")
                            if ids and not completion_ids:
                                row["first_token_seconds"] = time.monotonic() - started
                            completion_ids.extend(ids or [])
                        delta = choice.get("delta") or {}
                        for key in ("content", "reasoning_content", "reasoning"):
                            if delta.get(key) is not None:
                                message[key] = (message.get(key) or "") + delta[key]
                        for tool in delta.get("tool_calls") or []:
                            index = tool["index"]
                            target = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                            target["id"] += tool.get("id") or ""
                            for key in ("name", "arguments"):
                                target["function"][key] += (tool.get("function") or {}).get(key) or ""
                        if choice.get("finish_reason") is not None:
                            finish = choice["finish_reason"]
                            if capture_ids:
                                row["terminal_choice"] = choice
                if not done or finish is None or usage is None or returned_model != self.settings["model"]:
                    raise TraceValidationError("Incomplete or mismatched acting inference stream")
            if calls:
                message["tool_calls"] = [calls[index] for index in sorted(calls)]
            result = {"id": trace_id, "model": returned_model, "usage": usage,
                      "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
            row.update(status="completed", trace_id=trace_id)
            return result, (prompt_ids, completion_ids)
        except BaseException as exc:
            if self._cancelled.is_set() and not isinstance(exc, asyncio.CancelledError):
                exc = asyncio.CancelledError("Acting inference was cancelled")
                row.update(status="error", error_class=type(exc).__name__)
                raise exc from None
            row.update(status="error", error_class=type(exc).__name__)
            raise
        finally:
            with self._stream_lock:
                self._active_response = None

    def _trace(self, request: dict, response: dict, model_info: dict):
        self._check_cancelled()
        trace_id = response.get("id")
        if not isinstance(trace_id, str) or not re.fullmatch(r"chatcmpl-[0-9a-f]{32}", trace_id):
            raise TraceValidationError("Invalid acting-model trace ID")
        url = self.settings["base_url"].rstrip("/") + "/traces/" + trace_id
        manifest_response = self.client.get(url, headers=self._artifact_headers,
                                            timeout=self.settings["artifact_timeout_seconds"])
        manifest_response.raise_for_status()
        manifest = manifest_response.json()
        def signature(body):
            return {"id": body.get("id"), "model": body.get("model"), "usage": body.get("usage"),
                    "choices": [{"index": choice.get("index", 0), "finish_reason": choice.get("finish_reason"),
                                 "message": {key: (choice.get("message") or {}).get(key)
                                             for key in ("role", "content", "tool_calls", "reasoning_content", "reasoning")}}
                                for choice in body.get("choices", [])]}
        if (manifest.get("request") != request or manifest.get("request_sha256") != digest(request)
                or manifest.get("trace_id") != trace_id or manifest.get("role") != "assistant"
                or normalized_identity(manifest.get("model_info", {})) != normalized_identity(model_info)
                or manifest.get("truncated") is not False or signature(manifest.get("response", {})) != signature(response)):
            raise TraceValidationError("Activation does not match the exact admitted native mini request/response")
        for prefix in ("prompt", "completion"):
            ids = manifest.get(prefix + "_token_ids")
            if (not isinstance(ids, list) or not ids or any(type(value) is not int or value < 0 for value in ids)
                    or manifest.get(prefix + "_tokens") != len(ids)
                    or type((response.get("usage") or {}).get(prefix + "_tokens")) is not int
                    or (response.get("usage") or {}).get(prefix + "_tokens") != len(ids)
                    or manifest.get(prefix + "_token_ids_sha256") != digest(ids)):
                raise TraceValidationError("Invalid exact token identity/counts")
        if (type((response.get("usage") or {}).get("total_tokens")) is not int
                or response["usage"]["total_tokens"] != manifest["prompt_tokens"] + manifest["completion_tokens"]):
            raise TraceValidationError("Invalid total token count")
        if manifest["prompt_tokens"] > context_capacity(model_info, self.settings)["effective_prompt_tokens"]:
            raise TraceValidationError("Admitted prompt exceeds the reserved-completion context allowance")
        if request.get("capture_activations", True) is False and any(
                key in manifest for key in ("features_sha256", "feature_url", "feature_shape")):
            raise TraceValidationError("An unselected turn unexpectedly captured activations")
        return manifest

    def trace(self, request: dict, response: dict, model_info: dict, folder: Path):
        manifest = self._trace(request, response, model_info)
        atomic_json(folder / "manifest.json", manifest)
        return manifest

    def features(self, request: dict, response: dict, model_info: dict, folder: Path):
        if request.get("capture_activations", True) is False:
            raise TraceValidationError("Activation features were disabled for this request")
        manifest = self._trace(request, response, model_info)
        feature_response = self.client.get(self.settings["base_url"].rstrip("/") + "/traces/" + response["id"] + "/features.npz",
                                           headers=self._artifact_headers, timeout=self.settings["artifact_timeout_seconds"])
        feature_response.raise_for_status()
        raw = feature_response.content
        if manifest.get("features_sha256") != hashlib.sha256(raw).hexdigest():
            raise TraceValidationError("Activation bytes differ from the admitted trace")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            x, layers, anchors = archive["X"].copy(), archive["layer_ids"].tolist(), archive["anchors"].tolist()
        if (x.ndim != 3 or x.dtype != np.float16 or not np.isfinite(x).all()
                or layers != model_info["layer_ids"] or anchors != model_info["anchors"]
                or x.shape != (len(anchors), len(layers), model_info["hidden_size"])
                or manifest.get("feature_shape") != list(x.shape) or manifest.get("layer_ids") != layers
                or manifest.get("anchors") != anchors):
            raise TraceValidationError("Activation dimensions/layers/anchors are incompatible")
        atomic_json(folder / "manifest.json", manifest)
        (folder / "features.npz").write_bytes(raw)
        return x, manifest
