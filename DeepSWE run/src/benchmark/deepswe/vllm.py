"""Collect vLLM chat rollouts with the engine's original token IDs."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .common import atomic_json, digest
from .inference import ActivationClient, InferenceLimit, InferenceUnavailableError, TraceValidationError
from .recovery import service_failure_code
from .qwen4 import is_qwen4, profile_identity, runtime_identity

CHAT_TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": True}
TRACE_PROTOCOL = "deepswe-vllm-exact-tokens-v1"


def _token_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(token) is int and token >= 0 for token in ids)


def validate_token_trace(trace, settings):
    """Verify full raw receipts without rendering messages or re-tokenizing text."""
    request, response = trace.get("request"), trace.get("response")
    template = settings.get("chat_template_kwargs", CHAT_TEMPLATE_KWARGS) if is_qwen4(settings) else CHAT_TEMPLATE_KWARGS
    remaining = settings.get("completion_budget") == "remaining_context"
    if (trace.get("protocol") != TRACE_PROTOCOL or not isinstance(request, dict) or not isinstance(response, dict)
            or digest(request) != trace.get("request_sha256")
            or request.get("model") != settings["model"] or request.get("return_token_ids") is not True
            or not remaining and request.get("max_tokens") != settings["max_tokens"]
            or request.get("stop_token_ids") != settings.get("stop_token_ids")
            or request.get("chat_template_kwargs") != template
            or is_qwen4(settings) and request.get("top_k") != settings["top_k"]
            or response.get("model") != settings["model"] or response.get("id") != trace.get("trace_id")
            or not isinstance(trace.get("trace_id"), str) or not trace["trace_id"]):
        raise TraceValidationError("vLLM trace, request, or model identity is inconsistent")
    for part in ("prompt", "completion"):
        ids = trace.get(f"{part}_token_ids")
        count = trace.get(f"{part}_tokens")
        if (not _token_ids(ids) or type(count) is not int or count != len(ids)
                or trace.get(f"{part}_token_ids_sha256") != digest(ids)):
            raise TraceValidationError(f"Missing or inconsistent vLLM {part} token IDs")
    prompt, completion = trace["prompt_tokens"], trace["completion_tokens"]
    maximum = request.get("max_tokens")
    if (type(maximum) is not int or not 0 < maximum <= settings["max_tokens"]
            or remaining and (maximum != settings["expected_context_limit"] - prompt
                              or trace.get("budget_prompt_token_ids_sha256") != trace["prompt_token_ids_sha256"])):
        raise TraceValidationError("vLLM completion allowance differs from the exact remaining context")
    usage = response.get("usage")
    if (not isinstance(usage, dict)
            or any(type(usage.get(key)) is not int or usage[key] != expected
                   for key, expected in (("prompt_tokens", prompt), ("completion_tokens", completion),
                                         ("total_tokens", prompt + completion)))
            or completion > maximum):
        raise TraceValidationError("vLLM usage disagrees with exact token IDs or completion budget")
    if prompt + maximum > settings["expected_context_limit"]:
        raise InferenceLimit("context_limit", "vLLM prompt exceeded the reserved completion budget")


class VLLMRolloutClient(ActivationClient):
    """Use a private vLLM OpenAI endpoint with a single pinned HF snapshot."""

    requires_artifact_key = False

    def identity(self):
        base = self.settings["base_url"].rstrip("/")
        version = self.client.get(base.removesuffix("/v1") + "/version", headers=self._api_headers)
        models = self.client.get(base + "/models", headers=self._api_headers)
        version.raise_for_status()
        models.raise_for_status()
        version = version.json().get("version")
        models = models.json().get("data")
        name, revision = self.settings["model"], self.settings["model_revision"]
        limit = self.settings["expected_context_limit"]
        runtime = runtime_identity(self.settings) if is_qwen4(self.settings) else None
        expected_version = runtime["vllm_version"] if runtime else self.settings["vllm_version"]
        if version != expected_version or not isinstance(models, list) or len(models) != 1:
            raise ValueError("vLLM must serve the configured release and one model")
        model = models[0]
        root = model.get("root")
        expected_path = ("models--" + name.replace("/", "--"), "snapshots", revision)
        if (model.get("id") != name or not isinstance(root, str) or not Path(root).is_absolute()
                or Path(root).parts[-3:] != expected_path or model.get("max_model_len") != limit):
            raise ValueError("vLLM model card must identify the pinned HF snapshot and configured context")
        identity = {"backend": "vllm", "vllm_version": version, "model": name, "model_revision": revision,
                "tokenizer": name, "tokenizer_revision": revision, "snapshot": "/".join(expected_path),
                "context_limit": limit, "max_new_tokens": self.settings["max_tokens"],
                "chat_template_kwargs": deepcopy(self.settings.get("chat_template_kwargs", CHAT_TEMPLATE_KWARGS))}
        if is_qwen4(self.settings):
            identity.update(profile_identity(self.settings))
            identity["runtime_manifest_sha256"] = digest(runtime)
        return identity

    def chat_request(self, messages, tools, *, seed):
        request = {"model": self.settings["model"], "messages": deepcopy(messages), "tools": deepcopy(tools),
                   "temperature": self.settings["temperature"], "top_p": self.settings["top_p"],
                   "max_tokens": self.settings["max_tokens"], "seed": seed, "stream": True,
                   "stream_options": {"include_usage": True},
                   "return_token_ids": True, "chat_template_kwargs": deepcopy(
                       self.settings.get("chat_template_kwargs", CHAT_TEMPLATE_KWARGS))}
        if is_qwen4(self.settings):
            request["top_k"] = self.settings["top_k"]
        if "stop_token_ids" in self.settings:
            request["stop_token_ids"] = self.settings["stop_token_ids"].copy()
        if tools:
            request["tool_choice"] = "auto"
        return request

    def complete(self, messages, tools, *, seed, capture_activations=False):
        self._trace_receipt = None
        if capture_activations is not False:
            raise ValueError("The vLLM rollout backend only records tokens")
        request = self.chat_request(messages, tools, seed=seed)
        prompt_ids = None
        if self.settings.get("completion_budget") == "remaining_context":
            prompt_ids = self.render(request)
            remaining = self.settings["expected_context_limit"] - len(prompt_ids)
            if remaining < 1:
                raise InferenceLimit("context_limit", "Exact rendered history exhausted the context; no input was truncated")
            request["max_tokens"] = remaining
        self._trace_receipt = self.complete_request(request, expected_prompt_ids=prompt_ids)
        return self._trace_receipt["response"], request

    def render(self, request):
        self._check_cancelled()
        rendered = self.client.post(self.settings["base_url"].rstrip("/") + "/chat/completions/render",
                                    json={**request, "max_tokens": 1}, headers=self._api_headers)
        if rendered.is_error:
            error = {}
            try:
                error = rendered.json().get("error", {})
                context_error = (rendered.status_code == 400 and
                                 (error.get("code") == "context_length_exceeded"
                                  or "maximum context length" in str(error.get("message", "")).lower()))
            except (ValueError, AttributeError):
                context_error = False
            if context_error:
                self.attempts.append({"request_sha256": digest(request), "status": "error", "stage": "render",
                                      "error_class": "InferenceLimit", "context_error": {
                                          "configured_context_tokens": self.settings["expected_context_limit"],
                                          "reserved_output_tokens": 1, "http_status": rendered.status_code}})
                raise InferenceLimit("context_limit", "Exact history exceeded the context; no prompt was truncated")
            self.attempts.append({"request_sha256": digest(request), "status": "error", "stage": "render",
                                  "error_class": "InferenceUnavailableError", "http_status": rendered.status_code,
                                  "failure_code": service_failure_code(error, rendered.status_code)})
            raise InferenceUnavailableError(f"vLLM render returned HTTP {rendered.status_code}")
        self._check_cancelled()
        ids = rendered.json().get("token_ids")
        if not _token_ids(ids):
            raise TraceValidationError("vLLM renderer must return exact prompt token IDs")
        return ids

    def complete_request(self, request, *, diagnostic=False, expected_prompt_ids=None):
        self._trace_receipt = None
        result, (prompt_ids, completion_ids) = self._complete_stream(request)
        try:
            if result["choices"][0]["finish_reason"] not in {"stop", "tool_calls", "length"}:
                raise TraceValidationError("Invalid vLLM assistant response or finish reason")
            trace = {"protocol": TRACE_PROTOCOL, "trace_id": result.get("id"), "request": request,
                     "request_sha256": digest(request), "response": result}
            for part, ids in (("prompt", prompt_ids), ("completion", completion_ids)):
                if not _token_ids(ids):
                    raise TraceValidationError(f"Missing or invalid exact vLLM {part} IDs")
                trace.update({f"{part}_token_ids": ids, f"{part}_tokens": len(ids), f"{part}_token_ids_sha256": digest(ids)})
            if expected_prompt_ids is not None:
                if prompt_ids != expected_prompt_ids:
                    raise TraceValidationError("Generation prompt IDs differ from the exact budget render")
                trace["budget_prompt_token_ids_sha256"] = digest(expected_prompt_ids)
            settings = {**self.settings, "max_tokens": request["max_tokens"]} if diagnostic else self.settings
            if diagnostic:
                settings = {**settings, "completion_budget": "diagnostic_fixed"}
            validate_token_trace(trace, settings)
            return trace
        except (InferenceLimit, TraceValidationError) as exc:
            self.attempts[-1].update(status="error", error_class=type(exc).__name__)
            raise

    def trace(self, request, response, model_info, folder):
        trace = getattr(self, "_trace_receipt", None)
        if trace is None or trace["request"] != request or trace["response"] != response:
            raise TraceValidationError("No exact vLLM token receipt for this response")
        trace = {**trace, "model_info": model_info}
        folder.mkdir(parents=True, exist_ok=False)
        atomic_json(folder / "manifest.json", trace)
        self._trace_receipt = None
        return trace
