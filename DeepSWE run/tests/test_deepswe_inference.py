"""Native tool SSE and exact-token activation admission, entirely in memory."""
from copy import deepcopy
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from src.benchmark.deepswe.common import digest
from src.benchmark.deepswe.inference import (
    ACCOUNT, ActivationClient, InferenceLimit, InferenceUnavailableError,
    TraceValidationError, context_capacity, extractor_identity, normalized_identity, validate_settings,
)


class FragmentedSSE(httpx.SyncByteStream):
    def __init__(self, content):
        self.content = content

    def __iter__(self):
        # Deliberately split JSON, UTF-8, tool argument strings and SSE lines.
        for offset in range(0, len(self.content), 7):
            yield self.content[offset:offset + 7]


class TestDeepSWEInference(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.keys = {"DEEPSWE_TEST_API_KEY": "private-acting-api-key-for-offline-test",
                     "DEEPSWE_TEST_ARTIFACT_KEY": "private-feature-api-key-for-offline-test"}
        environment = patch.dict(os.environ, self.keys)
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = {"base_url": "http://127.0.0.1:18080/v1", "model": "fixture/native-coder",
                         "model_revision": "a" * 40, "api_key_env": "DEEPSWE_TEST_API_KEY",
                         "artifact_key_env": "DEEPSWE_TEST_ARTIFACT_KEY", "max_tokens": 16,
                         "expected_context_limit": 128,
                         "temperature": 0.0, "top_p": 0.9, "timeout_seconds": 10, "artifact_timeout_seconds": 20}
        self.info = {"schema_version": 1, "service": "interp-bizagent-inference", "protocol": "bizagent-native-tools-v1",
                     "role": "assistant", "model": self.settings["model"], "model_revision": "a" * 40,
                     "resolved_model_revision": "a" * 40, "tokenizer": self.settings["model"],
                     "tokenizer_revision": "b" * 40, "resolved_tokenizer_revision": "b" * 40,
                     "provider": "runpod", "account": ACCOUNT, "pod_id": "offline-metadata-fixture-not-a-live-pod",
                     "device": "cuda", "test_mode": False, "extract_activations": True,
                     "max_new_tokens": 32, "context_limit": 128, "layer_ids": [3, 9],
                     "anchors": ["pre_gen", "post_gen"], "hidden_size": 4, "feature_dtype": "float16",
                     "inference_code_sha256": "c" * 64, "chat_template_sha256": "d" * 64,
                     "software_versions": {key: "offline-fixture" for key in ("python", "torch", "transformers", "tokenizers", "numpy")},
                     "num_hidden_layers": 12, "chat_template_kwargs": {}, "tool_parser_family": "qwen3_5_xml",
                     **{key: "e" * 64 for key in ("tokenizer_sha256", "model_config_sha256", "generation_config_sha256",
                                                  "checkpoint_manifest_sha256", "model_source_sha256")},
                     "hybrid_kernel_backend": "torch-reference"}
        self.messages = [{"role": "system", "content": "Use the native shell tool."},
                         {"role": "user", "content": "Inspect the checkout: café."},
                         {"role": "assistant", "content": None, "reasoning_content": "Previous reasoning",
                          "tool_calls": [{"id": "prior-call", "type": "function",
                                          "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}]},
                         {"role": "tool", "tool_call_id": "prior-call", "content": "/app"}]
        self.tools = [{"type": "function", "function": {"name": "bash", "description": "Execute a shell command",
                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
        self.trace_id = "chatcmpl-" + "1" * 32
        self.usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
        deltas = [
            {"role": "assistant"}, {"reasoning_content": "First "}, {"reasoning_content": "inspect", "reasoning": "plan"},
            {"content": "Working café. ", "tool_calls": [{"index": 1, "id": "call_", "type": "function",
                                                           "function": {"name": "ba", "arguments": '{"com'}}]},
            {"tool_calls": [{"index": 0, "id": "call_", "type": "function", "function": {"name": "bash", "arguments": '{"command":"p'}}]},
            {"tool_calls": [{"index": 1, "id": "1", "function": {"name": "sh", "arguments": 'mand":"git status"}'}}]},
            {"tool_calls": [{"index": 0, "id": "0", "function": {"arguments": 'wd"}'}}]},
        ]
        self.chunks = [{"id": self.trace_id, "model": self.settings["model"],
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas]
        self.chunks.append({"id": self.trace_id, "model": self.settings["model"], "usage": self.usage,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        self.done = True
        self.http_status = 200
        self.http_error = {"error": {"code": "inference_error", "message": "not exported to attempt logs"}}
        self.request = {"model": self.settings["model"], "messages": self.messages, "tools": self.tools,
                        "temperature": 0.0, "top_p": 0.9, "max_tokens": 16, "seed": 7, "stream": True,
                        "stream_options": {"include_usage": True}}
        self.response = {"id": self.trace_id, "model": self.settings["model"], "usage": self.usage,
                         "choices": [{"index": 0, "finish_reason": "tool_calls",
                                      "message": {"role": "assistant", "content": "Working café. ",
                                                  "reasoning_content": "First inspect", "reasoning": "plan",
                                                  "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}},
                                                                 {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"git status"}'}}]}}]}
        self.x = np.arange(16, dtype=np.float16).reshape(2, 2, 4)
        self.feature_bytes = self.encode_features(self.x)
        self.manifest = {"trace_id": self.trace_id, "role": "assistant", "request": self.request,
                         "request_sha256": digest(self.request), "model_info": self.info,
                         "response": self.response, "features_sha256": hashlib.sha256(self.feature_bytes).hexdigest(),
                         "truncated": False, "prompt_token_ids": [101, 102], "completion_token_ids": [201, 202, 248046],
                         "prompt_tokens": 2, "completion_tokens": 3, "layer_ids": [3, 9],
                         "anchors": ["pre_gen", "post_gen"], "feature_shape": [2, 2, 4]}
        for name in ("prompt_token_ids", "completion_token_ids"):
            self.manifest[name + "_sha256"] = digest(self.manifest[name])
        self.received = []

    def encode_features(self, x, layers=None, anchors=None):
        stream = io.BytesIO()
        np.savez_compressed(stream, X=x, layer_ids=[3, 9] if layers is None else layers,
                            anchors=["pre_gen", "post_gen"] if anchors is None else anchors)
        return stream.getvalue()

    def http(self):
        def handler(request):
            self.received.append(request)
            artifact = request.url.path.startswith("/v1/traces/")
            key = "DEEPSWE_TEST_ARTIFACT_KEY" if artifact else "DEEPSWE_TEST_API_KEY"
            self.assertEqual(request.headers.get("Authorization"), "Bearer " + self.keys[key])
            if request.url.path == "/v1/model-info":
                return httpx.Response(200, json=self.info)
            if request.url.path == "/v1/chat/completions":
                self.assertEqual(json.loads(request.content), self.request)
                if self.http_status != 200:
                    return httpx.Response(self.http_status, json=self.http_error)
                content = b": heartbeat\n\n" + b"".join(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode() for chunk in self.chunks)
                if self.done:
                    content += b"data: [DONE]\n\n"
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=FragmentedSSE(content))
            if request.url.path == f"/v1/traces/{self.trace_id}/features.npz":
                return httpx.Response(200, content=self.feature_bytes)
            if request.url.path == f"/v1/traces/{self.trace_id}":
                return httpx.Response(200, json=self.manifest)
            self.fail(f"Unexpected in-memory HTTP route: {request.url.path}")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        return client

    def acting(self):
        return ActivationClient(self.settings, client=self.http())

    def test_stream_aggregates_fragmented_native_tool_calls_usage_and_reasoning(self):
        client = self.acting()
        messages, tools = deepcopy(self.messages), deepcopy(self.tools)
        response, request = client.complete(messages, tools, seed=7)
        self.assertEqual(response, self.response)
        self.assertEqual(request, self.request)
        self.assertEqual(request["temperature"], 0.0)
        self.assertEqual(request["stream_options"], {"include_usage": True})
        self.assertEqual([call["id"] for call in response["choices"][0]["message"]["tool_calls"]], ["call_0", "call_1"])
        self.assertEqual(client.attempts, [{"request_sha256": digest(request), "status": "completed", "trace_id": self.trace_id}])
        self.assertEqual(messages, self.messages)
        self.assertEqual(tools, self.tools)
        messages[0]["content"] = "changed after dispatch"
        self.assertEqual(request["messages"][0]["content"], self.messages[0]["content"])

    def test_uncaptured_turn_admits_exact_tokens_without_fetching_a_feature_file(self):
        self.request["capture_activations"] = False
        self.manifest["request_sha256"] = digest(self.request)
        for key in ("features_sha256", "feature_shape"):
            self.manifest.pop(key)
        client = self.acting()
        response, request = client.complete(self.messages, self.tools, seed=7, capture_activations=False)
        folder = self.root / "uncaptured"
        manifest = client.trace(request, response, self.info, folder)
        self.assertEqual(manifest["prompt_token_ids"], [101, 102])
        self.assertTrue((folder / "manifest.json").is_file())
        self.assertFalse(any(item.url.path.endswith("/features.npz") for item in self.received))
        with self.assertRaises(TraceValidationError):
            client.features(request, response, self.info, folder)

    def test_exact_trace_features_are_saved_with_separate_artifact_credentials(self):
        client = self.acting()
        self.assertEqual(client.identity(), self.info)
        response, request = client.complete(self.messages, self.tools, seed=7)
        x, manifest = client.features(request, response, self.info, self.root / "trace")
        np.testing.assert_array_equal(x, self.x)
        self.assertEqual(x.dtype, np.float16)
        self.assertEqual(manifest, self.manifest)
        self.assertEqual((self.root / "trace" / "features.npz").read_bytes(), self.feature_bytes)
        self.assertEqual(json.loads((self.root / "trace" / "manifest.json").read_text()), self.manifest)
        exported = json.dumps(client.attempts) + json.dumps(client.settings) + (self.root / "trace" / "manifest.json").read_text()
        for value in self.keys.values():
            self.assertNotIn(value, exported)
        self.assertEqual(len([request for request in self.received if "/traces/" in request.url.path]), 2)

    def test_production_identity_rejects_cpu_other_providers_roles_accounts_and_revision_drift(self):
        original = deepcopy(self.info)
        changes = [("provider", "local"), ("account", "another account"), ("pod_id", ""), ("device", "cpu"),
                   ("test_mode", True), ("role", "user"), ("extract_activations", False),
                   ("model", "other/model"), ("model_revision", "c" * 40), ("resolved_model_revision", None),
                   ("tokenizer_revision", ""), ("resolved_tokenizer_revision", "c" * 40),
                   ("tokenizer_sha256", None), ("checkpoint_manifest_sha256", ""), ("software_versions", {}),
                   ("chat_template_sha256", "mutable"), ("layer_ids", [99]), ("anchors", ["future"]),
                   ("service", "ordinary-openai-api"), ("protocol", "wrong-protocol")]
        for field, value in changes:
            self.info = {**original, field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.acting().identity()
        self.info = original
        self.assertEqual(self.acting().identity(), original)

    def test_identity_budget_guard_rejects_completion_and_context_overflow(self):
        for changes in ({"max_new_tokens": 15}, {"context_limit": 16}):
            original = self.info
            self.info = {**self.info, **changes}
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "budget"):
                self.acting().identity()
            self.info = original

    def test_context_preflight_reserves_completion_and_requires_explicit_matching_service_setting(self):
        info = {**self.info, "context_limit": 32768, "max_new_tokens": 4096}
        settings = validate_settings({**self.settings, "max_tokens": 4096, "expected_context_limit": 32768})
        capacity = context_capacity(info, settings)
        self.assertEqual(capacity["effective_prompt_tokens"], 28672)
        self.assertEqual(capacity["gpu_horizon_validation"], "pending")
        self.assertEqual(capacity["prompt_overflow_policy"], "reject_without_truncation")
        with self.assertRaisesRegex(ValueError, "context/completion budget"):
            context_capacity({**info, "context_limit": 65536}, settings)
        explicit = validate_settings({**settings, "expected_context_limit": 65536})
        self.assertEqual(context_capacity({**info, "context_limit": 65536}, explicit)["effective_prompt_tokens"], 61440)
        self.assertEqual(context_capacity({**info, "context_limit": 65536}, explicit)["gpu_horizon_validation"], "pending")
        for value in (None, True, 4096, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_settings({**settings, "expected_context_limit": value})

    def test_cancellation_closes_the_active_stream_and_aborts_without_another_request(self):
        entered, released = threading.Event(), threading.Event()
        class Stream(httpx.SyncByteStream):
            closed = False
            def __iter__(stream):
                yield ("data: " + json.dumps(self.chunks[0]) + "\n\n").encode()
                entered.set()
                if not released.wait(2):
                    raise AssertionError("cancellation did not close the active response")
                raise httpx.ReadError("stream closed by actor deadline")
            def close(stream):
                stream.closed = True
                released.set()
        stream, errors = Stream(), []
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))
        http = httpx.Client(transport=transport)
        self.addCleanup(http.close)
        client = ActivationClient(self.settings, client=http)
        def run():
            try:
                client.complete(self.messages, self.tools, seed=7)
            except BaseException as error:
                errors.append(error)
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        self.assertTrue(entered.wait(2))
        client.cancel()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertTrue(stream.closed)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], asyncio.CancelledError)
        self.assertEqual(client.attempts[-1]["error_class"], "CancelledError")
        with self.assertRaises(asyncio.CancelledError):
            client.complete(self.messages, self.tools, seed=7)
        self.assertEqual(len(client.attempts), 2)

    def test_self_consistent_trace_cannot_exceed_the_reserved_completion_prompt_allowance(self):
        ids = list(range(113))  # 128 context - 16 reserved output permits 112.
        self.manifest.update(prompt_token_ids=ids, prompt_tokens=len(ids), prompt_token_ids_sha256=digest(ids))
        self.usage.update(prompt_tokens=len(ids), total_tokens=len(ids) + 3)
        with self.assertRaisesRegex(TraceValidationError, "reserved-completion context allowance"):
            self.acting().features(self.request, self.response, self.info, self.root / "oversized")
        self.assertFalse((self.root / "oversized").exists())

    def test_identity_normalization_excludes_only_physical_pod_and_keeps_extractor_semantics(self):
        moved = {**self.info, "pod_id": "another-physical-pod"}
        self.assertEqual(normalized_identity(self.info), normalized_identity(moved))
        self.assertEqual(extractor_identity(self.info), extractor_identity(moved))
        self.assertNotEqual(normalized_identity(self.info), normalized_identity({**moved, "account": "different"}))
        self.assertNotEqual(extractor_identity(self.info), extractor_identity({**moved, "layer_ids": [3]}))
        self.assertNotEqual(extractor_identity(self.info), extractor_identity({**moved, "hybrid_kernel_backend": "optional-accelerated"}))

    def test_incomplete_or_wrong_model_stream_is_not_an_admitted_response(self):
        original = deepcopy(self.chunks)
        cases = ("done", "usage", "finish", "model", "trace")
        for case in cases:
            self.chunks, self.done = deepcopy(original), True
            if case == "done":
                self.done = False
            elif case == "usage":
                self.chunks[-1].pop("usage")
            elif case == "finish":
                self.chunks[-1]["choices"][0]["finish_reason"] = None
            elif case == "model":
                self.chunks[-1]["model"] = "wrong/model"
            else:
                self.chunks[2]["id"] = "chatcmpl-" + "2" * 32
            client = self.acting()
            with self.subTest(case=case), self.assertRaises(TraceValidationError):
                client.complete(self.messages, self.tools, seed=7)
            self.assertEqual(client.attempts[-1]["status"], "error")

    def test_intermediate_wrong_model_chunk_is_rejected_even_if_final_model_matches(self):
        self.chunks[2]["model"] = "wrong/intermediate-model"
        with self.assertRaises(TraceValidationError):
            self.acting().complete(self.messages, self.tools, seed=7)

    def test_context_overflow_and_provider_errors_remain_distinct_without_secret_logs(self):
        self.http_status = 400
        self.http_error = {"error": {"code": "context_length_exceeded", "message": self.keys["DEEPSWE_TEST_API_KEY"]}}
        client = self.acting()
        with self.assertRaises(InferenceLimit) as captured:
            client.complete(self.messages, self.tools, seed=7)
        self.assertEqual(captured.exception.classification, "context_limit")
        self.assertNotIn(self.keys["DEEPSWE_TEST_API_KEY"], str(captured.exception))
        receipt = client.attempts[-1]["context_error"]
        self.assertEqual(receipt["configured_context_tokens"], 128)
        self.assertEqual(receipt["reserved_output_tokens"], 16)
        self.assertEqual(receipt["http_status"], 400)
        self.assertEqual(receipt["message"], "[redacted]")
        self.http_status = 503
        self.http_error = {"error": {"code": "inference_error", "message": self.keys["DEEPSWE_TEST_API_KEY"]}}
        with self.assertRaises(InferenceUnavailableError):
            client.complete(self.messages, self.tools, seed=7)
        self.http_status = 200
        self.chunks = [{"error": {"message": self.keys["DEEPSWE_TEST_API_KEY"]}}]
        with self.assertRaises(InferenceUnavailableError):
            client.complete(self.messages, self.tools, seed=7)
        self.assertTrue(all(row["status"] == "error" for row in client.attempts))
        self.assertNotIn(self.keys["DEEPSWE_TEST_API_KEY"], json.dumps(client.attempts))

    def test_provider_oom_records_specific_reason_without_provider_body_or_credentials(self):
        self.http_status = 500
        self.http_error = {"error": {"message": "CUDA out of memory: " + self.keys["DEEPSWE_TEST_API_KEY"]}}
        client = self.acting()
        with self.assertRaises(InferenceUnavailableError):
            client.complete(self.messages, self.tools, seed=7)
        self.assertEqual(client.attempts[-1]["failure_code"], "out_of_memory")
        self.assertEqual(client.attempts[-1]["http_status"], 500)
        self.assertNotIn(self.keys["DEEPSWE_TEST_API_KEY"], json.dumps(client.attempts))
        self.assertNotIn("CUDA out of memory", json.dumps(client.attempts))

    def test_wrong_request_response_model_trace_hash_or_truncation_is_rejected(self):
        original = deepcopy(self.manifest)
        for case in ("request", "request_hash", "response", "model", "trace", "feature_hash", "truncated", "role"):
            self.manifest = deepcopy(original)
            if case == "request":
                self.manifest["request"]["messages"][0]["content"] = "different native prompt"
            elif case == "request_hash":
                self.manifest["request_sha256"] = "0" * 64
            elif case == "response":
                self.manifest["response"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"command":"false"}'
            elif case == "model":
                self.manifest["model_info"]["model_revision"] = "e" * 40
            elif case == "trace":
                self.manifest["trace_id"] = "chatcmpl-" + "2" * 32
            elif case == "feature_hash":
                self.manifest["features_sha256"] = "0" * 64
            elif case == "truncated":
                self.manifest["truncated"] = True
            else:
                self.manifest["role"] = "user"
            folder = self.root / case
            with self.subTest(case=case), self.assertRaises(TraceValidationError):
                self.acting().features(self.request, self.response, self.info, folder)
            self.assertFalse(folder.exists())

    def test_exact_token_lists_counts_and_hashes_are_verified(self):
        original = deepcopy(self.manifest)
        for prefix in ("prompt", "completion"):
            for case in ("empty", "bool", "negative", "count", "hash"):
                self.manifest = deepcopy(original)
                name = prefix + "_token_ids"
                if case in ("empty", "bool", "negative"):
                    self.manifest[name] = [] if case == "empty" else [True] if case == "bool" else [-1]
                    self.manifest[name + "_sha256"] = digest(self.manifest[name])
                elif case == "count":
                    self.manifest[prefix + "_tokens"] += 1
                else:
                    self.manifest[name + "_sha256"] = "0" * 64
                with self.subTest(prefix=prefix, case=case), self.assertRaises(TraceValidationError):
                    self.acting().features(self.request, self.response, self.info, self.root / prefix / case)

    def test_self_consistent_changed_token_counts_must_match_admitted_stream_usage(self):
        original = deepcopy(self.manifest)
        response = deepcopy(self.response)
        for case in ("prompt", "completion", "total"):
            self.manifest, self.response = deepcopy(original), deepcopy(response)
            if case == "total":
                self.response["usage"]["total_tokens"] = 99
                self.manifest["response"] = deepcopy(self.response)
            else:
                self.manifest[case + "_token_ids"].append(103)
                self.manifest[case + "_tokens"] += 1
                self.manifest[case + "_token_ids_sha256"] = digest(self.manifest[case + "_token_ids"])
            with self.subTest(case=case), self.assertRaises(TraceValidationError):
                self.acting().features(self.request, self.response, self.info, self.root / case / "usage-mismatch")

    def test_wrong_feature_shape_dtype_layer_anchor_or_nonfinite_values_are_rejected(self):
        original = deepcopy(self.manifest)
        for case in ("hidden", "rows", "dtype", "layer", "anchor", "nan", "manifest_shape"):
            self.manifest = deepcopy(original)
            x, layers, anchors = self.x.copy(), [3, 9], ["pre_gen", "post_gen"]
            if case == "hidden":
                x = x[:, :, :3]
            elif case == "rows":
                x = x[:1]
            elif case == "dtype":
                x = x.astype(np.float32)
            elif case == "layer":
                layers = [3, 10]
            elif case == "anchor":
                anchors.reverse()
            elif case == "nan":
                x[0, 0, 0] = np.nan
            else:
                self.manifest["feature_shape"] = [2, 2, 5]
            self.feature_bytes = self.encode_features(x, layers, anchors)
            self.manifest["features_sha256"] = hashlib.sha256(self.feature_bytes).hexdigest()
            with self.subTest(case=case), self.assertRaises(TraceValidationError):
                self.acting().features(self.request, self.response, self.info, self.root / case)

    def test_invalid_trace_id_fails_before_artifact_http(self):
        with self.assertRaises(TraceValidationError):
            self.acting().features(self.request, {**self.response, "id": "../../other-task"}, self.info, self.root / "bad")
        self.assertEqual(self.received, [])

    def test_settings_reject_embedded_credentials_mutable_revisions_and_bad_transport(self):
        for changes in ({"api_key": "secret"}, {"token": "secret"}, {"headers": {}}, {"model_revision": "main"},
                        {"base_url": "http://remote.example/v1"}, {"base_url": "https://user:secret@example.test/v1"},
                        {"base_url": "https://example.test/v1?token=secret"}, {"base_url": "https://example.test/v1#private"},
                        {"api_key_env": "NOT AN ENV NAME"}, {"max_tokens": True}, {"timeout_seconds": float("nan")},
                        {"temperature": True}, {"top_p": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_settings({**self.settings, **changes})
        original = deepcopy(self.settings)
        self.assertEqual(validate_settings(self.settings), original)
        self.assertEqual(self.settings, original)

    def test_short_or_missing_environment_credentials_are_rejected_without_exposing_values(self):
        for name in self.keys:
            with patch.dict(os.environ, {name: "private-short"}):
                with self.subTest(name=name), self.assertRaises(ValueError) as captured:
                    ActivationClient(self.settings, client=self.http())
                self.assertNotIn("private-short", str(captured.exception))
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            ActivationClient(self.settings, client=self.http())

    def test_borrowed_http_client_remains_open_and_owned_client_can_be_closed_without_network(self):
        borrowed = self.http()
        client = ActivationClient(self.settings, client=borrowed)
        client.close()
        self.assertFalse(borrowed.is_closed)
        owned = ActivationClient(self.settings)
        owned.close()
        self.assertTrue(owned.client.is_closed)


if __name__ == "__main__":
    unittest.main()
