"""Capacity orchestration uses in-memory HTTP; no GPU/service/Docker is run."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from scripts.check_deepswe_capacity import main
from src.benchmark.deepswe import capacity, capacity_prompts
from src.benchmark.deepswe.common import digest
from src.benchmark.deepswe.inference import ACCOUNT, ActivationClient


class TestDeepSWECapacity(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.keys = {"CAPACITY_API_KEY": "offline-capacity-key-private", "CAPACITY_ARTIFACT_KEY": "offline-artifact-key-private"}
        environment = patch.dict(os.environ, self.keys)
        environment.start()
        self.addCleanup(environment.stop)
        self.config = {"model": {"base_url": "http://127.0.0.1:18080/v1", "model": capacity.MODEL,
                                "model_revision": capacity.REVISION, "expected_context_limit": capacity.CONTEXT_TOKENS,
                                "api_key_env": "CAPACITY_API_KEY", "artifact_key_env": "CAPACITY_ARTIFACT_KEY",
                                "max_tokens": 4096, "temperature": 0.7, "timeout_seconds": 60}}
        self.model_config = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120,
                             "num_hidden_layers": 64, "max_position_embeddings": capacity.CONTEXT_TOKENS}}
        self.info = {"schema_version": 1, "service": "interp-bizagent-inference", "protocol": "bizagent-native-tools-v1",
                     "model": capacity.MODEL, "model_revision": capacity.REVISION, "resolved_model_revision": capacity.REVISION,
                     "tokenizer": capacity.MODEL, "tokenizer_revision": capacity.REVISION, "resolved_tokenizer_revision": capacity.REVISION,
                     "role": "assistant", "provider": "runpod", "account": ACCOUNT, "pod_id": "offline-fixture-not-a-live-pod",
                     "device": "cuda", "test_mode": False, "extract_activations": True, "context_limit": capacity.CONTEXT_TOKENS,
                     "max_new_tokens": 4096, "layer_ids": [32], "anchors": ["pre_gen", "post_gen"], "hidden_size": 5120,
                     "num_hidden_layers": 64, "model_type": "qwen3_5", "text_model_type": "qwen3_5_text", "feature_dtype": "float16",
                     "tool_parser_family": "qwen3_5_xml", "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True},
                     "software_versions": {key: "offline-fixture" for key in ("python", "torch", "transformers", "tokenizers", "numpy")},
                     **{key: "a" * 64 for key in ("chat_template_sha256", "tokenizer_sha256", "inference_code_sha256",
                                                 "generation_config_sha256", "checkpoint_manifest_sha256", "model_source_sha256")},
                     "model_config_sha256": digest(self.model_config)}
        self.posts, self.traces, self.identity_calls = [], {}, 0
        self.failure, self.fail_target, self.delay = None, capacity.STAGES[1], 0
        self.client_instances = []
        self.fail_cleanup = False
        stream = io.BytesIO()
        np.savez_compressed(stream, X=np.ones((2, 1, 5120), dtype=np.float16), layer_ids=[32], anchors=["pre_gen", "post_gen"])
        self.feature_bytes = stream.getvalue()
        self.patches = [
            patch.object(capacity_prompts, "load_capacity_tokenizer", return_value=object()),
            patch.object(capacity_prompts, "build_capacity_messages", side_effect=lambda tokenizer, info, target, **kwargs: [{"role": "user", "content": str(target)}]),
            patch.object(capacity_prompts, "rendered_capacity_identity", side_effect=self.render),
            patch.object(capacity, "ActivationClient", side_effect=self.client),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def render(self, tokenizer, info, messages, **kwargs):
        target = int(messages[0]["content"])
        ids = [42] * (target - 1) + [11]
        return {"prompt_token_ids": ids, "prompt_tokens": target, "prompt_token_ids_sha256": digest(ids),
                "messages_sha256": digest(messages), "tools_sha256": digest([])}

    def client(self, settings):
        http = httpx.Client(transport=httpx.MockTransport(self.handler))
        self.addCleanup(http.close)
        client = ActivationClient(settings, client=http)
        if self.fail_cleanup:
            client.close = lambda: (_ for _ in ()).throw(OSError("owned client close failed"))
            client.cancel = lambda: (_ for _ in ()).throw(OSError("owned client cancel failed"))
        self.client_instances.append(client)
        return client

    def handler(self, request):
        artifact = request.url.path.startswith("/v1/traces/")
        key = "CAPACITY_ARTIFACT_KEY" if artifact else "CAPACITY_API_KEY"
        self.assertEqual(request.headers["Authorization"], "Bearer " + self.keys[key])
        if request.url.path.endswith("/model-info"):
            self.identity_calls += 1
            if self.failure == "health" and self.posts:
                return httpx.Response(200, json={**self.info, "pod_id": "changed-after-inference"})
            return httpx.Response(200, json=self.info)
        if request.method == "POST":
            body = json.loads(request.content)
            target = int(body["messages"][0]["content"])
            self.posts.append(target)
            self.assertEqual(body["max_tokens"], 1)
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(body["tools"], [])
            if self.delay:
                time.sleep(self.delay)
            if self.failure in {"oom", "context", "interrupt"} and target == self.fail_target:
                if self.failure == "interrupt":
                    raise KeyboardInterrupt("owned capacity interruption")
                if self.failure == "context":
                    return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
                raise RuntimeError("CUDA out of memory " + self.keys["CAPACITY_API_KEY"])
            trace = "chatcmpl-" + f"{len(self.posts):032x}"
            usage = {"prompt_tokens": target, "completion_tokens": 1, "total_tokens": target + 1}
            response = {"id": trace, "model": capacity.MODEL, "usage": usage,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}]}
            ids = self.render(None, self.info, body["messages"])["prompt_token_ids"]
            if self.failure == "ids" and target == self.fail_target:
                ids[0] = 43
            manifest = {"trace_id": trace, "role": "assistant", "request": body, "request_sha256": digest(body),
                        "model_info": deepcopy(self.info), "model_config": self.model_config, "response": response,
                        "truncated": False, "prompt_token_ids": ids, "completion_token_ids": [248046],
                        "prompt_tokens": target, "completion_tokens": 1, "prompt_token_ids_sha256": digest(ids),
                        "completion_token_ids_sha256": digest([248046]), "features_sha256": hashlib.sha256(self.feature_bytes).hexdigest(),
                        "feature_shape": [2, 1, 5120], "layer_ids": [32], "anchors": ["pre_gen", "post_gen"], "duration_seconds": 0.25}
            if self.failure == "pod" and target == self.fail_target:
                manifest["model_info"]["pod_id"] = "different-pod"
            self.traces[trace] = manifest
            chunk = {"id": trace, "model": capacity.MODEL, "usage": usage,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "x"}, "finish_reason": "length"}]}
            return httpx.Response(200, content=("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
        trace = request.url.path.split("/")[3]
        return httpx.Response(200, content=self.feature_bytes) if artifact and request.url.path.endswith("features.npz") else httpx.Response(200, json=self.traces[trace])

    def run_check(self, name="capacity", **kwargs):
        return capacity.check_capacity(self.config, self.root / name, **kwargs)

    def test_all_five_exact_stages_gate_full_capacity_and_preserve_artifacts_without_benchmark_labels(self):
        report = self.run_check()
        self.assertEqual(self.posts, list(capacity.STAGES))
        self.assertEqual(report["full_context_status"], "validated")
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["stages"][-1]["total_tokens"], 262144)
        self.assertEqual(report["decode_4096_tokens_status"], "not_validated")
        self.assertEqual(report["benchmark_horizon_status"], "not_validated")
        self.assertEqual(report["server_phase_memory_telemetry"]["status"], "unavailable")
        self.assertFalse((self.root / "capacity" / "episodes").exists())
        self.assertNotIn("probe_eligible", json.dumps(report))
        for stage in report["stages"]:
            self.assertEqual(stage["feature_shape"], [2, 1, 5120])
            self.assertEqual(stage["planned_prompt_token_ids_sha256"], stage["admitted_prompt_token_ids_sha256"])
            self.assertEqual(stage["server_duration_seconds"], 0.25)
        self.assertTrue(all(file_digest == hashlib.sha256((self.root / "capacity" / name).read_bytes()).hexdigest()
                            for name, file_digest in report["files"].items()))
        serialized = (self.root / "capacity" / "capacity_report.json").read_text()
        self.assertTrue(all(value not in serialized for value in self.keys.values()))

    def test_highest_stage_alone_or_a_partial_prefix_never_validates_full_context(self):
        for index, stages in enumerate(((capacity.STAGES[-1],), capacity.STAGES[:2])):
            report = self.run_check(f"subset-{index}", stages=stages)
            self.assertEqual(report["full_context_status"], "not_validated")
            self.assertEqual(report["status"], "partial")

    def test_explicit_client_or_tokenizer_injection_is_fixture_only_even_if_every_stage_passes(self):
        report = self.run_check(tokenizer=object())
        self.assertEqual(report["status"], "fixture_only")
        self.assertEqual(report["validation_backend"], "injected_cpu_fixture")
        self.assertEqual(report["full_context_status"], "not_validated")
        injected = self.client(capacity._settings(self.config, 180))
        report = self.run_check("injected-client", client=injected, stages=capacity.STAGES[:1])
        self.assertEqual(report["validation_backend"], "injected_cpu_fixture")
        self.assertEqual(report["full_context_status"], "not_validated")

    def test_oom_context_and_equal_length_wrong_ids_fail_closed_before_later_stages(self):
        for case in ("oom", "context", "ids", "pod"):
            self.posts, self.failure = [], case
            with self.subTest(case=case), self.assertRaises(capacity.CapacityCheckError):
                self.run_check(case)
            report = json.loads((self.root / case / "capacity_report.json").read_text())
            self.assertEqual(self.posts, list(capacity.STAGES[:2]))
            self.assertEqual([stage["status"] for stage in report["stages"]], ["passed", "failed"])
            self.assertEqual(report["full_context_status"], "not_validated")
            self.assertTrue(all(value not in json.dumps(report) for value in self.keys.values()))
            self.assertIn("completion_request_wall_seconds", report["stages"][-1])
            attempts = json.loads((self.root / case / "provider_attempts.json").read_text())
            self.assertEqual(len(attempts), 2)
            if case in {"oom", "context"}:
                self.assertEqual(attempts[-1]["status"], "error")
                self.assertIn("request_sha256", attempts[-1])
                self.assertEqual(report["stages"][-1]["trace_status"], "unavailable")

    def test_service_config_declaration_is_insufficient_without_native_trace_position_support(self):
        self.model_config["text_config"]["max_position_embeddings"] = 65536
        self.info["model_config_sha256"] = digest(self.model_config)
        with self.assertRaisesRegex(capacity.CapacityCheckError, "native 262144"):
            self.run_check(stages=capacity.STAGES[:1])
        self.assertEqual(len(self.posts), 1)

    def test_post_stage_health_identity_drift_stops_before_another_stage(self):
        self.failure = "health"
        with self.assertRaisesRegex(capacity.CapacityCheckError, "identity changed after"):
            self.run_check()
        self.assertEqual(self.posts, [capacity.STAGES[0]])

    def test_keyboard_and_timeout_primaries_survive_save_cancel_and_close_failures(self):
        self.fail_cleanup = True
        original = capacity.atomic_json
        def fail_diagnostics(path, value):
            if path.name == "capacity_report.json" and value["status"] in {"failed", "interrupted"}:
                raise OSError("diagnostic disk unavailable")
            return original(path, value)
        self.failure, self.fail_target = "interrupt", capacity.STAGES[0]
        with patch.object(capacity, "atomic_json", side_effect=fail_diagnostics):
            with self.assertRaisesRegex(KeyboardInterrupt, "owned capacity interruption"):
                self.run_check("interrupt-cleanup")
        self.failure, self.delay, self.posts = None, 0.1, []
        with patch.object(capacity, "atomic_json", side_effect=fail_diagnostics):
            with self.assertRaisesRegex(TimeoutError, "deadline exceeded"):
                self.run_check("timeout-cleanup", stages=capacity.STAGES[:1], stage_timeout_seconds=0.02)

    def test_source_drift_is_rejected_and_report_cannot_claim_capacity(self):
        original = capacity.implementation_identity()
        with patch.object(capacity, "implementation_identity", side_effect=[original, original, {"changed": "source"}]):
            with self.assertRaisesRegex(capacity.CapacityCheckError, "implementation changed"):
                self.run_check(stages=capacity.STAGES[:1])
        self.assertEqual(json.loads((self.root / "capacity" / "capacity_report.json").read_text())["full_context_status"], "not_validated")

    def test_keyboard_interrupt_and_wall_deadline_stop_requests_and_preserve_primary(self):
        self.failure = "interrupt"
        with self.assertRaises(KeyboardInterrupt):
            self.run_check("interrupt")
        self.assertEqual(json.loads((self.root / "interrupt" / "capacity_report.json").read_text())["status"], "interrupted")
        self.failure, self.delay, self.posts = None, 0.1, []
        with self.assertRaises(TimeoutError):
            self.run_check("deadline", stages=capacity.STAGES[:1], stage_timeout_seconds=0.02)
        self.assertLessEqual(len(self.posts), 1)
        self.assertEqual(json.loads((self.root / "deadline" / "capacity_report.json").read_text())["full_context_status"], "not_validated")

    def test_fresh_output_invalid_stages_budgets_and_model_fail_before_requests(self):
        output = self.root / "existing"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_check("existing")
        for kwargs in ({"stages": []}, {"stages": [1]}, {"stages": list(reversed(capacity.STAGES))}, {"stage_timeout_seconds": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_check(**kwargs)
        self.config["model"]["model_revision"] = "b" * 40
        with self.assertRaises(ValueError):
            self.run_check()
        self.assertEqual(self.posts, [])

    def test_cli_uses_explicit_time_budgets_and_cached_tokenizer_option(self):
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config))
        with patch("scripts.check_deepswe_capacity.check_capacity", return_value={"purpose": "capacity_only"}) as run:
            with patch("builtins.print"):
                main(["--config", str(config), "--output_dir", str(self.root / "out"), "--stages", "32768",
                      "--stage_timeout_seconds", "10", "--wall_clock_seconds", "20", "--artifact_timeout_seconds", "5",
                      "--cache_dir", str(self.root / "cached")])
        self.assertEqual(run.call_args.kwargs["stages"], [32768])
        self.assertEqual(run.call_args.kwargs["wall_clock_seconds"], 20)
        self.assertEqual(run.call_args.kwargs["cache_dir"], self.root / "cached")

    def test_cli_failure_is_nonzero_and_emits_only_redacted_report_without_raw_cause(self):
        self.failure = "oom"
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config))
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as stopped:
            main(["--config", str(config), "--output_dir", str(self.root / "cli-failure")])
        self.assertEqual(stopped.exception.code, 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "failed")
        self.assertTrue(all(value not in output.getvalue() for value in self.keys.values()))


if __name__ == "__main__":
    unittest.main()
