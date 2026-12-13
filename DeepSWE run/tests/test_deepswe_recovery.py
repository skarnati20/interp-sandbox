"""Offline failure classification and bounded model-readiness recovery."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from scripts.collect_deepswe import main as collect_main
from src.benchmark.deepswe.common import atomic_json
from src.benchmark.deepswe.recovery import (RecoveryServiceUnavailable, attempt_failure, recovery_policy,
                                           service_failure_code, wait_for_model)


class TestRecovery(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_oom_reason_is_recorded_without_exporting_provider_text(self):
        self.assertEqual(service_failure_code({"message": "CUDA out of memory: private error details"}, 500), "out_of_memory")
        self.assertEqual(service_failure_code({"code": "context_length_exceeded"}, 400), "context_limit")
        self.assertEqual(service_failure_code({}, 401), "authentication_error")
        self.assertEqual(service_failure_code({}, 429), "rate_limited")
        self.assertEqual(service_failure_code({}, 503), "service_unavailable")
        self.assertEqual(service_failure_code({}, 400), "request_error")

    def test_wrapped_native_oom_is_detected_and_cutoffs_are_not_retried(self):
        atomic_json(self.root / "attempt_status.json", {"error_class": "ValueError",
                    "error": "Native verifier did not produce a valid binary terminal outcome"})
        atomic_json(self.root / "native_outcome.json", {"infrastructure_error": {
            "exception_type": "RetryError", "exception_message": "Future raised InferenceUnavailableError"}})
        atomic_json(self.root / "provider_attempts.json", [{"status": "error", "failure_code": "out_of_memory"}])
        self.assertEqual(attempt_failure(self.root), "out_of_memory")
        atomic_json(self.root / "cutoffs.json", {"reasons": ["context_limit"]})
        self.assertEqual(attempt_failure(self.root), "cutoff")

    def test_successful_provider_requests_and_agent_text_do_not_trigger_recovery(self):
        atomic_json(self.root / "native_outcome.json", {"success": False, "agent_calls": [{"response": "CUDA out of memory"}]})
        atomic_json(self.root / "provider_attempts.json", [{"status": "error", "failure_code": "out_of_memory"},
                                                          {"status": "completed"}])
        self.assertEqual(attempt_failure(self.root), "unclassified_error")
        atomic_json(self.root / "attempt_status.json", {"error_class": "TraceValidationError", "error": "bad token IDs"})
        self.assertEqual(attempt_failure(self.root), "validation_error")
        atomic_json(self.root / "attempt_status.json", {"status": "interrupted"})
        self.assertEqual(attempt_failure(self.root), "cancelled")
        atomic_json(self.root / "attempt_status.json", {"returncode": -9})
        self.assertEqual(attempt_failure(self.root), "worker_killed")

    def test_model_readiness_recovers_transient_connection_and_verifies_identity(self):
        now, calls = [0.0], []
        expected = {"model": "pinned", "revision": "same"}
        class Client:
            def identity(self):
                calls.append(True)
                if len(calls) < 3:
                    raise httpx.ConnectError("offline")
                return {**expected, "pod_id": "deployment-only"}
        def sleep(seconds):
            now[0] += seconds
        info = wait_for_model(Client(), expected, timeout_seconds=5, sleep=sleep, monotonic=lambda: now[0])
        self.assertEqual(info["model"], "pinned")
        self.assertEqual((len(calls), now[0]), (3, 2))
        with self.assertRaisesRegex(ValueError, "identity changed"):
            wait_for_model(Client(), {"model": "different"}, timeout_seconds=5, sleep=sleep, monotonic=lambda: now[0])

    def test_unavailable_model_has_a_deadline_and_bad_credentials_are_not_retried(self):
        now = [0.0]
        class Offline:
            def identity(self):
                raise httpx.ConnectError("offline")
        def sleep(seconds):
            now[0] += seconds
        with self.assertRaises(RecoveryServiceUnavailable):
            wait_for_model(Offline(), timeout_seconds=3, sleep=sleep, monotonic=lambda: now[0])
        self.assertEqual(now[0], 3)
        class Unauthorized:
            def identity(self):
                response = httpx.Response(401, request=httpx.Request("GET", "http://localhost/v1/models"))
                response.raise_for_status()
        with self.assertRaises(httpx.HTTPStatusError):
            wait_for_model(Unauthorized(), timeout_seconds=3, sleep=sleep, monotonic=lambda: now[0])
        self.assertEqual(now[0], 3)

    def test_invalid_retry_policy_is_rejected(self):
        for values in ((-1, 0, 5), (11, 0, 5), (True, 0, 5), (2, float("nan"), 5), (2, 0, 0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                recovery_policy(*values)

    def test_collection_cli_enables_two_bounded_retries_by_default(self):
        repo = Path(__file__).resolve().parents[1]
        atomic_json(self.root / "images.json", {})
        with patch("scripts.collect_deepswe.collect", return_value={"status": "complete"}) as collect:
            with redirect_stdout(io.StringIO()):
                result = collect_main(["--plan", str(repo / "configs/deepswe/plan.experiment.qwen4.40-20.cv.json"),
                    "--config", str(repo / "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json"),
                    "--images", str(self.root / "images.json"), "--output_dir", str(self.root / "run"),
                    "--partition", "train", "--new_train_only"])
        self.assertEqual(result, 0)
        self.assertEqual(collect.call_args.kwargs["max_infrastructure_retries"], 2)
        self.assertEqual(collect.call_args.kwargs["retry_backoff_seconds"], 30)
        self.assertTrue(collect.call_args.args[2]["new_train_only"])


if __name__ == "__main__":
    unittest.main()
