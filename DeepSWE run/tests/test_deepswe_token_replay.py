"""Local contract and rollout-to-probe tests for DeepSWE exact-token replay."""
from copy import deepcopy
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from scripts.predict_deepswe import main as predict_main
from scripts.probe_deepswe import main as probe_main
from scripts.replay_deepswe_activations import main as replay_main
from src.benchmark.deepswe.baselines import prefix_statistics
from src.benchmark.deepswe.collection import collect, collect_episode, completion_records, validate_config
from src.benchmark.deepswe.common import atomic_json, digest, file_digest, publish_episode
from src.benchmark.deepswe.inference import InferenceLimit, InferenceUnavailableError, TraceValidationError
from src.benchmark.deepswe.forecast import FrozenPredictor, retrospective_predictions, score_replay_experiment
from src.benchmark.deepswe.plans import load_plan, selected_tasks
from src.benchmark.deepswe.token_replay import replay_collection
from src.benchmark.deepswe.vllm import VLLMRolloutClient, validate_token_trace

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/deepswe/collection.experiment.vllm.json"
PLAN = ROOT / "configs/deepswe/plan.experiment.vllm.10-40.json"
TOOLS = [{"type": "function", "function": {"name": "read_record", "parameters": {"type": "object"}}}]


class RecordedVLLM:
    """Return vLLM token deltas, including a control token without a text delta."""

    def __init__(self, settings):
        self.settings = settings
        self.requests = []
        self.reply_change = lambda reply: reply
        self.response_override = None
        self.snapshot = settings["model_revision"]
        self.cap_hit_request = None

    def __call__(self, request):
        if request.headers.get("authorization") != "Bearer private-fixture-key":
            return httpx.Response(401)
        name = self.settings["model"]
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": self.settings["vllm_version"]})
        if request.url.path == "/v1/models":
            root = f"/hub/models--{name.replace('/', '--')}/snapshots/{self.snapshot}"
            return httpx.Response(200, json={"data": [{"id": name, "root": root,
                                                        "max_model_len": self.settings["expected_context_limit"]}]})
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        values = json.loads(request.content)
        self.requests.append(values)
        if self.response_override is not None:
            return self.response_override
        marker = int(values["messages"][-1]["content"])
        turn = len(self.requests)
        # vLLM can report tool_calls instead of length when tool parsing succeeds.
        final_ids = [99] if turn != self.cap_hit_request else [99] * (values["max_tokens"] - 2)
        completion_tokens = 2 + len(final_ids)
        reply = self.reply_change({"prompt_token_ids": [3, 9, marker]})
        chunks = [
            {**reply, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "token_ids": [7], "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 0, "id": "call_fixture", "type": "function",
                "function": {"name": "read_record", "arguments": "{"}}]}, "token_ids": [42], "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 0, "id": None, "function": {"arguments": "}"}}]}, "token_ids": final_ids, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": completion_tokens, "total_tokens": 3 + completion_tokens,
                                       "prompt_tokens_details": {"cached_tokens": 1}}},
        ]
        body = "".join(f"data: {json.dumps({'id': f'chatcmpl-{turn}', 'model': name, **chunk})}\n\n" for chunk in chunks)
        return httpx.Response(200, text=body + "data: [DONE]\n\n")


class TestTokenReplay(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = load_plan(PLAN)
        self.config = validate_config(json.loads(CONFIG.read_text()), self.plan)
        self.wire = RecordedVLLM(self.config["model"])
        self.transport = httpx.Client(transport=httpx.MockTransport(self.wire))
        self.addCleanup(self.transport.close)
        self.keys = patch.dict(os.environ, {"DEEPSWE_MODEL_API_KEY": "private-fixture-key"})
        self.keys.start()
        self.addCleanup(self.keys.stop)

    def client(self):
        return VLLMRolloutClient(self.config["model"], client=self.transport)

    def test_backend_pins_exact_snapshot_and_requires_full_token_receipts(self):
        client = self.client()
        info = client.identity()
        response, request = client.complete([{"role": "user", "content": "8"}], TOOLS, seed=0)
        trace = client.trace(request, response, info, self.root / "trace")
        self.assertEqual(trace["prompt_token_ids"], [3, 9, 8])
        self.assertEqual(trace["completion_token_ids"], [7, 42, 99])
        self.assertEqual(request["tool_choice"], "auto")
        self.assertTrue(request["stream"])
        self.assertEqual(request["max_tokens"], 16384)
        generation_config = ROOT / "tests/fixtures/qwen3_8_27b/generation_config.json"
        expected_stops = json.loads(generation_config.read_text())["eos_token_id"]
        self.assertEqual(self.wire.requests[-1]["stop_token_ids"], expected_stops)
        self.assertEqual(trace["request"]["stop_token_ids"], expected_stops)
        changed = deepcopy(trace)
        changed["request"]["stop_token_ids"].pop()
        changed["request_sha256"] = digest(changed["request"])
        with self.assertRaisesRegex(TraceValidationError, "request, or model identity"):
            validate_token_trace(changed, self.config["model"])
        self.assertTrue(request["return_token_ids"])
        self.assertEqual(response["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_record")
        self.assertEqual(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertEqual(response["usage"]["prompt_tokens_details"]["cached_tokens"], 1)
        self.assertEqual(client.attempts[-1]["terminal_choice"]["token_ids"], [99])
        self.assertGreaterEqual(client.attempts[-1]["first_token_seconds"], 0)
        self.wire.reply_change = lambda reply: {**reply, "prompt_token_ids": [3, 9]}
        with self.assertRaisesRegex(TraceValidationError, "usage disagrees"):
            client.complete([{"role": "user", "content": "8"}], TOOLS, seed=0)
        self.wire.reply_change = lambda reply: {**reply, "prompt_token_ids": [True, 9, 8]}
        with self.assertRaisesRegex(TraceValidationError, "Invalid|invalid"):
            client.complete([{"role": "user", "content": "8"}], TOOLS, seed=0)
        self.wire.snapshot = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned HF snapshot"):
            client.identity()

    def test_verifiable_context_error_is_distinct_from_infrastructure_error(self):
        client = self.client()
        self.wire.response_override = httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        with self.assertRaises(InferenceLimit):
            client.complete([{"role": "user", "content": "1"}], TOOLS, seed=0)

    def test_render_oom_saves_a_reason_code_without_exporting_the_error_body(self):
        def render_error(request):
            self.assertTrue(request.url.path.endswith("/render"))
            return httpx.Response(500, json={"error": {"message": "CUDA out of memory: private-fixture-key"}})
        with httpx.Client(transport=httpx.MockTransport(render_error)) as transport:
            client = VLLMRolloutClient(self.config["model"], client=transport)
            request = client.chat_request([{"role": "user", "content": "1"}], TOOLS, seed=0)
            with self.assertRaises(InferenceUnavailableError):
                client.render(request)
        self.assertEqual(client.attempts[-1]["failure_code"], "out_of_memory")
        self.assertEqual(client.attempts[-1]["stage"], "render")
        self.assertNotIn("private-fixture-key", json.dumps(client.attempts))

    def test_time_baseline_uses_first_dispatch_even_if_response_is_retried(self):
        events = [{"event": "episode_start", "monotonic_ns": 100}]
        for turn in range(1, 5):
            events.extend([{"event": "assistant_request_started", "assistant_turn": turn, "monotonic_ns": turn * 1000},
                           {"event": "assistant_response", "assistant_turn": turn, "monotonic_ns": turn * 1000 + 200,
                            "completion_tokens": turn}])
        events.extend([{"event": "assistant_request_started", "assistant_turn": 5, "monotonic_ns": 5100},
                       {"event": "assistant_request_started", "assistant_turn": 5, "monotonic_ns": 999999},
                       {"event": "assistant_response", "assistant_turn": 5, "monotonic_ns": 9999999,
                        "completion_tokens": 123456}])
        self.assertEqual(prefix_statistics(events, 1, boundary="request"),
                         {"generated_tokens": 0, "elapsed_seconds": 900 / 1e9})
        self.assertEqual(prefix_statistics(events, 5, boundary="request"),
                         {"generated_tokens": 10, "elapsed_seconds": 5000 / 1e9})

    def raw(self, partition):
        raw = self.root / f"rollouts-{partition}"
        config = deepcopy(self.config)
        config.update(partition=partition, model_identity=self.client().identity(), extractor_identity={},
                      layers=[], anchors=[], image_lock={"tasks": {
                          task["task_id"]: {} for task in selected_tasks(self.plan)}})
        atomic_json(raw / "selection.json", self.plan)
        atomic_json(raw / "run_config.json", config)
        return raw, config

    def publish(self, raw, settings, task, count, success, *, hit_cap=None, native_outcome=None):
        folder = self.root / "attempt" / task["task_id"]
        self.wire.cap_hit_request = len(self.wire.requests) + hit_cap if hit_cap is not None else None

        def mock_native(*_args, model_callback, before_verifier):
            for turn in range(1, count + 1):
                marker = 10 if turn == 1 else (20 if success else 30) + turn
                model_callback([{"role": "user", "content": str(marker)}], TOOLS)
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": success, "reward": int(success), "termination": "Submitted",
                    **(native_outcome or {})}

        record = collect_episode(self.root, self.root, self.root, task, 0, self.plan, settings, folder,
                                 runtime=mock_native, client=self.client())
        self.assertEqual(record["activation_turns"], [])
        self.assertFalse((folder / "features").exists())
        target = raw / "episodes" / task["task_id"] / "rollout_000"
        publish_episode(folder, target, record)
        return target

    def replay_engine(self):
        seen = []
        settings = self.config["model"]
        revision = settings["model_revision"]

        class Extractor:
            model_info = {"model": settings["model"], "tokenizer": settings["model"],
                          "model_revision": revision, "resolved_model_revision": revision,
                          "tokenizer_revision": revision, "resolved_tokenizer_revision": revision,
                          "context_limit": settings["expected_context_limit"],
                          "layer_ids": [32], "anchors": ["pre_gen"], "hidden_size": 2}

            def extract_pre_generation(self, ids):
                seen.append(ids)
                return np.array([[[ids[-1], ids[-1] % 2]]], dtype=np.float16)

        return Extractor(), seen

    def test_qwen4_replay_reuses_exact_ids_and_task_assignments_with_missing_and_resumed_tasks(self):
        from src.benchmark.deepswe.qwen4 import REPRESENTATION, profile_identity, release
        self.config = validate_config(json.loads((ROOT / "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json").read_text()),
                                      self.plan)
        settings = self.config["model"]
        manifest = {**profile_identity(settings), "model": settings["model"], "model_revision": settings["model_revision"],
                    "context_limit": settings["expected_context_limit"], "weights_verified": True,
                    "cpu_offload": False, "vllm_version": "qwen4-test-fixture",
                    "vllm_build_commit": release()["vllm_build_commit"]}
        settings["runtime_manifest"] = str(self.root / "runtime.json")
        atomic_json(Path(settings["runtime_manifest"]), manifest)
        self.wire = RecordedVLLM(settings)

        def handler(request):
            if request.url.path.endswith("/render"):
                body = json.loads(request.content)
                return httpx.Response(200, json={"token_ids": [3, 9, int(body["messages"][-1]["content"])]})
            if request.url.path == "/version":
                return httpx.Response(200, json={"version": "qwen4-test-fixture"})
            return self.wire(request)

        self.transport = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(self.transport.close)
        raw, config = self.raw("train")
        tasks = [task for task in selected_tasks(self.plan) if task["probe_split"] == "train"]
        self.publish(raw, config, tasks[0], 10, True)
        self.publish(raw, config, tasks[1], 5, False)
        engine, seen = self.replay_engine()
        engine.model_info.update(**profile_identity(settings), hidden_size=8192, base_hidden_size=2048,
                                 residual_streams=4, representation=REPRESENTATION, test_mode=False)

        def extract(ids):
            seen.append(ids)
            return np.full((1, 1, 8192), ids[-1], dtype=np.float16)

        engine.extract_pre_generation = extract
        output = self.root / "qwen4-features"
        first = replay_collection(raw, output, engine)
        self.assertEqual(first["status"], "incomplete")
        self.assertEqual(len(seen), 5)  # turns 1/5/10 and 1/5
        records = {(row["task_id"], row["probe_split"]): row for row in completion_records(
                       output, self.plan, json.loads((output / "run_config.json").read_text()))}
        self.assertEqual(set(records), {(task["task_id"], "train") for task in tasks[:2]})
        self.publish(raw, config, tasks[2], 5, True)
        resumed = replay_collection(raw, output, engine, resume=True)
        self.assertEqual(resumed["replayed_episodes"], 3)
        self.assertEqual(len(seen), 7)  # completed episodes were not replayed again
        self.assertEqual(json.loads((output / "selection.json").read_text()), self.plan)

    def test_missing_turn_five_class_blocks_replay_before_model_config_load(self):
        raw, config = self.raw("all")
        train = [task for task in selected_tasks(self.plan) if task["probe_split"] == "train"]
        test = next(task for task in selected_tasks(self.plan) if task["probe_split"] == "test")
        self.publish(raw, config, train[0], 5, True)
        self.publish(raw, config, train[1], 4, False)
        self.publish(raw, config, train[2], 6, False, hit_cap=6)
        self.publish(raw, config, test, 5, False)
        output = self.root / "gpu-replay"
        args = ["--rollouts", str(raw)]
        for options in (["--check_train_coverage"],
                        ["--service_config", str(self.root / "absent.json"), "--output_dir", str(output)]):
            with self.subTest(options=options), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(replay_main(args + options), 1)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["status"], "insufficient_class_coverage")
            self.assertEqual(report["class_counts"], {"success": 1, "failure": 0})
            self.assertEqual(report["early_completed"], 1)
            self.assertEqual(report["ineligible_rollouts"], 1)
            self.assertEqual(report["cutoffs"]["by_reason"], {"output_limit": 1})
            self.assertCountEqual(report["missing_rollouts"],
                                  [{"task_id": task["task_id"], "rollout_k": 0} for task in train[3:]])
        self.assertFalse(output.exists())

    def test_frozen_10_40_pipeline_uses_paired_train_and_test_and_request_boundary(self):
        self.assertEqual(self.plan["partition_counts"], {"train": 10, "test": 40})
        train = [task for task in selected_tasks(self.plan) if task["probe_split"] == "train"]
        test = [task for task in selected_tasks(self.plan) if task["probe_split"] == "test"]
        raw_train, train_config = self.raw("train")
        def publish_cases(raw, config, tasks):
            self.publish(raw, config, tasks[0], 10, True)
            self.publish(raw, config, tasks[1], 10, False)
            self.publish(raw, config, tasks[2], 1, True)
            limited = self.publish(raw, config, tasks[3], 6, True, hit_cap=6)
            native = json.loads((limited / "completion.json").read_text())["outcome"]
            self.assertEqual(native["cutoff_reasons"], ["output_limit"])
            self.assertTrue(native["native_success"])
            self.assertIsNone(native["success"])
            self.publish(raw, config, tasks[4], 5, False, native_outcome={
                "success": None, "censored": "context_limit", "classification": "context_limit", "termination": "InferenceLimit"})
        publish_cases(raw_train, train_config, train)
        for index, success in enumerate((True, True, False, False), start=5):
            self.publish(raw_train, train_config, train[index], 10, success)
        self.publish(raw_train, train_config, train[9], 5, True)
        raw_inventory = {path: file_digest(path) for path in raw_train.rglob("*") if path.is_file()}
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(replay_main(["--rollouts", str(raw_train), "--check_train_coverage"]), 0)
        coverage = json.loads(stdout.getvalue())
        self.assertEqual((coverage["checkpoint"], coverage["anchor"]), (5, "pre_gen"))
        self.assertEqual(coverage["distinct_tasks_per_class"], {"success": 4, "failure": 3})
        self.assertEqual(coverage["additional_checkpoints"]["10"]["distinct_tasks_per_class"],
                         {"success": 3, "failure": 3})
        self.assertEqual(coverage["early_completed"], 1)
        self.assertEqual(coverage["ineligible_rollouts"], 2)
        self.assertEqual(coverage["missing_rollouts"], [])
        engine, seen = self.replay_engine()
        features_train, features_test = self.root / "replay-train", self.root / "replay-test"
        replayed = replay_collection(raw_train, features_train, engine)
        self.assertEqual(replayed["replayed_episodes"], 10)
        self.assertEqual(replayed["cutoffs"]["by_reason"], {"context_limit": 1, "output_limit": 1})
        self.assertCountEqual(seen, [[3, 9, 10]] * 8 + [[3, 9, 25], [3, 9, 35], [3, 9, 30], [3, 9, 40]] * 3
                              + [[3, 9, 25]])
        self.assertEqual(raw_inventory, {path: file_digest(path) for path in raw_train.rglob("*") if path.is_file()})
        self.assertEqual(replay_collection(raw_train, features_train, engine, resume=True)["replayed_episodes"], 10)
        self.assertEqual(len(seen), 21)

        probe, report_dir = self.root / "probe", self.root / "score"
        with redirect_stdout(io.StringIO()):
            manifest = probe_main(["--plan", str(PLAN), "--data_dir", str(features_train), "--output_dir", str(probe),
                                   "--anchor", "pre_gen", "--checkpoints", "1", "5", "10", "--layer", "32"])
        self.assertEqual(manifest["primary_checkpoint"], 5)
        self.assertEqual(manifest["outcome_policy"], "natural_completion_only")
        self.assertEqual(manifest["training_coverage"]["cutoffs"]["rollout_count"], 2)
        self.assertEqual(manifest["training_min_agent_steps"], 10)
        sample_ids = []
        for turn, expected in ((1, 0), (5, 12), (10, 27)):
            rows = manifest["checkpoint_models"][str(turn)]["source_samples"]
            self.assertEqual(len(rows), 6)
            sample_ids.append({row["episode_id"] for row in rows})
            self.assertTrue(all(row["prefix_statistics"]["generated_tokens"] == expected for row in rows))
        self.assertEqual(sample_ids[0], sample_ids[1])
        self.assertEqual(sample_ids[1], sample_ids[2])
        raw_test, test_config = self.raw("test")
        test_config["probe_sha256"] = manifest["probe_sha256"]
        atomic_json(raw_test / "run_config.json", test_config)
        publish_cases(raw_test, test_config, test)
        self.publish(raw_test, test_config, test[5], 5, True)
        replay_collection(raw_test, features_test, engine)
        replay_config_path = features_test / "run_config.json"
        replay_config = json.loads(replay_config_path.read_text())
        changed_protocols = [
            {**replay_config, "model": {**replay_config["model"], "temperature": 0.2}},
            {**replay_config, "agent_timeout_seconds": replay_config["agent_timeout_seconds"] + 1},
        ]
        for changed in changed_protocols:
            atomic_json(replay_config_path, changed)
            with self.assertRaisesRegex(ValueError, "collection protocol differs"):
                retrospective_predictions(probe, features_test)
        atomic_json(replay_config_path, replay_config)
        with patch("src.benchmark.deepswe.images.validate_image_lock", return_value=train_config["image_lock"]), \
                patch("src.benchmark.deepswe.collection.verify_source", side_effect=AssertionError("Must reject before setup")):
            for index, (settings, artifact, reason) in enumerate(((self.config, None, "supply a frozen"),
                    ({**self.config, "agent_timeout_seconds": 99}, probe, "collection protocol differs"))):
                with self.assertRaisesRegex(ValueError, reason):
                    collect(self.root / f"blocked-{index}", self.plan, settings, deepswe_dir=self.root,
                            pier_dir=self.root, mini_dir=self.root, image_lock={}, partition="test", probe_dir=artifact)
            with self.assertRaisesRegex(AssertionError, "Must reject before setup"):
                collect(self.root / "protocol-matched", self.plan, self.config, deepswe_dir=self.root,
                        pier_dir=self.root, mini_dir=self.root, image_lock={}, partition="test", probe_dir=probe)
        with redirect_stdout(io.StringIO()):
            result = predict_main(["retrospective", "--probe", str(probe), "--data_dir", str(features_test),
                                   "--output_dir", str(report_dir)])
        self.assertEqual(result["mode"], "retrospective_prefix_analysis")
        self.assertEqual(result["checkpoints"]["1"]["scored_episodes"], 4)
        self.assertEqual(result["checkpoints"]["5"]["early_completed_episodes"], 1)
        self.assertEqual(result["checkpoints"]["5"]["missing_outcome_episodes"], 34)
        self.assertEqual(result["checkpoints"]["5"]["censored_episodes"], 2)
        self.assertEqual(result["cutoffs"]["by_reason"], {"context_limit": 1, "output_limit": 1})
        output_cutoff, = [row for row in result["cutoffs"]["rollouts"] if row["reasons"] == ["output_limit"]]
        self.assertEqual(output_cutoff["output_limit_turns"], [6])
        paired = result["paired_test_comparison"]
        self.assertEqual(paired["scored_episodes"], 3)
        self.assertEqual(paired["checkpoints"]["1"]["class_counts"], {"success": 2, "failure": 1})
        self.assertLess(paired["turn_5_minus_turn_1"]["failure_brier"], 0)
        later = result["turn_10_comparison"]
        self.assertEqual(later["status"], "scored")
        self.assertEqual(later["scored_episodes"], 2)
        self.assertEqual([row["class_counts"] for row in later["checkpoints"].values()],
                         [{"success": 1, "failure": 1}] * 3)
        self.assertIn("failure_brier", later["turn_10_minus_turn_5"])

    def test_sparse_turn_ten_keeps_primary_comparison(self):
        raw, config = self.raw("train")
        train = [task for task in selected_tasks(self.plan) if task["probe_split"] == "train"]
        for index, task in enumerate(train[:6]):
            self.publish(raw, config, task, 10 if index == 0 else 5, index % 2 == 0)
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(replay_main(["--rollouts", str(raw), "--check_train_coverage"]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["additional_checkpoints"]["10"]["status"],
                         "insufficient_class_coverage")
        features, probe = self.root / "features", self.root / "probe"
        engine, _ = self.replay_engine()
        replay_collection(raw, features, engine)
        with redirect_stdout(io.StringIO()):
            manifest = probe_main(["--plan", str(PLAN), "--data_dir", str(features), "--output_dir", str(probe),
                                   "--anchor", "pre_gen", "--checkpoints", "1", "5", "10", "--layer", "32"])
        self.assertEqual(manifest["checkpoints"], [1, 5])
        self.assertEqual(manifest["training_min_agent_steps"], 5)
        self.assertEqual(manifest["checkpoint_train_coverage"]["10"]["status"], "insufficient_train_coverage")
        report = score_replay_experiment(FrozenPredictor(probe), [], [], rollouts=1)
        self.assertEqual(set(report["paired_test_comparison"]["checkpoints"]), {"1", "5"})
        self.assertEqual(report["turn_10_comparison"]["status"], "insufficient_train_coverage")

    def test_natural_label_requires_submission_and_incomplete_attempts_keep_cutoff_evidence(self):
        raw, config = self.raw("train")
        task = next(t for t in selected_tasks(self.plan) if t["probe_split"] == "train")
        episode = self.publish(raw, config, task, 5, False,
                               native_outcome={"termination": "RepeatedFormatError", "classification": "agent_protocol_error"})
        outcome = json.loads((episode / "completion.json").read_text())["outcome"]
        self.assertEqual(outcome["cutoff_reasons"], ["agent_protocol_error"])
        self.assertFalse(outcome["probe_eligible"])
        self.assertIsNone(outcome["success"])
        with self.assertRaisesRegex(ValueError, "natural_completion_only"):
            validate_config({**self.config, "outcome_policy": "native_verifier"}, self.plan)
        with self.assertRaisesRegex(ValueError, "valid binary terminal outcome"):
            self.publish(raw, config, task, 5, False, hit_cap=3, native_outcome={
                "status": "missing", "reward": None, "infrastructure_error": {"exception_type": "VerifierTimeoutError"}})
        evidence = json.loads((self.root / "attempt" / task["task_id"] / "cutoffs.json").read_text())
        self.assertEqual(evidence, {"output_limit_turns": [3], "reasons": ["output_limit", "verifier_timeout"]})

    def test_bad_trace_and_replay_identity_fail_closed(self):
        raw, config = self.raw("train")
        task = next(t for t in selected_tasks(self.plan) if t["probe_split"] == "train")
        episode = self.publish(raw, config, task, 5, True)
        engine, seen = self.replay_engine()
        engine.model_info["resolved_tokenizer_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned model/tokenizer"):
            replay_collection(raw, self.root / "wrong-tokenizer", engine)
        path = episode / "agent_traces/turn_00005/manifest.json"
        trace = json.loads(path.read_text())
        trace["prompt_token_ids"][0] = 99
        atomic_json(path, trace)
        engine, seen = self.replay_engine()
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            replay_collection(raw, self.root / "corrupt", engine)
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
