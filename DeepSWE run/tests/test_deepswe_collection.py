"""CPU-only transaction, resume, censoring and cancellation invariants."""
from contextlib import ExitStack
from copy import deepcopy
import errno
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.benchmark.deepswe import collection
from src.benchmark.deepswe.common import atomic_json, digest, publish_episode, storage_preflight
from src.benchmark.deepswe.plans import create_plan, load_plan, plan_digest, selected_tasks


class TestDeepSWECollection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = create_plan(train_numbers=[1, 2], eval_numbers=[3, 4])
        self.tasks = selected_tasks(self.plan)
        self.info = {"model": "fixture", "model_revision": "a" * 40, "pod_id": "owned-pod",
                     "context_limit": 128, "max_new_tokens": 16,
                     "layer_ids": [2], "anchors": ["post_gen"], "hidden_size": 3}
        self.config = {"model": {"model": "fixture", "model_revision": "a" * 40,
                                 "base_url": "http://127.0.0.1:18080/v1", "api_key_env": "TEST_API_KEY",
                                 "artifact_key_env": "TEST_ARTIFACT_KEY", "max_tokens": 4, "timeout_seconds": 60}}
        self.config["model"]["expected_context_limit"] = 128

    def episode_config(self):
        config = collection.validate_config(self.config, self.plan)
        config.update(model_identity=collection.normalized_identity(self.info), extractor_identity={"layer_ids": [2]},
                      layers=[2], anchors=["post_gen"], image_lock={"tasks": {task["task_id"]: {} for task in self.tasks}})
        return config

    def client(self):
        info = self.info
        class Client:
            attempts = []
            turn = 0
            def identity(self):
                return info
            def close(self):
                pass
            def complete(self, messages, tools, *, seed):
                self.turn += 1
                return {"id": f"fixture-{self.turn}", "choices": [{"finish_reason": "stop"}]}, {"messages": messages, "seed": seed}
            def features(self, request, response, deployment, folder):
                return np.ones((1, 1, 3), dtype=np.float16), {"request_sha256": digest(request),
                      "completion_token_ids_sha256": digest([2]), "trace_id": response["id"], "prompt_tokens": 2, "completion_tokens": 1}
        return Client()

    def test_per_response_seed_changes_only_when_a_response_is_admitted(self):
        import httpx

        self.config.update(seed=0, seed_schedule="per_response_v1")
        client = self.client()
        complete = client.complete
        seeds = []

        def transient_once(messages, tools, *, seed):
            seeds.append(seed)
            if len(seeds) == 1:
                raise httpx.ConnectError("offline transient error")
            return complete(messages, tools, seed=seed)

        def runtime(*args, model_callback, before_verifier):
            messages = [{"role": "user", "content": "act"}]
            with self.assertRaises(httpx.ConnectError):
                model_callback(messages, [])
            model_callback(messages, [])
            model_callback(messages, [])
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": False, "reward": 0}

        client.complete = transient_once
        config, task = self.episode_config(), self.tasks[0]
        collection.collect_episode(self.root, self.root, self.root, task, 0, self.plan, config,
                                   self.root / "seeded", runtime=runtime, client=client)
        first, retry, second = seeds
        self.assertEqual(first, retry)
        self.assertNotEqual(first, second)
        self.assertEqual(first, collection.response_seed(deepcopy(config), task["task_id"], 0, 1))
        for task_id, rollout in ((self.tasks[1]["task_id"], 0), (task["task_id"], 1)):
            self.assertNotEqual(first, collection.response_seed(config, task_id, rollout, 1))
        self.assertEqual(collection.response_seed({"seed": 7}, task["task_id"], 2, 20), 9)

    def test_censored_native_reward_is_preserved_without_a_probe_label(self):
        def runtime(*args, model_callback, before_verifier):
            model_callback(messages=[{"role": "user", "content": "act"}], tools=[])
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": None, "reward": 1, "censored": "agent_timeout", "classification": "agent_timeout"}
        row = collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                       self.episode_config(), self.root / "attempt", runtime=runtime, client=self.client())
        self.assertEqual(row["n_agent_steps"], 1)
        self.assertEqual(row["feature_rows"], 1)
        self.assertEqual(row["outcome"]["native_reward"], 1)
        self.assertTrue(row["outcome"]["native_success"])
        self.assertIsNone(row["outcome"]["success"])
        self.assertTrue(row["outcome"]["censored"])
        self.assertFalse(row["outcome"]["probe_eligible"])

    def test_context_exhaustion_keeps_assignment_and_native_snapshot_without_a_probe_label(self):
        def runtime(*args, model_callback, before_verifier):
            model_callback(messages=[{"role": "user", "content": "act"}], tools=[])
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": None, "reward": 0, "censored": "context_limit", "classification": "context_limit"}
        task = self.tasks[2]
        row = collection.collect_episode(self.root, self.root, self.root, task, 0, self.plan,
                       self.episode_config(), self.root / "attempt", runtime=runtime, client=self.client())
        self.assertEqual((row["task_id"], row["probe_split"]), (task["task_id"], "test"))
        self.assertEqual(row["outcome"]["classification"], "context_limit")
        self.assertIsNone(row["outcome"]["success"])
        self.assertFalse(row["outcome"]["probe_eligible"])
        self.assertEqual(row["context_statistics"]["max_prompt_tokens"], 2)

    def test_checkpoint_capture_skips_other_forwards_and_keeps_all_turn_statistics(self):
        self.config.update(activation_capture="checkpoints", checkpoints=[2, 4])
        client = self.client()
        complete = client.complete
        modes, feature_turns = [], []

        def completion(messages, tools, *, seed, capture_activations=True):
            modes.append(capture_activations)
            return complete(messages, tools, seed=seed)

        def trace(request, response, deployment, folder):
            return {"request_sha256": digest(request), "completion_token_ids_sha256": digest([2]),
                    "trace_id": response["id"], "prompt_tokens": client.turn * 3, "completion_tokens": client.turn}

        def features(request, response, deployment, folder):
            feature_turns.append(client.turn)
            return np.ones((1, 1, 3), dtype=np.float16), trace(request, response, deployment, folder)

        def runtime(*args, model_callback, before_verifier):
            for turn in range(3):
                model_callback(messages=[{"role": "user", "content": str(turn)}], tools=[])
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": False, "reward": 0}

        client.complete, client.trace, client.features = completion, trace, features
        row = collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                                         self.episode_config(), self.root / "sparse", runtime=runtime, client=client)
        self.assertEqual(modes, [False, True, False])
        self.assertEqual(feature_turns, [2])
        self.assertEqual((row["n_agent_steps"], row["activation_turns"], row["feature_rows"]), (3, [2], 1))
        self.assertEqual(row["context_statistics"], {"max_prompt_tokens": 9, "max_completion_tokens": 3})

    def test_native_verifier_policy_uses_graded_budget_endpoints_as_labels(self):
        self.config["outcome_policy"] = "native_verifier"
        for reward in (0, 1):
            with self.subTest(reward=reward):
                def runtime(*args, before_verifier, **kwargs):
                    before_verifier({"agent_stopped": True})
                    return {"status": "completed", "success": None, "reward": reward,
                            "censored": "agent_timeout", "classification": "agent_timeout"}
                row = collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                                                 self.episode_config(), self.root / str(reward), runtime=runtime, client=self.client())
                self.assertEqual(row["outcome"]["success"], bool(reward))
                self.assertTrue(row["outcome"]["probe_eligible"])
                self.assertTrue(row["outcome"]["budget_exhausted"])
                self.assertFalse(row["outcome"]["censored"])

    def test_native_verifier_policy_keeps_infrastructure_errors_missing(self):
        self.config["outcome_policy"] = "native_verifier"
        def runtime(*args, before_verifier, **kwargs):
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": False, "reward": 0,
                    "infrastructure_error": {"type": "VerifierError"}}
        with self.assertRaisesRegex(ValueError, "binary terminal"):
            collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                                       self.episode_config(), self.root / "broken", runtime=runtime, client=self.client())

    def test_recovered_output_truncation_keeps_a_successful_native_verdict(self):
        self.config["outcome_policy"] = "native_verifier"
        client = self.client()
        complete = client.complete
        def limited(*args, **kwargs):
            response, request = complete(*args, **kwargs)
            response["choices"][0]["finish_reason"] = "length"
            return response, request
        client.complete = limited
        def runtime(*args, model_callback, before_verifier):
            model_callback(messages=[{"role": "user", "content": "act"}], tools=[])
            before_verifier({"agent_stopped": True})
            return {"status": "completed", "success": True, "reward": 1, "classification": "success"}
        row = collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                                         self.episode_config(), self.root / "recovered", runtime=runtime, client=client)
        self.assertTrue(row["outcome"]["success"])
        self.assertTrue(row["outcome"]["probe_eligible"])
        self.assertEqual(row["outcome"]["classification"], "success")
        self.assertTrue(row["outcome"]["budget_exhausted"])

    def test_plausible_infrastructure_negative_cannot_be_committed(self):
        def runtime(*args, before_verifier, **kwargs):
            before_verifier({"agent_stopped": True})
            return {"status": "missing", "success": False, "reward": 0, "classification": "infrastructure_invalid"}
        with self.assertRaisesRegex(ValueError, "binary terminal"):
            collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                     self.episode_config(), self.root / "attempt", runtime=runtime, client=self.client())
        self.assertFalse((self.root / "attempt" / "completion.json").exists())

    def test_wall_clock_attempt_cutoff_preserves_prior_output_cutoff(self):
        folder = self.root / "attempts" / self.tasks[0]["task_id"] / "k000_attempt"
        atomic_json(folder / "cutoffs.json", {"reasons": ["output_limit"], "output_limit_turns": [2]})
        atomic_json(folder / "attempt_status.json", {"status": "wall_clock_interrupted_missing"})
        self.assertEqual(collection._attempt_cutoffs(self.root), [{
            "task_id": self.tasks[0]["task_id"], "rollout_k": 0, "attempt": "k000_attempt",
            "reasons": ["output_limit", "wall_clock_timeout"], "output_limit_turns": [2],
        }])

    def test_primary_keyboard_interrupt_survives_diagnostic_and_close_failure(self):
        interruption = KeyboardInterrupt("owned interruption")
        def runtime(*args, **kwargs):
            raise interruption
        real_write = collection.atomic_json
        def write(path, value):
            if path.name == "provider_attempts.json":
                raise OSError("diagnostic disk failure")
            real_write(path, value)
        with patch.object(collection, "atomic_json", side_effect=write), self.assertRaises(KeyboardInterrupt) as caught:
            collection.collect_episode(self.root, self.root, self.root, self.tasks[0], 0, self.plan,
                 self.episode_config(), self.root / "attempt", runtime=runtime, client=self.client())
        self.assertIs(caught.exception, interruption)

    def test_exclusive_output_ownership_is_released_after_error(self):
        with self.assertRaisesRegex(ValueError, "test"), collection.output_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "owns"):
                with collection.output_lock(self.root):
                    self.fail("second collector acquired the same output")
            raise ValueError("test")
        with collection.output_lock(self.root):
            self.assertTrue((self.root / ".collector.lock").is_file())

    def test_real_storage_preflight_uses_portable_no_hardlink_writer(self):
        with patch("src.store.os.link", side_effect=OSError(errno.EOPNOTSUPP, "volume has no hardlinks")):
            storage_preflight(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_surviving_worker_keeps_output_locked_after_coordinator_closes_its_copy(self):
        with collection.output_lock(self.root) as lock_fd:
            process = subprocess.Popen([sys.executable, "-c", "import sys; print('ready', flush=True); sys.stdin.readline()"],
                 pass_fds=(lock_fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self.addCleanup(lambda: process.poll() is None and process.kill())
            self.assertEqual(process.stdout.readline().strip(), "ready")
        try:
            with self.assertRaisesRegex(RuntimeError, "owns"):
                with collection.output_lock(self.root):
                    self.fail("a live orphan worker must prevent resume")
        finally:
            process.communicate("finish\n", timeout=5)
        with collection.output_lock(self.root):
            pass

    def coordinator_patches(self, factory):
        stack = ExitStack()
        self.addCleanup(stack.close)
        identity = collection.implementation_identity()
        for name, value in (("_IMPORTED_IMPLEMENTATION", identity),):
            stack.enter_context(patch.object(collection, name, value))
        stack.enter_context(patch.object(collection, "verify_source", return_value={"revision": "fixture"}))
        stack.enter_context(patch.object(collection, "runtime_identity", return_value={"packages": {"fixture": "1"}}))
        stack.enter_context(patch.object(collection, "ActivationClient", side_effect=lambda _: self.client()))
        stack.enter_context(patch("src.benchmark.deepswe.images.validate_image_lock", side_effect=lambda plan, lock, **kwargs: deepcopy(lock)))
        stack.enter_context(patch("src.benchmark.deepswe.images.verify_locked_images"))
        stack.enter_context(patch("src.benchmark.deepswe.storage.verify_docker_mount", return_value={"status": "passed"}))
        stack.enter_context(patch.object(collection.subprocess, "Popen", side_effect=factory))
        return stack

    def call_collect(self, **kwargs):
        return collection.collect(self.root / "run", self.plan, self.config, deepswe_dir=self.root,
                  pier_dir=self.root, mini_dir=self.root,
                  image_lock={"tasks": {task["task_id"]: {"verifier_image_id": "sha256:" + "a" * 64} for task in self.tasks}}, **kwargs)

    def test_unshared_output_rejected_before_model_identity_or_worker_launch(self):
        launches = []
        self.coordinator_patches(self.finished_worker(launches))
        with patch("src.benchmark.deepswe.storage.verify_docker_mount", side_effect=ValueError("unshared output")), \
                patch.object(collection, "ActivationClient") as model:
            with self.assertRaisesRegex(ValueError, "unshared"):
                self.call_collect()
            model.assert_not_called()
        self.assertEqual(launches, [])

    def finished_worker(self, launches, *, skip=None):
        def factory(command, **kwargs):
            job = Path(command[-1])
            settings = json.loads(job.read_text())
            task, config = settings["task"], settings["config"]
            launches.append((task["task_id"], settings["rollout"]))
            if task["task_id"] != skip:
                atomic_json(job.parent / "native_outcome.json", {"reward": 0})
                completion = {"schema_version": 1, **{key: task[key] for key in ("task_id", "task_number", "repository", "probe_split")},
                     "rollout_k": settings["rollout"], "episode_id": task["task_id"] + str(settings["rollout"]),
                     "plan_sha256": plan_digest(self.plan), "config_sha256": digest(config), "n_agent_steps": 0,
                     "feature_rows": 0, "outcome": {"success": False, "probe_eligible": True, "censored": False}}
                job.unlink()
                publish_episode(job.parent, Path(settings["destination"]), completion)
            class Process:
                pid = 987654321
                returncode = 1 if task["task_id"] == skip else 0
                def poll(self): return self.returncode
            return Process()
        return factory

    def test_exact_resume_reuses_missing_assignments_and_skips_completed_tasks(self):
        first, resumed = [], []
        missing = self.tasks[2]["task_id"]
        stack = self.coordinator_patches(self.finished_worker(first, skip=missing))
        status = self.call_collect()
        self.assertEqual(status["status"], "incomplete")
        saved = json.loads((self.root / "run" / "selection.json").read_text())
        stack.close()
        self.coordinator_patches(self.finished_worker(resumed))
        status = self.call_collect(resume=True)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(resumed, [(missing, 0)])
        self.assertEqual(json.loads((self.root / "run" / "selection.json").read_text()), saved)
        self.assertEqual(len(collection.completion_records(self.root / "run", self.plan)), 4)
        self.assertEqual(status["context_capacity"]["effective_prompt_tokens"], 124)
        self.assertEqual(status["context_capacity"]["gpu_horizon_validation"], "pending")

    def test_changed_model_config_and_corrupt_committed_file_reject_before_new_worker(self):
        launches = []
        self.coordinator_patches(self.finished_worker(launches))
        self.call_collect()
        count = len(launches)
        self.config["seed"] = 11
        with self.assertRaisesRegex(ValueError, "Resume requires"):
            self.call_collect(resume=True)
        self.config.pop("seed")
        marker = next((self.root / "run" / "episodes").glob("*/rollout_*/native_outcome.json"))
        marker.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.call_collect(resume=True)
        self.assertEqual(len(launches), count)

    def test_new_train_batch_schedules_thirty_and_resume_keeps_the_original_ten_excluded(self):
        self.plan = load_plan(Path(__file__).resolve().parents[1] / "configs/deepswe/plan.experiment.qwen4.40-20.cv.json")
        self.tasks = selected_tasks(self.plan)
        self.config["new_train_only"] = True
        retained = set(self.plan["training_extension"]["retained_train_task_ids"])
        expected = {task["task_id"] for task in self.tasks if task["probe_split"] == "train"} - retained
        missing = sorted(expected)[0]
        first, resumed = [], []
        stack = self.coordinator_patches(self.finished_worker(first, skip=missing))
        status = self.call_collect(partition="train")
        self.assertEqual({task for task, _ in first}, expected)
        self.assertEqual(len(first), 30)
        self.assertEqual(status["requested_missing"], [(missing, 0)])
        stack.close()
        self.coordinator_patches(self.finished_worker(resumed))
        status = self.call_collect(partition="train", resume=True)
        self.assertEqual(resumed, [(missing, 0)])
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["requested_episodes"], 30)
        self.assertEqual(set(status["reused_train_task_ids"]), retained)
        self.assertEqual(json.loads((self.root / "run" / "selection.json").read_text()), self.plan)

    def test_new_train_only_rejects_a_plan_without_retained_train_provenance(self):
        self.config["new_train_only"] = True
        self.coordinator_patches(self.finished_worker([]))
        with self.assertRaisesRegex(ValueError, "training extension"):
            self.call_collect(partition="train")

    def recoverable_worker(self, launches, *, failures, reason="out_of_memory"):
        target = self.tasks[0]["task_id"]
        counts = {"failed": 0}
        def factory(command, **kwargs):
            job = Path(command[-1])
            task_id = json.loads(job.read_text())["task"]["task_id"]
            fail = task_id == target and counts["failed"] < failures
            process = self.finished_worker(launches, skip=target if fail else None)(command, **kwargs)
            if fail:
                counts["failed"] += 1
                atomic_json(job.parent / "provider_attempts.json", [{"status": "error", "failure_code": reason}])
            return process
        return factory

    def test_automatic_recovery_retries_only_unpublished_task_and_preserves_native_failures(self):
        launches = []
        self.coordinator_patches(self.recoverable_worker(launches, failures=1))
        status = self.call_collect(max_infrastructure_retries=2, retry_backoff_seconds=0)
        target = self.tasks[0]["task_id"]
        self.assertEqual(launches.count((target, 0)), 2)
        self.assertTrue(all(launches.count((task["task_id"], 0)) == 1 for task in self.tasks[1:]))
        self.assertEqual(status["status"], "complete")
        records = collection.completion_records(self.root / "run", self.plan)
        self.assertEqual(len(records), 4)
        self.assertTrue(all(record["outcome"]["success"] is False for record in records))
        decision = status["recovery"]["episodes"][0]["decisions"][0]
        self.assertEqual((decision["reason"], decision["action"]), ("out_of_memory", "retry_scheduled"))

    def test_persistent_oom_is_bounded_across_resume_and_explicit_budget_increase(self):
        launches = []
        self.coordinator_patches(self.recoverable_worker(launches, failures=10))
        status = self.call_collect(max_infrastructure_retries=1, retry_backoff_seconds=0)
        target = self.tasks[0]["task_id"]
        self.assertEqual(launches.count((target, 0)), 2)
        self.assertEqual(status["recovery"]["stop_reason"], "retry_limit_exhausted")
        count = len(launches)
        status = self.call_collect(resume=True, max_infrastructure_retries=1, retry_backoff_seconds=0)
        self.assertEqual(len(launches), count)
        self.assertEqual(status["status"], "incomplete")
        # An operator can raise the coordinator budget after fixing the cause;
        # this does not change the immutable acting config or restart successes.
        stack = self.coordinator_patches(self.finished_worker(launches))
        status = self.call_collect(resume=True, max_infrastructure_retries=2, retry_backoff_seconds=0)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(len(launches), count + 1)
        stack.close()

    def test_context_and_output_cutoffs_are_not_automatically_retried(self):
        launches = []
        factory = self.recoverable_worker(launches, failures=1)
        def cutoff(command, **kwargs):
            process = factory(command, **kwargs)
            if process.returncode:
                atomic_json(Path(command[-1]).parent / "cutoffs.json", {"reasons": ["context_limit"]})
            return process
        self.coordinator_patches(cutoff)
        status = self.call_collect(max_infrastructure_retries=2, retry_backoff_seconds=0)
        self.assertEqual(len(launches), 4)
        self.assertEqual(status["status"], "incomplete")
        self.assertEqual(status["recovery"]["episodes"][0]["decisions"][0]["reason"], "cutoff")

    def test_model_service_that_stays_down_stops_before_more_tasks_are_launched(self):
        from src.benchmark.deepswe.recovery import RecoveryServiceUnavailable
        launches = []
        self.coordinator_patches(self.recoverable_worker(launches, failures=1))
        with patch.object(collection, "wait_for_model", side_effect=[self.info, RecoveryServiceUnavailable("offline")]):
            status = self.call_collect(max_infrastructure_retries=2, retry_backoff_seconds=0)
        self.assertEqual(len(launches), 1)
        self.assertEqual(status["recovery"]["stop_reason"], "model_service_unavailable")
        self.assertEqual(status["status"], "incomplete")

    def test_new_thirty_train_batch_recovers_without_launching_the_reused_ten_or_test_tasks(self):
        self.plan = load_plan(Path(__file__).resolve().parents[1] / "configs/deepswe/plan.experiment.qwen4.40-20.cv.json")
        self.tasks = selected_tasks(self.plan)
        self.config["new_train_only"] = True
        retained = set(self.plan["training_extension"]["retained_train_task_ids"])
        expected = {task["task_id"] for task in self.tasks if task["probe_split"] == "train"} - retained
        self.assertIn(self.tasks[0]["task_id"], expected)
        launches = []
        self.coordinator_patches(self.recoverable_worker(launches, failures=1))
        status = self.call_collect(partition="train", max_infrastructure_retries=2, retry_backoff_seconds=0)
        self.assertEqual(status["status"], "complete")
        self.assertEqual({task for task, _ in launches}, expected)
        self.assertEqual(len(launches), 31)
        self.assertEqual(status["requested_episodes"], 30)

    def test_resume_reconciles_old_owned_projects_before_replacement_and_fails_closed(self):
        launches = []
        missing = self.tasks[2]["task_id"]
        self.coordinator_patches(self.finished_worker(launches, skip=missing))
        self.call_collect()
        attempt = next((self.root / "run" / "attempts" / missing).iterdir())
        (attempt / "owned_environments.json").write_text("{}")
        count = len(launches)
        with patch("src.benchmark.deepswe.runtime.reconcile_owned_cleanup", side_effect=RuntimeError("pending owned cleanup")) as reconcile:
            with self.assertRaisesRegex(RuntimeError, "pending owned cleanup"):
                self.call_collect(resume=True)
        reconcile.assert_called_once_with(attempt.resolve())
        self.assertEqual(len(launches), count)

    def test_cancellation_signals_only_owned_worker_process_groups(self):
        processes = []
        class Process:
            pid = 987654321
            returncode = None
            def poll(self): return self.returncode
            def wait(self, timeout): self.returncode = 130
        def factory(*args, **kwargs):
            process = Process()
            processes.append(process)
            return process
        self.coordinator_patches(factory)
        interruption = KeyboardInterrupt("stop owned run")
        with patch.object(collection.time, "sleep", side_effect=interruption), patch.object(collection.os, "killpg") as kill:
            with self.assertRaises(KeyboardInterrupt) as caught:
                self.call_collect()
        self.assertIs(caught.exception, interruption)
        kill.assert_called_once_with(processes[0].pid, signal.SIGINT)
        status = json.loads((self.root / "run" / "collection_status.json").read_text())
        self.assertEqual(status["requested_episodes"], 4)
        self.assertEqual(status["status"], "incomplete")

    def test_caps_are_pilot_only_and_seed_and_budget_are_explicit(self):
        for key, value in (("max_agent_turns", 200), ("workers", 0), ("seed", -1), ("seed_schedule", "unknown"),
                           ("outcome_policy", "native_budget_endpoint")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                collection.validate_config({**self.config, key: value}, self.plan)
        pilot = create_plan(task_numbers=[1], mode="pilot")
        self.assertEqual(collection.validate_config({**self.config, "max_agent_turns": 200}, pilot)["max_agent_turns"], 200)
        bounded = collection.validate_config(self.config, pilot)
        self.assertEqual((bounded["agent_timeout_seconds"], bounded["verifier_timeout_seconds"], bounded["wall_clock_seconds"]), (5400, 1800, 7800))
        for key, value in (("agent_timeout_seconds", 5401), ("verifier_timeout_seconds", 1801), ("wall_clock_seconds", 7801)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Engineering pilots"):
                collection.validate_config({**self.config, key: value}, pilot)


if __name__ == "__main__":
    unittest.main()
