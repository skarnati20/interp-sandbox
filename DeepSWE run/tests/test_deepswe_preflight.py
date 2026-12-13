"""Native Oracle/Nop preflight with CPU mount simulation, never real Docker."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.benchmark.deepswe import preflight, runtime
from src.benchmark.deepswe.common import digest
from tests.test_deepswe_runtime import FixtureEnvironment
from tests import test_deepswe_runtime as native_tests
from tests.test_deepswe_storage import MountDocker


class ReferenceFixtureEnvironment(FixtureEnvironment):
    async def upload_dir(self, source_dir, target_dir):
        await super().upload_dir(source_dir, target_dir)
        if str(target_dir) == "/solution":
            # Only the injected macOS test environment translates the native
            # Linux mount paths. The pinned host solve.sh stays byte-identical.
            script = self.mapped("/solution/solve.sh")
            script.write_text(script.read_text().replace("cd /app", "cd " + str(self.mapped("/app")))
                              .replace("/solution/", str(self.mapped("/solution")) + "/"))


class FakeDockerInfo:
    def __init__(self):
        self.calls = []
        self.memory = 16 * 1024 ** 3

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        if command[1:] == ["context", "show"]:
            output = "fixture-context\n"
        elif command[1:3] == ["context", "inspect"]:
            output = json.dumps([{"Name": "fixture-context", "Endpoints": {"docker": {"Host": "unix:///fixture-only.sock"}}}])
        elif command[1:3] == ["info", "--format"]:
            output = json.dumps({"ID": "fixture-daemon", "Name": "cpu-fixture", "ServerVersion": "fixture", "OSType": "linux",
                                 "Architecture": "aarch64", "NCPU": 4, "MemTotal": self.memory})
        elif command[1] in ("run", "rm"):
            return MountDocker()(command, **kwargs)
        else:
            raise AssertionError("Unexpected Docker execution: " + str(command))
        return subprocess.CompletedProcess(command, 0, output, "")


class TestDeepSWEPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native_tests.TestDeepSWENativeRuntime.setUpClass()

    def setUp(self):
        self.fixture = native_tests.TestDeepSWENativeRuntime("test_native_commit_patch_is_graded_in_pristine_separate_environment")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.output = self.root / "reference-preflight"
        self.task = {"task_id": "fixture-task", "task_number": 1, "probe_split": None}
        self.plan = {"mode": "calibration", "tasks": [self.task]}
        self.lock = {"tasks": {"fixture-task": deepcopy(self.fixture.config["image_lock_entry"])}}
        self.lock["tasks"]["fixture-task"]["verifier_image_id"] = "sha256:" + "3" * 64
        solution = self.fixture.task / "solution"
        solution.mkdir()
        official = self.fixture.benchmark / "tasks/cattrs-partial-structuring-recovery/solution/solve.sh"
        (solution / "solve.sh").write_bytes(official.read_bytes())
        (self.fixture.seed / "calc.py").write_text("def increment(): return 2\ndef original(): return 3\n")
        (solution / "solution.patch").write_text(self.fixture.git("diff", "--", "calc.py"))
        self.fixture.git("checkout", "--", "calc.py")
        self.original_script = (solution / "solve.sh").read_bytes()
        self.docker = FakeDockerInfo()
        self.addCleanup(patch.stopall)
        patch.object(preflight, "selected_tasks", side_effect=lambda plan: plan["tasks"]).start()
        patch.object(preflight, "plan_digest", side_effect=digest).start()
        patch.object(preflight, "validate_image_lock", return_value=self.lock).start()
        patch.object(preflight, "verify_locked_images", return_value={
            "agent": {"Id": "sha256:" + "2" * 64, "Os": "linux", "Architecture": "amd64"},
            "verifier": {"Id": "sha256:" + "3" * 64, "Os": "linux", "Architecture": "amd64"}}).start()

    def run_preflight(self, **kwargs):
        return preflight.run_preflight(self.fixture.benchmark, self.fixture.pier, self.fixture.mini,
                                       self.plan, self.lock, self.output, environment_factory=ReferenceFixtureEnvironment,
                                       docker_runner=self.docker, **kwargs)

    def test_actual_native_oracle_and_nop_commit_patch_then_grade_pristine_copies(self):
        report = self.run_preflight(task_numbers=[1])
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["ready"])
        self.assertFalse(report["real_docker_verified"])
        self.assertEqual(report["validation_backend"], "injected_environment")
        self.assertFalse(report["model_endpoint_used"])
        self.assertEqual([row["observed_reward"] for row in report["cases"]], [1, 0])
        self.assertGreater(report["cases"][0]["model_patch_bytes"], 0)
        self.assertEqual(report["cases"][1]["model_patch_bytes"], 0)
        for row in report["cases"]:
            self.assertEqual(row["cleanup"]["status"], "clean")
            native = self.output / row["folder"] / row["native_folder"]
            self.assertTrue((native / "verifier/reward.json").is_file())
            self.assertTrue((native / "verifier/ctrf.json").is_file())
            result = json.loads((self.output / row["folder"] / "native_outcome.json").read_text())
            self.assertEqual(result["agent_calls"], [])
            self.assertEqual(result["actual_agent_turns"], 0)
            self.assertFalse(result["probe_eligible"])
        actors = [env for env in FixtureEnvironment.instances if not env.verifier]
        self.assertEqual(len(actors), 2)
        self.assertTrue((actors[0].root / "solution/solution.patch").exists())
        self.assertFalse((actors[1].root / "solution").exists())
        self.assertTrue(all(not (env.root / "tests").exists() for env in actors))
        self.assertEqual((self.fixture.task / "solution/solve.sh").read_bytes(), self.original_script)
        self.assertEqual(report["docker"]["daemon"]["Architecture"], "aarch64")
        self.assertEqual(report["image_inspections"]["fixture-task"]["agent"]["Architecture"], "amd64")

    def test_wrong_reference_cannot_claim_pass_even_when_empty_baseline_fails(self):
        patch_path = self.fixture.task / "solution/solution.patch"
        patch_path.write_text(patch_path.read_text().replace("return 2", "return 9"))
        report = self.run_preflight()
        self.assertEqual(report["status"], "failed")
        self.assertEqual([row["observed_reward"] for row in report["cases"]], [0, 0])
        self.assertEqual([row["status"] for row in report["cases"]], ["failed", "passed"])
        self.assertFalse(report["ready"])
        self.assertTrue((self.output / "preflight.json").is_file())

    def test_underprovisioned_daemon_fails_before_creating_any_environment(self):
        self.docker.memory = 7 * 1024 ** 3
        report = self.run_preflight()
        self.assertEqual(report["status"], "underprovisioned")
        self.assertEqual(report["cases"], [])
        self.assertEqual(FixtureEnvironment.instances, [])
        self.assertEqual(report["capacity"]["required_memory_bytes"], 8192 * 1024 ** 2)
        self.assertEqual(report["capacity"]["actual_memory_bytes"], 7 * 1024 ** 3)
        self.assertFalse(report["ready"])
        self.assertFalse(report["capacity"]["sufficient"])

    def test_experiment_or_nonfixed_task_selection_rejected_before_docker(self):
        for changes in ({"mode": "experiment"}, {"tasks": [{**self.task, "task_number": 4}]}):
            with self.subTest(changes=changes):
                original = deepcopy(self.plan)
                self.plan.update(changes)
                with self.assertRaisesRegex(ValueError, "fixed tasks"):
                    self.run_preflight()
                self.plan = original
        with self.assertRaisesRegex(ValueError, "subset"):
            self.run_preflight(task_numbers=[2])
        self.assertEqual(self.docker.calls, [])

    def test_repeated_runs_need_fresh_output_and_get_distinct_owned_project_ids(self):
        first = self.run_preflight()
        with self.assertRaises(FileExistsError):
            self.run_preflight()
        self.output = self.root / "second-reference-preflight"
        second = self.run_preflight()
        self.assertEqual((first["status"], second["status"]), ("passed", "passed"))
        first_projects = {env.session_id for env in FixtureEnvironment.instances[:4]}
        second_projects = {env.session_id for env in FixtureEnvironment.instances[4:]}
        self.assertFalse(first_projects & second_projects)


class TestDeepSWECancelTransportHook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native_tests.TestDeepSWENativeRuntime.setUpClass()

    def test_acting_timeout_cancels_inflight_callback_before_waiting_and_never_retries_closed_transport(self):
        import httpx

        fixture = native_tests.TestDeepSWENativeRuntime("test_native_commit_patch_is_graded_in_pristine_separate_environment")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.config["agent_timeout_seconds"] = 1
        release = threading.Event()
        attempts, cancellations = [], []
        def callback(**request):
            attempts.append(request)
            if not release.wait(10):
                raise AssertionError("Native timeout failed to call callback.cancel")
            raise httpx.ReadError("SSE transport closed by cancellation")
        def cancel():
            cancellations.append(True)
            release.set()
        callback.cancel = cancel
        fixture.callback = callback
        started = time.monotonic()
        result = fixture.run_native()
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual((len(attempts), len(cancellations)), (1, 1))
        self.assertEqual(result["classification"], "agent_timeout")
        self.assertIsNone(result["success"])
        self.assertTrue(result["runtime"]["callback_cancelled"])
        self.assertIn("CancelledError", result["agent_calls"][0]["error"])


if __name__ == "__main__":
    unittest.main()
