"""Pinned native Pier/mini loop and pristine grader, without Docker or APIs."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from src.benchmark.deepswe import runtime


class FixtureEnvironment:
    """Explicit CPU test double; real native Trial/agent/grader remain intact."""
    seed: Path
    instances: list

    def __init__(self, **kwargs):
        from pier.environments.capabilities import EnvironmentCapabilities
        from pier.models.trial.paths import EnvironmentPaths

        self.__dict__.update(kwargs)
        self.verifier = Path(self.environment_dir).name == "tests"
        self.role = "verifier" if self.verifier else "agent"
        self.root = self.trial_paths.trial_dir / "sandboxes" / self.role
        self.root.mkdir(parents=True)
        self.env_paths = EnvironmentPaths()
        self.capabilities = EnvironmentCapabilities(mounted=True, disable_internet=True)
        self.task_os = self.task_env_config.os
        self.started = self.stopped = False
        self.commands = []
        self.__class__.instances.append(self)

    def mapped(self, value):
        value = str(value)
        mappings = {"/logs/agent": self.trial_paths.agent_dir, "/logs/verifier": self.trial_paths.verifier_dir,
                    "/logs/artifacts": self.root / "artifacts" if self.verifier else self.trial_paths.artifacts_dir,
                    "/tests": self.root / "tests", "/solution": self.root / "solution", "/app": self.root / "app"}
        for original, target in mappings.items():
            value = value.replace(original, str(target))
        return Path(value)

    async def start(self, force_build=False):
        shutil.copytree(self.seed, self.root / "app")
        # macOS has no GNU timeout. This explicit fake-environment shim enforces
        # its one used interface against the real child process group.
        (self.root / "bin").mkdir()
        timeout = self.root / "bin/timeout"
        timeout.write_text("#!" + sys.executable + '''
import os, signal, subprocess, sys
process = subprocess.Popen(sys.argv[4:], start_new_session=True)
try:
 sys.exit(process.wait(timeout=float(sys.argv[3])))
except subprocess.TimeoutExpired:
 os.killpg(process.pid, signal.SIGKILL)
 process.wait()
 sys.exit(137)
''')
        timeout.chmod(0o755)
        if self.verifier:
            shutil.copytree(self.environment_dir, self.root / "tests")
        self.mapped("/logs/artifacts").mkdir(parents=True, exist_ok=True)
        self.started = True

    async def stop(self, delete=False):
        self.stopped = True

    async def run_healthcheck(self):
        return None

    async def prepare_logs_for_host(self):
        return None

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        from pier.environments.base import ExecResult

        self.commands.append(command)
        command = str(self.mapped(command))
        environment = {**os.environ, **(env or {}), "PATH": str(self.root / "bin") + os.pathsep + str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                       "APP_DIR": str(self.root / "app"), "TESTS_DIR": str(self.root / "tests"),
                       "VERIFIER_DIR": str(self.trial_paths.verifier_dir), "ARTIFACTS_DIR": str(self.mapped("/logs/artifacts"))}
        process = await asyncio.create_subprocess_exec("bash", "-c", command, cwd=self.mapped(cwd or "/app"), env=environment,
                                                       stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_sec or 30)
        except BaseException:
            process.kill()
            await process.wait()
            raise
        return ExecResult(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)

    async def empty_dirs(self, paths, chmod=False):
        for path in paths:
            target = self.mapped(path)
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)

    async def is_dir(self, path, **kwargs):
        return self.mapped(path).is_dir()

    async def is_file(self, path, **kwargs):
        return self.mapped(path).is_file()

    async def download_file(self, source_path, target_path):
        source, target = self.mapped(source_path), Path(target_path)
        if source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    async def upload_file(self, source_path, target_path):
        target = self.mapped(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)

    async def download_dir(self, source_dir, target_dir):
        source, target = self.mapped(source_dir), Path(target_dir)
        if source.resolve() != target.resolve():
            shutil.copytree(source, target, dirs_exist_ok=True)

    async def upload_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, self.mapped(target_dir), dirs_exist_ok=True)


class TestDeepSWENativeRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pier = Path(os.environ.get("DEEPSWE_PIER_DIR", "/private/tmp/datacurve-pier"))
        cls.mini = Path(os.environ.get("DEEPSWE_MINI_DIR", "/private/tmp/deepswe-mini-swe-agent"))
        cls.benchmark = Path(os.environ.get("DEEPSWE_SOURCE_DIR", "/private/tmp/datacurve-deep-swe"))
        if not all(path.is_dir() for path in (cls.pier, cls.mini, cls.benchmark)) or any(importlib.util.find_spec(name) is None for name in ("pier", "minisweagent", "litellm")):
            raise unittest.SkipTest("Install the pinned isolated DeepSWE CPU runtime")
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
        os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", "/private/tmp/deepswe-test-config")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.seed = self.root / "seed"
        self.seed.mkdir()
        (self.seed / "calc.py").write_text("def increment(): return 1\ndef original(): return 3\n")
        self.git("init", "-q")
        self.git("config", "user.name", "Offline Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("add", "calc.py")
        self.git("commit", "-qm", "pristine fixture")
        self.base = self.git("rev-parse", "HEAD").strip()
        self.task = self.root / "tasks" / "fixture-task"
        (self.task / "environment").mkdir(parents=True)
        tests = self.task / "tests"
        tests.mkdir()
        (self.task / "instruction.md").write_text("Make increment return 2, preserve original, and commit your changes before submitting.\n")
        (self.task / "task.toml").write_text(f'''schema_version = "1.3"
artifacts = ["/logs/artifacts/model.patch"]
[task]
name = "datacurve/fixture-task"
[metadata]
base_commit_hash = "{self.base}"
[agent]
network_mode = "no-network"
timeout_sec = 30
[environment]
docker_image = "fixture:declared"
cpus = 2
memory_mb = 8192
[verifier]
network_mode = "no-network"
environment_mode = "separate"
timeout_sec = 30
[verifier.environment]
cpus = 2
memory_mb = 8192
[[verifier.collect]]
command = "cd /app && mkdir -p /logs/artifacts && git diff --binary {self.base} HEAD > /logs/artifacts/model.patch"
timeout_sec = 30
''')
        grader = self.benchmark / "tasks/cattrs-partial-structuring-recovery/tests/grader.py"
        shutil.copy2(grader, tests / "grader.py")
        hidden = ("import unittest\nfrom calc import increment, original\nclass HiddenTest(unittest.TestCase):\n"
                  " def test_increment(self): self.assertEqual(increment(), 2)\n"
                  " def test_original(self): self.assertEqual(original(), 3)\n")
        (self.seed / "hidden_test.py").write_text(hidden)
        self.git("add", "-N", "hidden_test.py")
        (tests / "test.patch").write_text(self.git("diff", "--", "hidden_test.py"))
        self.git("reset", "-q")
        (self.seed / "hidden_test.py").unlink()
        (tests / "config.json").write_text(json.dumps({"base_commit": self.base,
            "f2p_node_ids": ["hidden_test.HiddenTest.test_increment"], "p2p_node_ids": ["hidden_test.HiddenTest.test_original"],
            "grade": {"format": "junit", "tool_label": "offline-native-fixture", "reports": [str(self.root / "episode" / "native" / "unused.xml")]}}))
        # Generate reports from real unittest assertions, then use the exact
        # pinned prepare/grade implementation and F2P/P2P whitelists.
        (tests / "test.sh").write_text('''#!/bin/bash
set -eu
python3 "$TESTS_DIR/grader.py" prepare
[ ! -e "$VERIFIER_DIR/reward.json" ] || exit 0
python3 - <<'PY'
import json, os, unittest, xml.etree.ElementTree as E
from pathlib import Path
import hidden_test
suite = unittest.defaultTestLoader.loadTestsFromModule(hidden_test)
result = unittest.TextTestRunner(verbosity=2).run(suite)
root = E.Element("testsuite")
failed = {test.id(): text for test, text in result.failures + result.errors}
for name in ("test_increment", "test_original"):
 node = E.SubElement(root, "testcase", classname="hidden_test.HiddenTest", name=name)
 if "hidden_test.HiddenTest." + name in failed: E.SubElement(node, "failure").text = failed["hidden_test.HiddenTest." + name]
report = Path(os.environ["VERIFIER_DIR"]) / "fixture.xml"
E.ElementTree(root).write(report)
config = json.loads((Path(os.environ["TESTS_DIR"]) / "config.json").read_text())
config["grade"]["reports"] = [str(report)]
(Path(os.environ["TESTS_DIR"]) / "config.json").write_text(json.dumps(config))
PY
python3 "$TESTS_DIR/grader.py" grade
''')
        self.folder = self.root / "episode"
        self.config = {"model": "openai/offline-fixture", "model_kwargs": {"max_tokens": 32, "temperature": 0, "seed": 7},
                       "image_lock_entry": {"agent_image": "fixture@sha256:" + "1" * 64, "agent_image_id": "sha256:" + "2" * 64,
                                            "verifier_image": "sha256:" + "3" * 64}}
        self.responses = []
        self.requests = []
        self.before = []
        FixtureEnvironment.seed, FixtureEnvironment.instances = self.seed, []
        roots = dict(benchmark=self.root, pier=self.pier, mini_swe_agent=self.mini)
        sources = patch.object(runtime, "_sources", return_value=roots)
        sources.start()
        self.addCleanup(sources.stop)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.seed, check=True, capture_output=True, text=True).stdout

    def response(self, *commands, malformed=False):
        index = len(self.responses)
        self.responses.append({"id": f"offline-response-{index}", "object": "chat.completion", "model": self.config["model"],
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": "Reasoning before commands.",
                "tool_calls": [{"id": f"call-{index}-{number}", "type": "function", "function": {"name": "bash", "arguments": "{bad-json" if malformed else json.dumps({"command": command})}}
                               for number, command in enumerate(commands)]}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    def callback(self, **request):
        self.requests.append(deepcopy(request))
        self.assertFalse(any(env.started for env in FixtureEnvironment.instances if env.verifier))
        return self.responses[len(self.requests) - 1]

    def before_verifier(self, event):
        self.before.append(event)
        self.assertTrue(FixtureEnvironment.instances[0].stopped)
        self.assertFalse(any(env.started for env in FixtureEnvironment.instances if env.verifier))
        self.assertNotIn("reward", event)

    def run_native(self):
        return runtime.run_episode(self.benchmark, self.pier, self.mini, "fixture-task", self.config, self.folder,
                                   model_callback=self.callback, before_verifier=self.before_verifier, environment_factory=FixtureEnvironment)

    def commit_fix(self):
        return "printf 'def increment(): return 2\\ndef original(): return 3\\n' > calc.py && git add calc.py && git -c user.name=Fixture -c user.email=fixture@example.invalid commit -qm fix"

    def test_native_commit_patch_is_graded_in_pristine_separate_environment(self):
        self.response(self.commit_fix(), "cat calc.py")
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["status"], result["reward"], result["success"]), ("completed", 1, True))
        self.assertEqual(result["actual_agent_turns"], 2)
        self.assertEqual(len(self.before), 1)
        self.assertEqual(self.before[0]["model_calls"], 2)

        actor, verifier = FixtureEnvironment.instances
        self.assertFalse((actor.root / "app/hidden_test.py").exists())
        self.assertFalse((actor.root / "tests").exists())
        self.assertFalse((actor.root / "solution").exists())
        self.assertTrue((verifier.root / "app/hidden_test.py").exists())
        self.assertEqual(actor.task_env_config.docker_image, self.config["image_lock_entry"]["agent_image"])
        self.assertEqual(verifier.task_env_config.docker_image, self.config["image_lock_entry"]["verifier_image"])
        self.assertTrue(actor.stopped and verifier.stopped)
        native = next((self.folder / "native").iterdir())
        self.assertTrue((native / "artifacts/model.patch").read_text().startswith("diff --git"))
        for name in ("reward.json", "ctrf.json", "test-stdout.txt"):
            self.assertTrue((native / "verifier" / name).is_file(), name)
        trajectory = json.loads((native / "agent/mini-swe-agent.trajectory.json").read_text())
        self.assertEqual(trajectory["info"]["mini_version"], "2.4.6")
        self.assertEqual(trajectory["info"]["exit_status"], "Submitted")
        self.assertEqual(self.requests[0]["tools"][0]["function"]["name"], "bash")
        self.assertTrue(any(message.get("role") == "tool" for message in self.requests[1]["messages"]))

    def test_consecutive_task_runs_start_with_fresh_messages(self):
        self.response("printf 'PREVIOUS_TASK_ONLY_MARKER\\n'")
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        first = self.run_native()
        self.assertEqual(first["status"], "completed")
        self.assertIn("PREVIOUS_TASK_ONLY_MARKER", json.dumps(self.requests[1]["messages"]))
        self.folder = self.root / "second-episode"
        self.requests, self.responses, self.before = [], [], []
        FixtureEnvironment.instances = []
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        second = self.run_native()
        self.assertEqual(second["status"], "completed")
        self.assertEqual([message["role"] for message in self.requests[0]["messages"]], ["system", "user"])
        self.assertNotIn("PREVIOUS_TASK_ONLY_MARKER", json.dumps(self.requests))

    def test_empty_and_uncommitted_changes_remain_native_negative(self):
        self.response("printf 'def increment(): return 2\\ndef original(): return 3\\n' > calc.py")
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["reward"], result["success"]), (0, False))
        self.assertEqual(result["rewards"]["f2p"], 0)
        self.assertEqual(result["rewards"]["p2p"], 1)
        native = next((self.folder / "native").iterdir())
        self.assertEqual((native / "artifacts/model.patch").read_text(), "")
        self.assertIn("return 1", (FixtureEnvironment.instances[1].root / "app/calc.py").read_text())

    def test_command_repetition_requires_the_same_output_and_preserves_execution(self):
        self.response("cat calc.py")
        self.response(self.commit_fix(), "cat calc.py")
        self.response("cat calc.py", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["reward"], result["actual_agent_turns"]), (1, 3))
        row, = [json.loads(line) for line in (self.folder / "command_repetitions.jsonl").read_text().splitlines()]
        self.assertEqual((row["first_model_call_index"], row["model_call_index"], row["occurrences"]), (1, 2, 2))

    def test_incorrect_committed_patch_is_native_negative_with_p2p_evidence(self):
        self.response(self.commit_fix().replace("return 2", "return 9"))
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["status"], result["reward"], result["success"]), ("completed", 0, False))
        self.assertEqual((result["native_reward"], result["verifier_exit_code"]), (0, 0))
        self.assertIsNone(result["infrastructure_error"])
        self.assertEqual((result["rewards"]["f2p"], result["rewards"]["p2p"]), (0, 1))
        self.assertIn("return 9", (FixtureEnvironment.instances[1].root / "app/calc.py").read_text())

    def test_unavailable_report_command_does_not_become_probe_failure(self):
        script = self.task / "tests/test.sh"
        source = script.read_text().replace('python3 "$TESTS_DIR/grader.py" grade',
            'rm "$VERIFIER_DIR/fixture.xml"\npython3 "$TESTS_DIR/grader.py" grade\nverifier_fixture_unavailable_command')
        self.assertNotEqual(source, script.read_text())
        script.write_text(source)
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["status"], result["reward"], result["success"]), ("missing", None, None))
        self.assertEqual((result["native_reward"], result["verifier_exit_code"]), (0, 127))
        self.assertFalse(result["probe_eligible"])
        self.assertEqual(result["infrastructure_error"]["exception_type"], "VerifierCommandUnavailable")

    def test_response_cap_drains_all_native_actions_before_next_generation(self):
        self.config["max_agent_turns"] = 1
        self.response(self.commit_fix(), "printf drained > drained.txt")
        result = self.run_native()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual((result["classification"], result["reward"], result["success"]), ("agent_turn_limit", 1, None))
        self.assertTrue(result["truncated"])
        self.assertFalse(result["probe_eligible"])
        self.assertTrue((FixtureEnvironment.instances[0].root / "app/drained.txt").is_file())
        self.assertEqual(self.before[0]["model_calls"], 1)

    def test_native_format_recovery_keeps_original_response_and_does_not_execute_bad_call(self):
        self.response("touch should-not-exist", malformed=True)
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["reward"], result["actual_agent_turns"]), (1, 3))
        self.assertFalse((FixtureEnvironment.instances[0].root / "app/should-not-exist").exists())
        self.assertIn("Error parsing tool call arguments", self.requests[1]["messages"][-1]["content"])
        self.assertEqual(result["agent_calls"][0]["response"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{bad-json")

    def test_nonstring_native_bash_argument_is_a_recoverable_tool_receipt(self):
        self.response(17)
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["reward"], result["actual_agent_turns"]), (1, 3))
        receipt = json.loads(self.requests[1]["messages"][-1]["content"])
        self.assertEqual(receipt["returncode"], -1)
        self.assertIn("must be a string", receipt["exception_info"])

    def test_unresolved_images_fail_before_any_model_or_environment(self):
        self.config["image_lock_entry"]["agent_image"] = "fixture:mutable"
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.run_native()
        self.assertEqual((self.requests, FixtureEnvironment.instances), ([], []))

    def test_natural_submission_at_response_cap_keeps_native_grade(self):
        self.config["max_agent_turns"] = 2
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["classification"], result["reward"], result["success"]), ("success", 1, True))
        self.assertFalse(result["truncated"])

    def test_context_limit_stops_without_retry_and_preserves_censored_native_snapshot(self):
        from src.benchmark.deepswe.inference import InferenceLimit

        self.response(self.commit_fix())
        limit = InferenceLimit("context_limit", "offline context exhausted")
        callback = self.callback
        def capped_callback(**request):
            if self.requests:
                raise limit
            return callback(**request)
        self.callback = capped_callback
        result = self.run_native()
        self.assertEqual((result["classification"], result["reward"], result["success"]), ("context_limit", 1, None))
        self.assertEqual(result["actual_agent_turns"], 1)
        self.assertFalse(result["probe_eligible"])
        self.assertEqual(len(result["agent_calls"]), 2)
        self.assertEqual(self.before[0]["model_calls"], 1)

    def test_provider_retry_does_not_consume_an_additional_completed_response(self):
        import httpx
        from tenacity import wait_none

        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        responses = iter(self.responses)
        def retry_callback(**request):
            self.requests.append(deepcopy(request))
            if len(self.requests) == 1:
                raise httpx.ConnectError("offline transient provider error")
            return next(responses)
        self.callback = retry_callback
        with patch("minisweagent.models.utils.retry.wait_exponential", return_value=wait_none()):
            result = self.run_native()
        self.assertEqual((len(self.requests), result["actual_agent_turns"]), (3, 2))
        self.assertEqual(result["reward"], 1)
        self.assertEqual(self.before[0]["model_calls"], 2)
        self.assertNotIn("response", result["agent_calls"][0])

    def test_fatal_trace_failure_aborts_without_retry_or_false_negative(self):
        from src.benchmark.deepswe.inference import TraceValidationError

        attempts = []
        def invalid(**request):
            attempts.append(request)
            raise TraceValidationError("offline response/activation provenance mismatch")
        self.callback = invalid
        result = self.run_native()
        self.assertEqual(len(attempts), 1)
        self.assertEqual((result["status"], result["reward"], result["success"]), ("missing", None, None))
        self.assertEqual(result["infrastructure_error"]["exception_type"], "TraceValidationError")
        self.assertEqual(len(FixtureEnvironment.instances), 1)

    def test_native_agent_timeout_retains_censored_committed_snapshot_and_grader_order(self):
        self.config.update(agent_timeout_seconds=1, command_timeout_seconds=3)
        self.response(self.commit_fix() + " && sleep 2")
        result = self.run_native()
        self.assertEqual((result["classification"], result["reward"], result["success"]), ("agent_timeout", 1, None))
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["probe_eligible"])
        self.assertEqual((result["actual_agent_turns"], len(self.before)), (1, 1))

    def test_before_verifier_failure_does_not_start_grader_or_create_false_label(self):
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        def fail(event):
            raise runtime.DeepSWEInfrastructureError("prediction evidence not durable")
        self.before_verifier = fail
        result = self.run_native()
        self.assertEqual((result["status"], result["reward"], result["success"]), ("missing", None, None))
        self.assertEqual(len(FixtureEnvironment.instances), 1)
        self.assertTrue(FixtureEnvironment.instances[0].stopped)

    def test_cleanup_failure_retains_pending_owned_resource_and_rejects_grade(self):
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        async def fail_stop(env, delete=False):
            raise OSError("offline daemon unavailable")
        with patch.object(FixtureEnvironment, "stop", fail_stop):
            with self.assertRaisesRegex(runtime.DeepSWEInfrastructureError, "cleanup failed"):
                self.run_native()
        pending = json.loads((self.folder / "pending_cleanup.json").read_text())
        self.assertTrue(pending)
        self.assertTrue(all(row["session_id"].startswith("deepswe-") for row in pending))
        self.assertEqual(json.loads((self.folder / "runtime_metadata.json").read_text())["status"], "cleanup_failed")

    def test_cancellation_remains_same_exception_and_cleans_owned_environment(self):
        cancellation = KeyboardInterrupt("offline cancel")
        def cancel(**request):
            raise cancellation
        self.callback = cancel
        with self.assertRaises(KeyboardInterrupt) as raised:
            self.run_native()
        self.assertIs(raised.exception, cancellation)
        self.assertTrue(all(env.stopped for env in FixtureEnvironment.instances))
        self.assertFalse(any(env.verifier for env in FixtureEnvironment.instances))
        self.assertEqual(json.loads((self.folder / "runtime_metadata.json").read_text())["status"], "interrupted")

    def test_real_frozen_sources_pass_full_native_manifest_audit(self):
        from src.benchmark.deepswe.common import verify_source

        for name, root in (("benchmark", self.benchmark), ("pier", self.pier), ("mini_swe_agent", self.mini)):
            identity = verify_source(root, name)
            self.assertEqual(len(identity["revision"]), 40)

    def test_cancel_preserved_when_native_trajectory_save_fails(self):
        cancellation = KeyboardInterrupt("cancel before failing trajectory save")
        def cancel(**request):
            raise cancellation
        self.callback = cancel
        original_write = Path.write_text
        def write(path, *args, **kwargs):
            if path.name == "mini-swe-agent.trajectory.json":
                raise OSError("offline trajectory disk error")
            return original_write(path, *args, **kwargs)
        with patch.object(Path, "write_text", write), self.assertRaises(KeyboardInterrupt) as raised:
            self.run_native()
        self.assertIs(raised.exception, cancellation)
        self.assertTrue(all(env.stopped for env in FixtureEnvironment.instances))

    def test_cancel_preserved_when_cleanup_and_pending_diagnostic_write_fail(self):
        cancellation = KeyboardInterrupt("cancel with daemon/disk failure")
        def cancel(**request):
            raise cancellation
        self.callback = cancel
        async def fail_stop(env, delete=False):
            raise OSError("offline daemon failure")
        original = runtime._write
        def fail_pending(path, value):
            if path.name == "pending_cleanup.json":
                raise OSError("offline pending ledger disk error")
            return original(path, value)
        with patch.object(FixtureEnvironment, "stop", fail_stop), patch.object(runtime, "_write", fail_pending):
            with self.assertRaises(KeyboardInterrupt) as raised:
                self.run_native()
        self.assertIs(raised.exception, cancellation)
        self.assertEqual(runtime._EPISODES, {})

    def test_command_timeout_is_a_native_receipt_and_agent_can_recover(self):
        self.config["command_timeout_seconds"] = 1
        self.response("sleep 2; printf should-not-run > leaked-child.txt")
        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        result = self.run_native()
        self.assertEqual((result["reward"], result["actual_agent_turns"]), (1, 3))
        receipt = json.loads(self.requests[1]["messages"][-1]["content"])
        self.assertEqual(receipt["returncode"], 137)
        self.assertFalse((FixtureEnvironment.instances[0].root / "app/leaked-child.txt").exists())
        self.assertTrue(any(command.startswith("timeout -s KILL 1 bash -c ") for command in FixtureEnvironment.instances[0].commands))
        self.assertEqual(result["runtime"]["command_policy"]["timeout_seconds"], 1)

    def test_failed_native_collect_hook_does_not_become_empty_patch_negative(self):
        from pier.environments.base import ExecResult

        self.response(self.commit_fix())
        self.response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        original = FixtureEnvironment.exec
        async def execute(environment, command, **kwargs):
            if command.startswith("cd /app && mkdir") and "git diff --binary" in command:
                return ExecResult(return_code=1, stderr="offline Git read failure")
            return await original(environment, command, **kwargs)
        with patch.object(FixtureEnvironment, "exec", execute):
            result = self.run_native()
        self.assertEqual((result["status"], result["reward"], result["success"]), ("missing", None, None))
        self.assertEqual(len(FixtureEnvironment.instances), 1)
        self.assertEqual(result["infrastructure_error"]["exception_type"], "DeepSWEInfrastructureError")

    def test_production_cleanup_checks_nonzero_and_never_removes_cached_images(self):
        from pier.environments.base import ExecResult
        from pier.models.task.task import Task
        from pier.models.trial.paths import TrialPaths

        native_task = Task(self.task)
        env = FixtureEnvironment(environment_dir=self.task / "environment", session_id="deepswe-owned-fixture",
                                 task_env_config=native_task.config.environment, trial_paths=TrialPaths(self.folder))
        env._run_docker_compose_command = AsyncMock(return_value=ExecResult(return_code=1, stderr="permission denied"))
        env._cleanup_resources_compose_file = lambda: None
        state = {"folder": self.folder, "environments": [], "collect_commands": []}
        self.folder.mkdir(exist_ok=True)
        runtime._decorate_environment(env, state, verifier=False, expected_image="fixture", expected_id="sha256:" + "2" * 64, test_environment=False)
        with self.assertRaisesRegex(runtime.DeepSWEInfrastructureError, "permission denied"):
            asyncio.run(env.stop(delete=True))
        env._run_docker_compose_command.assert_awaited_once_with(["down", "--volumes", "--remove-orphans"])
        pending = json.loads((self.folder / "pending_cleanup.json").read_text())
        self.assertEqual(pending[0]["session_id"], "deepswe-owned-fixture")
        self.assertFalse(pending[0]["stopped"])

    def test_production_image_id_mismatch_blocks_environment_start(self):
        from pier.models.task.task import Task
        from pier.models.trial.paths import TrialPaths

        native_task = Task(self.task)
        env = FixtureEnvironment(environment_dir=self.task / "environment", session_id="deepswe-image-fixture",
                                 task_env_config=native_task.config.environment, trial_paths=TrialPaths(self.folder))
        state = {"folder": self.folder, "environments": [], "collect_commands": []}
        runtime._decorate_environment(env, state, verifier=False, expected_image="fixture@sha256:" + "1" * 64,
                                     expected_id="sha256:" + "2" * 64, test_environment=False)
        with patch.object(runtime, "_inspect_image", side_effect=runtime.DeepSWEInfrastructureError("image ID mismatch")):
            with self.assertRaisesRegex(runtime.DeepSWEInfrastructureError, "image ID mismatch"):
                asyncio.run(env.start())
        self.assertFalse(env.started)

    def test_owned_ledger_is_durable_before_partial_environment_start(self):
        seen = []
        async def fail_start(environment, force_build=False):
            ledger = json.loads((self.folder / "owned_environments.json").read_text())
            seen.append(deepcopy(ledger))
            raise OSError("offline partial Docker start")
        with patch.object(FixtureEnvironment, "start", fail_start):
            result = self.run_native()
        self.assertEqual(result["status"], "missing")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["environments"][0]["session_id"], "deepswe-" + seen[0]["owner_token"])
        self.assertFalse(seen[0]["environments"][0]["stopped"])
        self.assertEqual(self.requests, [])

    def cleanup_ledger(self):
        self.folder.mkdir()
        token = "a" * 32
        project = "deepswe-" + token
        ledger = {"schema_version": 1, "owner_token": token, "task_id": "fixture-task",
                  "environments": [{"session_id": project, "role": "agent", "stopped": False}]}
        (self.folder / "owned_environments.json").write_text(json.dumps(ledger))
        return project

    def test_reconcile_after_force_kill_removes_only_independently_verified_owned_resources(self):
        project = self.cleanup_ledger()
        resources = {"container": {"1" * 64: project, "9" * 64: "another-project"},
                     "network": {"2" * 64: project}, "volume": {"owned-volume": project}}
        commands = []
        def docker(command, **kwargs):
            commands.append(command)
            kind, operation = command[1:3]
            if operation == "ls":
                selected = command[-1].split("=", 2)[-1]
                output = "\n".join(key for key, owner in resources[kind].items() if owner == selected)
            elif operation == "inspect":
                output = json.dumps({"com.docker.compose.project": resources[kind][command[-1]]})
            elif operation == "rm":
                del resources[kind][command[-1]]
                output = "removed"
            else:
                raise AssertionError(command)
            return subprocess.CompletedProcess(command, 0, output, "")
        result = runtime.reconcile_owned_cleanup(self.folder, runner=docker)
        self.assertEqual(result["status"], "clean")
        self.assertEqual(resources, {"container": {"9" * 64: "another-project"}, "network": {}, "volume": {}})
        self.assertEqual(json.loads((self.folder / "pending_cleanup.json").read_text()), [])
        self.assertTrue(all(command[1] in {"container", "network", "volume"} for command in commands))

    def test_reconcile_refuses_mismatched_owner_and_preserves_pending(self):
        self.cleanup_ledger()
        commands = []
        def docker(command, **kwargs):
            commands.append(command)
            output = "1" * 64 if command[2] == "ls" else json.dumps({"com.docker.compose.project": "another-project"})
            return subprocess.CompletedProcess(command, 0, output, "")
        with self.assertRaisesRegex(runtime.DeepSWEInfrastructureError, "ownership"):
            runtime.reconcile_owned_cleanup(self.folder, runner=docker)
        self.assertFalse(any(command[2] == "rm" for command in commands))
        self.assertFalse(json.loads((self.folder / "pending_cleanup.json").read_text())[0]["stopped"])

    def test_reconcile_daemon_failure_and_cancellation_do_not_clear_pending(self):
        self.cleanup_ledger()
        def unavailable(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, "", "Cannot connect to the Docker daemon")
        with self.assertRaisesRegex(runtime.DeepSWEInfrastructureError, "Cannot connect"):
            runtime.reconcile_owned_cleanup(self.folder, runner=unavailable)
        self.assertFalse(json.loads((self.folder / "pending_cleanup.json").read_text())[0]["stopped"])
        cancellation = KeyboardInterrupt("cancel owned reconciliation")
        def cancel(command, **kwargs):
            raise cancellation
        with self.assertRaises(KeyboardInterrupt) as raised:
            runtime.reconcile_owned_cleanup(self.folder, runner=cancel)
        self.assertIs(raised.exception, cancellation)
        self.assertFalse(json.loads((self.folder / "pending_cleanup.json").read_text())[0]["stopped"])

    def test_first_native_import_uses_owned_config_and_restores_parent_environment(self):
        config_dir = self.root / "user-mini-config"
        config_dir.mkdir()
        (config_dir / ".env").write_text("DO_NOT_LOAD_USER_MINI_DOTENV=1\n")
        code = '''
import json, os, pathlib, sys
from types import SimpleNamespace
from unittest.mock import patch
from src.benchmark.deepswe import runtime
benchmark, pier, mini, output, user_config = map(pathlib.Path, sys.argv[1:])
output = output.resolve()
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(user_config)
os.environ["MSWEA_SILENT_STARTUP"] = "prior-silent-value"
os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "7"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "prior-cost-value"
prior = {key: os.environ[key] for key in ("MSWEA_GLOBAL_CONFIG_DIR", "MSWEA_SILENT_STARTUP", "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "LITELLM_LOCAL_MODEL_COST_MAP")}
assert "minisweagent" not in sys.modules
async def native(state, *args):
 import minisweagent
 assert minisweagent.global_config_dir.is_relative_to(output)
 assert not minisweagent.global_config_file.exists()
 assert "DO_NOT_LOAD_USER_MINI_DOTENV" not in os.environ
 assert os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] == "10"
 assert os.environ["MSWEA_SILENT_STARTUP"] == "1"
 assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
 return SimpleNamespace(verifier_result=SimpleNamespace(rewards={"reward": 0}), exception_info=None, model_dump=lambda **kwargs: {})
config = {"model": "openai/offline", "image_lock_entry": {"agent_image": "fixture@sha256:" + "1"*64, "agent_image_id": "sha256:" + "2"*64, "verifier_image": "sha256:" + "3"*64}}
with patch.object(runtime, "_run", native):
 runtime.run_episode(benchmark, pier, mini, "cattrs-partial-structuring-recovery", config, output, model_callback=None, environment_factory=lambda **kwargs: None)
assert {key: os.environ[key] for key in prior} == prior
assert "DO_NOT_LOAD_USER_MINI_DOTENV" not in os.environ
print("owned import guard verified")
'''
        completed = subprocess.run([sys.executable, "-c", code, str(self.benchmark), str(self.pier), str(self.mini),
                                    str(self.root / "fresh-import"), str(config_dir)], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "owned import guard verified")


if __name__ == "__main__":
    unittest.main()
