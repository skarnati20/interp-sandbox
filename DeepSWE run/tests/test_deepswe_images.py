"""Immutable DeepSWE image locks use injected Docker responses, never a daemon."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.benchmark.deepswe import images
from src.benchmark.deepswe.common import digest, file_digest, rollout_protocol_sha256


class FakeDocker:
    def __init__(self, task):
        self.task = task
        self.calls = []
        self.cached = True
        self.bad_head = False
        self.timeout_probe = False
        self.cleanup_failure = False
        self.changed_id = False
        self.contexts = []
        self.labels = {}
        self.agent = {"Id": "sha256:" + "a" * 64, "Os": "linux", "Architecture": "amd64",
                      "RepoDigests": ["public.example/team/task@sha256:" + "d" * 64]}
        self.verifier_id = "sha256:" + "b" * 64

    def __call__(self, command, **options):
        self.calls.append((command, options))
        assert command[0] == "docker"
        action = command[1:]
        if action[:2] == ["image", "inspect"]:
            reference = action[2]
            if reference == self.task["agent_image"] and not self.cached:
                raise subprocess.CalledProcessError(1, command, stderr="No such image")
            if reference.startswith("deepswe-verifier-lock:") or reference == self.verifier_id:
                image = {"Id": self.verifier_id, "Os": "linux", "Architecture": "amd64", "Config": {"Labels": self.labels}}
            else:
                image = copy.deepcopy(self.agent)
                if self.changed_id:
                    image["Id"] = "sha256:" + "c" * 64
            return subprocess.CompletedProcess(command, 0, json.dumps([image]), "")
        if action[0] == "pull":
            self.cached = True
            return subprocess.CompletedProcess(command, 0, "pulled", "")
        if action[0] == "run":
            if self.timeout_probe:
                raise subprocess.TimeoutExpired(command, options["timeout"])
            head = "e" * 40 if self.bad_head else "a" * 40
            return subprocess.CompletedProcess(command, 0, head + "\n" + "a" * 40 + "\n", "")
        if action[:2] == ["rm", "--force"]:
            return subprocess.CompletedProcess(command, 1, "", "permission denied" if self.cleanup_failure else "No such container")
        if action[0] == "build":
            context = Path(action[-1])
            self.contexts.append(context)
            assert set(path.name for path in context.iterdir()) == {"Dockerfile", "test.sh", "test.patch", "grader.py", "config.json"}
            assert (context / "Dockerfile").read_text().splitlines()[0] == "FROM " + self.agent["RepoDigests"][0]
            self.labels = {action[index + 1].split("=", 1)[0]: action[index + 1].split("=", 1)[1]
                           for index, value in enumerate(action) if value == "--label"}
            return subprocess.CompletedProcess(command, 0, "built", "")
        raise AssertionError(f"Unexpected Docker operation: {command}")


class TestDeepSWEImages(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.task_dir = self.root / "source" / "tasks" / "fixture-native-task"
        (self.task_dir / "tests").mkdir(parents=True)
        dockerfile = "FROM public.example/team/task:mutable\n" + "".join(f"COPY {name} /tests/{name}\n" for name in images._HIDDEN_FILES) + "RUN chmod +x /tests/test.sh\n"
        (self.task_dir / "tests" / "Dockerfile").write_text(dockerfile)
        for name in images._HIDDEN_FILES:
            (self.task_dir / "tests" / name).write_text("frozen hidden fixture " + name)
        self.task = {"task_id": "fixture-native-task", "task_number": 1, "base_commit": "a" * 7,
                     "agent_image": "public.example/team/task:mutable", "verifier_image_from": "public.example/team/task:mutable",
                     "collect_sha256": "2" * 64}
        self.refresh_task()
        self.catalog = {"upstream_revision": "f" * 40, "source_sha256": "1" * 64, "tasks": [self.task]}
        self.plan = {"upstream_revision": "f" * 40, "source_sha256": "1" * 64,
                     "catalog_sha256": images.catalog_digest(self.catalog)}
        self.source = {"revision": "f" * 40, "tree_sha256": "1" * 64}
        self.output = self.root / "images.json"
        self.fake = FakeDocker(self.task)
        # Plans/source validation has its own tests; this module receives a
        # small frozen fixture at those boundaries to keep Docker tests local.
        self.addCleanup(patch.stopall)
        patch.object(images, "selected_tasks", return_value=[self.task]).start()
        patch.object(images, "plan_digest", side_effect=digest).start()
        patch.object(images, "load_catalog", return_value=self.catalog).start()
        self.source_check = patch.object(images, "verify_source", return_value=self.source).start()
        patch.object(images.subprocess, "run", side_effect=AssertionError("Real Docker execution is forbidden in these tests")).start()

    def refresh_task(self):
        files = {path.relative_to(self.task_dir).as_posix(): file_digest(path) for path in self.task_dir.rglob("*") if path.is_file()}
        self.task.update(task_files=files, task_sha256=digest(files), verifier_sha256=digest(files))

    def create(self, **options):
        return images.lock_images(self.plan, self.root / "source", self.output, runner=self.fake, **options)

    def test_resolves_immutable_pair_and_builds_only_private_pinned_verifier(self):
        lock = self.create()
        entry = lock["tasks"][self.task["task_id"]]
        self.assertEqual(entry["agent_image"], self.fake.agent["RepoDigests"][0])
        self.assertEqual(entry["verifier_image"], self.fake.verifier_id)
        self.assertEqual(entry["verifier_from"], entry["agent_image"])
        self.assertEqual(entry["resolved_base_commit"], "a" * 40)
        self.assertEqual(images.load_image_lock(self.output, self.plan), lock)
        self.assertEqual(images.load_image_lock(self.output), lock)
        self.source_check.assert_called_once_with(self.root / "source", "benchmark")
        self.assertFalse(any(command[1] == "pull" for command, _ in self.fake.calls))
        runs = [command for command, _ in self.fake.calls if command[1] == "run"]
        self.assertEqual(len(runs), 1)
        self.assertIn("--rm", runs[0])
        self.assertEqual(runs[0][runs[0].index("--network") + 1], "none")
        name = runs[0][runs[0].index("--name") + 1]
        self.assertRegex(name, r"^deepswe-lock-[0-9a-f]{32}$")
        self.assertIn(["docker", "rm", "--force", name], [command for command, _ in self.fake.calls])
        builds = [command for command, _ in self.fake.calls if command[1] == "build"]
        self.assertIn("--pull=false", builds[0])
        self.assertTrue(all(not path.exists() for path in self.fake.contexts))
        inspected = images.verify_locked_images(entry, runner=self.fake)
        self.assertEqual(inspected["agent"]["Id"], entry["agent_image_id"])

    def test_pull_is_explicit_and_missing_cached_image_never_auto_fetches(self):
        self.fake.cached = False
        with self.assertRaisesRegex(ValueError, "not cached"):
            self.create()
        self.assertFalse(any(command[1] == "pull" for command, _ in self.fake.calls))
        self.assertFalse(self.output.exists())
        self.fake.calls.clear()
        lock = self.create(pull=True)
        self.assertEqual(self.fake.calls[0][0][1:4], ["pull", "--platform", "linux/amd64"])
        self.assertTrue(lock["tasks"])

    def test_wrong_platform_or_missing_repository_digest_is_rejected(self):
        for field, value in (("Architecture", "arm64"), ("Os", "windows"), ("RepoDigests", [])):
            original = copy.deepcopy(self.fake.agent)
            self.fake.agent[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.create()
            self.fake.agent = original
        self.assertFalse(self.output.exists())

    def test_bad_commit_and_probe_timeout_always_clean_only_the_owned_container(self):
        for timeout in (False, True):
            self.fake.calls.clear()
            self.fake.bad_head = not timeout
            self.fake.timeout_probe = timeout
            self.fake.cleanup_failure = timeout
            expected = subprocess.TimeoutExpired if timeout else ValueError
            with self.subTest(timeout=timeout), self.assertRaises(expected) as raised:
                self.create()
            runs = [command for command, _ in self.fake.calls if command[1] == "run"]
            name = runs[0][runs[0].index("--name") + 1]
            removals = [command for command, _ in self.fake.calls if command[1] == "rm"]
            self.assertEqual(removals, [["docker", "rm", "--force", name]])
            self.assertFalse(any("prune" in command for command, _ in self.fake.calls))
            if timeout:
                self.assertTrue(any("cleanup failed" in note for note in raised.exception.__notes__))
            self.assertFalse(self.output.exists())

    def test_changed_source_or_unexpected_from_is_rejected_before_any_docker_operation(self):
        dockerfile = self.task_dir / "tests" / "Dockerfile"
        dockerfile.write_text(dockerfile.read_text() + "FROM another-floating-image:latest\n")
        with self.assertRaisesRegex(ValueError, "Frozen task files changed"):
            self.create()
        self.assertEqual(self.fake.calls, [])
        self.refresh_task()
        with self.assertRaisesRegex(ValueError, "Verifier must start"):
            self.create()
        self.assertEqual(self.fake.calls, [])

    def test_cached_image_change_and_lock_tampering_cannot_be_used(self):
        lock = self.create()
        entry = lock["tasks"][self.task["task_id"]]
        self.fake.changed_id = True
        with self.assertRaisesRegex(ValueError, "ID/platform"):
            images.verify_locked_images(entry, runner=self.fake)
        for key, value in (("agent_image", self.task["agent_image"]), ("verifier_image", "floating:latest"),
                           ("resolved_base_commit", "e" * 40), ("task_sha256", "wrong")):
            tampered = copy.deepcopy(lock)
            tampered["tasks"][self.task["task_id"]][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                images.validate_image_lock(self.plan, tampered)
        wrong_plan = copy.deepcopy(self.plan)
        wrong_plan["different_partition"] = True
        with self.assertRaisesRegex(ValueError, "exactly the saved plan"):
            images.validate_image_lock(wrong_plan, lock)

    def test_existing_output_is_never_overwritten_and_prevents_docker_side_effects(self):
        self.output.write_text("user-owned lock")
        with self.assertRaises(FileExistsError):
            self.create(pull=True)
        self.assertEqual(self.output.read_text(), "user-owned lock")
        self.source_check.assert_not_called()
        self.assertEqual(self.fake.calls, [])

    def test_train_lock_preserves_full_plan_and_never_fetches_test_images(self):
        self.plan["mode"] = "experiment"
        self.task["probe_split"] = "train"
        test_task = {**self.task, "task_id": "held-out-task", "probe_split": "test",
                     "agent_image": "public.example/team/held-out:mutable"}
        self.catalog["tasks"].append(test_task)
        self.plan["catalog_sha256"] = images.catalog_digest(self.catalog)
        with patch.object(images, "selected_tasks", return_value=[self.task, test_task]):
            lock = self.create(partition="train", pull=True)
            self.assertEqual(lock["plan_sha256"], digest(self.plan))
            self.assertEqual(lock["partition"], "train")
            self.assertEqual(set(lock["tasks"]), {self.task["task_id"]})
            self.assertEqual(images.load_image_lock(self.output, self.plan), lock)
            self.assertEqual(images.validate_image_lock(self.plan, lock, partition="train"), lock)
            for partition in ("all", "test"):
                with self.subTest(partition=partition), self.assertRaisesRegex(ValueError, "requested partition"):
                    images.validate_image_lock(self.plan, lock, partition=partition)
            self.assertFalse(any(test_task["agent_image"] in command for command, _ in self.fake.calls))
            tampered = copy.deepcopy(lock)
            tampered["tasks"][test_task["task_id"]] = lock["tasks"][self.task["task_id"]]
            with self.assertRaisesRegex(ValueError, "exactly the saved plan"):
                images.validate_image_lock(self.plan, tampered)
            tampered = copy.deepcopy(lock)
            tampered["tasks"].clear()
            with self.assertRaisesRegex(ValueError, "exactly the saved plan"):
                images.validate_image_lock(self.plan, tampered)

    def test_partition_lock_rejects_non_experiment_or_unknown_scope_before_docker(self):
        for partition in ("train", "test", "unknown"):
            with self.subTest(partition=partition), self.assertRaisesRegex(ValueError, "partition"):
                self.create(partition=partition)
        self.assertEqual(self.fake.calls, [])

    def test_legacy_full_lock_still_covers_train_and_test(self):
        self.plan["mode"] = "experiment"
        self.task["probe_split"] = "train"
        self.plan["catalog_sha256"] = images.catalog_digest(self.catalog)
        lock = self.create()
        self.assertNotIn("partition", lock)
        for partition in ("all", "train", "test"):
            self.assertEqual(images.validate_image_lock(self.plan, lock, partition=partition), lock)

    def test_partition_protocol_matches_across_train_test_but_binds_frozen_plan(self):
        lock = {**self.create(), "partition": "train"}
        config = {"model": {"model": "fixture", "temperature": 1}, "image_lock": lock,
                  "agent_timeout_seconds": 10800}
        held_out = copy.deepcopy(config)
        held_out["image_lock"].update(partition="test", tasks={"held-out-task": {"immutable": "other-image"}})
        self.assertEqual(rollout_protocol_sha256(config), rollout_protocol_sha256(held_out))
        for key in ("plan_sha256", "catalog_sha256", "source", "platform"):
            changed = copy.deepcopy(held_out)
            changed["image_lock"][key] = "different"
            self.assertNotEqual(rollout_protocol_sha256(config), rollout_protocol_sha256(changed))
        held_out["agent_timeout_seconds"] += 1
        self.assertNotEqual(rollout_protocol_sha256(config), rollout_protocol_sha256(held_out))


if __name__ == "__main__":
    unittest.main()
