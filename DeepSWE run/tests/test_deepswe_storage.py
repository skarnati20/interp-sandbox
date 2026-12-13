"""Docker mount protocol and fail-fast behavior without a daemon."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from src.benchmark.deepswe.storage import verify_docker_mount


class MountDocker:
    def __init__(self, *, visible=True, error=None, cleanup_failure=False):
        self.calls = []
        self.visible, self.error, self.cleanup_failure = visible, error, cleanup_failure

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        if command[1] == "run":
            if self.error:
                raise self.error
            mount = command[command.index("--mount") + 1]
            root = Path(mount.removeprefix("type=bind,src=").removesuffix(",dst=/mount-check"))
            if self.visible:
                assert (root / "host").read_text() == command[-1]
                (root / "container").write_text(command[-1])
            return subprocess.CompletedProcess(command, 0, "", "")
        assert command[1:3] == ["rm", "--force"]
        return subprocess.CompletedProcess(command, int(self.cleanup_failure), "", "daemon unavailable" if self.cleanup_failure else "")


class TestDockerMount(unittest.TestCase):
    def test_bidirectional_receipt_uses_owned_scratch_locked_image_and_no_network(self):
        with tempfile.TemporaryDirectory() as directory:
            docker = MountDocker()
            report = verify_docker_mount(directory, "sha256:" + "a" * 64, runner=docker)
            self.assertEqual(report["status"], "passed")
            self.assertTrue(report["host_to_container"] and report["container_to_host"])
            command = docker.calls[0]
            self.assertEqual(command[command.index("--pull") + 1], "never")
            self.assertEqual(command[command.index("--network") + 1], "none")
            self.assertIn("--read-only", command)
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertEqual(docker.calls[-1][-1], command[command.index("--name") + 1])

    def test_hidden_receipt_timeout_and_interrupt_all_clean_only_owned_container(self):
        for docker in (MountDocker(visible=False), MountDocker(error=subprocess.TimeoutExpired("docker", 45)),
                       MountDocker(error=KeyboardInterrupt("cancel"))):
            with self.subTest(docker=docker), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(KeyboardInterrupt if isinstance(docker.error, KeyboardInterrupt) else ValueError):
                    verify_docker_mount(directory, "sha256:" + "a" * 64, runner=docker)
                self.assertEqual(docker.calls[-1][1:3], ["rm", "--force"])
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_cleanup_failure_cannot_claim_ready(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(RuntimeError, "cleanup"):
            verify_docker_mount(directory, "sha256:" + "a" * 64, runner=MountDocker(cleanup_failure=True))

    def test_unlocked_image_rejected_without_docker(self):
        docker = MountDocker()
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "locked"):
            verify_docker_mount(directory, "latest", runner=docker)
        self.assertEqual(docker.calls, [])


if __name__ == "__main__":
    unittest.main()
