"""Package staging validates target tags, dependency pins and downloaded bytes."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage_inference", ROOT / "scripts/stage_bizagent_inference.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class TestDependencyStaging(unittest.TestCase):
    def test_upstream_build_suffix_must_match_metadata_before_pip_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "demo-1.0+cu12-cp312-cp312-linux_x86_64.whl"
            with zipfile.ZipFile(path, "w") as wheel:
                wheel.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nVersion: 1.0\n")
            original = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "filename and internal"):
                stage.wheel_requirements(path)
            corrected = path.with_name("demo-1.0-cp312-cp312-linux_x86_64.whl")
            path.rename(corrected)
            self.assertEqual(stage.wheel_requirements(corrected), [])
            self.assertEqual(hashlib.sha256(corrected.read_bytes()).hexdigest(), original)

    def test_wrong_platform_and_python_wheels_do_not_satisfy_cuda_target(self):
        items = [{"filename": name, "packagetype": "bdist_wheel"} for name in
                 ("demo-1.0-cp312-cp312-macosx_11_0_arm64.whl", "demo-1.0-cp311-cp311-manylinux2014_x86_64.whl")]
        with self.assertRaisesRegex(ValueError, "No pinned artifact"):
            stage.choose_artifact({"urls": items})
        items.append({"filename": "demo-1.0-py3-none-any.whl", "packagetype": "bdist_wheel", "requires_python": ">=3.13"})
        with self.assertRaisesRegex(ValueError, "No pinned artifact"):
            stage.choose_artifact({"urls": items})
        items[-1]["requires_python"] = ">=3.12"
        self.assertEqual(stage.choose_artifact({"urls": items})["filename"], "demo-1.0-py3-none-any.whl")

    def test_closure_checks_linux_markers_and_retains_provider_requirements(self):
        external = stage.check_closure(["torch>=2.7", 'triton>=3.3; extra == "cuda"', 'linux-only>=2; sys_platform == "linux"',
                                        'mac-only; sys_platform == "darwin"', 'optional; extra == "test"'], {"linux-only": "2.1"})
        self.assertEqual(external, ["torch>=2.7", 'triton>=3.3; extra == "cuda"'])
        for dependency in ("missing>=1", "torch>=2.9", "linux-only>=3"):
            with self.subTest(dependency=dependency), self.assertRaisesRegex(ValueError, "unsatisfied"):
                stage.check_closure([dependency], {"linux-only": "2.1"})

    def test_stage_checks_hashes_and_keeps_failed_report_without_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "requirements-bizagent-inference.txt").write_text("demo==1.0\n")
            (root / "requirements-bizagent-inference-accelerated.txt").write_text("")
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as wheel:
                wheel.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nVersion: 1.0\n")
            content = data.getvalue()
            item = {"filename": "demo-1.0-py3-none-any.whl", "packagetype": "bdist_wheel",
                    "url": "https://files.pythonhosted.org/demo.whl", "digests": {"sha256": hashlib.sha256(content).hexdigest()}}
            def fetch(url):
                return json.dumps({"urls": [item]}).encode() if url.endswith("/json") else content
            report = stage.stage(root / "good", root=root, fetch=fetch)
            self.assertEqual(report["status"], "passed_artifact_checks_cuda_pending")
            self.assertFalse(report["cuda_execution_verified"])
            with patch.object(stage, "ROOT", root):
                stage.verify_wheelhouse(root / "good")
                (root / "good" / item["filename"]).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    stage.verify_wheelhouse(root / "good")
            item["digests"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Invalid package artifact"):
                stage.stage(root / "bad", root=root, fetch=fetch)
            self.assertEqual(json.loads((root / "bad/dependency-preflight.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
