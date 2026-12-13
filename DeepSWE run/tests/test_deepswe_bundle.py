"""Source delivery and example configs require no Docker, network, or inference."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest

from src.benchmark.deepswe.collection import IMPLEMENTATION_PATHS, validate_config
from src.benchmark.deepswe.plans import create_plan

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bundle_deepswe", ROOT / "scripts/bundle_deepswe.py")
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class TestDeepSWEBundle(unittest.TestCase):
    def test_optimized_128k_configs_pair_checkpoints_fast_kernels_and_8192_tokens(self):
        service = json.loads((ROOT / "configs/deepswe/agent.qwen3_8_27b.128k.optimized.service.json").read_text())
        config = json.loads((ROOT / "configs/deepswe/collection.pilot.128k.optimized.json").read_text())
        config = validate_config(config, create_plan(task_numbers=[3], mode="pilot"))
        self.assertEqual(config["activation_capture"], "checkpoints")
        self.assertEqual(config["seed_schedule"], "per_response_v1")
        self.assertEqual(config["outcome_policy"], "native_verifier")
        self.assertTrue(service["require_accelerated_kernels"])
        self.assertEqual(config["model"]["max_tokens"], service["max_new_tokens"])
        self.assertEqual(service["context_limit"] - service["max_new_tokens"], 122880)
        self.assertEqual(config["model"]["expected_context_limit"], service["context_limit"])

    def test_example_configs_are_valid_and_share_one_pinned_assistant(self):
        service = json.loads((ROOT / "configs/deepswe/agent.qwen3_8_27b.service.json").read_text())
        self.assertEqual(service["role"], "assistant")
        self.assertEqual(service["model"], "Qwen/Qwen3.8-27B")
        self.assertEqual(service["model_revision"], "37561816e66b5b9153b1b64c10968c18c1e6f4a0")
        self.assertEqual(service["tokenizer_revision"], service["model_revision"])
        self.assertEqual(service["context_limit"], 32768)
        self.assertEqual(service["max_new_tokens"], 4096)
        self.assertEqual(service["tool_parser_family"], "qwen3_5_xml")
        self.assertEqual(service["layer_ids"], [32])
        self.assertEqual(service["anchors"], ["pre_gen", "post_gen"])
        self.assertEqual(service["chat_template_kwargs"], {"enable_thinking": False, "preserve_thinking": True})
        for mode in ("experiment", "calibration", "pilot"):
            with self.subTest(mode=mode):
                plan = create_plan(task_numbers=[3, 4], train_tasks=1, eval_tasks=1) if mode == "experiment" else create_plan(task_numbers=[3], mode=mode)
                config = validate_config(json.loads((ROOT / f"configs/deepswe/collection.{mode}.json").read_text()), plan)
                self.assertEqual(config["max_agent_turns"], 200 if mode == "pilot" else None)
                self.assertEqual(config["checkpoints"], [1, 5, 10, 25, 50, 75])
                self.assertEqual(config["outcome_policy"], "natural_completion_only" if mode == "pilot" else "native_verifier")
                self.assertFalse(set(config) & {"user", "simulator", "api_key", "password"})
                for key in ("model", "model_revision", "api_key_env", "artifact_key_env"):
                    self.assertEqual(config["model"][key], service[key])
                self.assertEqual(config["model"]["max_tokens"], service["max_new_tokens"])
                self.assertEqual(config["model"]["expected_context_limit"], service["context_limit"])
                self.assertEqual(config["model"]["expected_context_limit"] - config["model"]["max_tokens"], 28672)

    def test_pilot_bounds_are_distinct_from_calibration_and_experiment(self):
        configs = {mode: json.loads((ROOT / f"configs/deepswe/collection.{mode}.json").read_text())
                   for mode in ("pilot", "calibration", "experiment")}
        pilot = configs["pilot"]
        self.assertEqual(pilot["max_agent_turns"], 200)
        self.assertEqual(pilot["agent_timeout_seconds"], 5400)
        self.assertEqual(pilot["verifier_timeout_seconds"], 1800)
        self.assertEqual(pilot["wall_clock_seconds"], 7800)
        self.assertEqual(pilot["wall_clock_seconds"] - pilot["agent_timeout_seconds"] - pilot["verifier_timeout_seconds"], 600)
        for mode in ("calibration", "experiment"):
            self.assertIsNone(configs[mode]["max_agent_turns"])
            self.assertEqual(configs[mode]["agent_timeout_seconds"], 10800)
            self.assertEqual(configs[mode]["verifier_timeout_seconds"], 1800)
            self.assertEqual(configs[mode]["wall_clock_seconds"], 18000)

    def test_bundle_is_deterministic_complete_and_excludes_unlisted_files(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            first, second = directory / "first.tar.gz", directory / "second.tar.gz"
            a, b = bundle.build_bundle(first), bundle.build_bundle(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(a["archive_sha256"], b["archive_sha256"])
            manifest = json.loads(Path(a["manifest"]).read_text())
            self.assertTrue(set(IMPLEMENTATION_PATHS).issubset(manifest["files"]))
            self.assertIn("src/benchmark/deepswe/native.py", manifest["files"])
            self.assertTrue(all(name.startswith(("src/", "scripts/", "configs/deepswe/", "docs/", "tests/", "requirements-")) for name in manifest["files"]))
            self.assertFalse(any(name.startswith(("external/", "artifacts/", "outputs/", ".")) for name in manifest["files"]))
            with tarfile.open(first) as archive:
                self.assertEqual(set(archive.getnames()), {f"{bundle.PREFIX}/{name}" for name in manifest["files"]} | {f"{bundle.PREFIX}/bundle_manifest.json"})
                for name, item in manifest["files"].items():
                    content = archive.extractfile(f"{bundle.PREFIX}/{name}").read()
                    self.assertEqual(hashlib.sha256(content).hexdigest(), item["sha256"])
                    self.assertEqual(len(content), item["bytes"])
                self.assertEqual(archive.extractfile(f"{bundle.PREFIX}/bundle_manifest.json").read(), Path(a["manifest"]).read_bytes())

    def test_no_overwrite_and_sidecar_collision_rolls_back_owned_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bundle.tar.gz"
            sidecar = output.with_name(output.name + ".manifest.json")
            output.write_bytes(b"existing archive")
            with self.assertRaises(FileExistsError):
                bundle.build_bundle(output)
            self.assertEqual(output.read_bytes(), b"existing archive")
            output.unlink()
            sidecar.write_bytes(b"existing manifest")
            with self.assertRaises(FileExistsError):
                bundle.build_bundle(output)
            self.assertFalse(output.exists())
            self.assertEqual(sidecar.read_bytes(), b"existing manifest")

    def test_symlink_source_is_rejected_before_creating_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            for name in bundle.bundle_paths():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            target = root / "docs/deepswe.md"
            target.unlink()
            target.symlink_to(ROOT / "docs/deepswe.md")
            output = Path(directory) / "bundle.tar.gz"
            with self.assertRaisesRegex(ValueError, "symlink"):
                bundle.build_bundle(output, root=root)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
