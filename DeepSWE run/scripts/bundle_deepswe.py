"""Create a deterministic, allowlisted DeepSWE source bundle without running it."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent.parent
PREFIX = "deepswe-bundle"
EXTRA_PATHS = (
    "configs/deepswe/plan.experiment.qwen4.40-20.cv.json", "docs/deepswe-training-cv.md",
    "tests/test_deepswe_training_cv.py",
    "tests/test_deepswe_recovery.py",
    "src/benchmark/deepswe/representation_comparison.py", "scripts/compare_deepswe_representations.py",
    "configs/deepswe/comparison.qwen4_fp8.json", "docs/deepswe-representation-comparison.md",
    "tests/test_deepswe_representation_comparison.py",
    "src/bizagent_inference/qwen4_qsa.py", "configs/deepswe/comparison.qwen4_fp8.turn15-20.json",
    "src/bizagent_inference/qwen4.py", "scripts/stage_deepswe_qwen4.py", "scripts/serve_deepswe_qwen4.py",
    "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json", "configs/deepswe/replay.qwen4_fp8.json",
    "tests/test_deepswe_qwen4.py",
    "scripts/check_deepswe_qwen4.py", "scripts/setup_deepswe_qwen4_replay.sh",
    "requirements-deepswe-qwen4-replay.txt", "docs/deepswe-qwen4.md",
    "requirements-deepswe-qwen4-replay-linux.txt",
    "src/bizagent_inference/__init__.py", "src/bizagent_inference/engine.py",
    "src/bizagent_inference/server.py", "src/bizagent_inference/tools.py",
    "scripts/serve_bizagent_model.py", "scripts/setup_bizagent_inference.sh",
    "scripts/setup_deepswe_vllm.sh", "requirements-deepswe-vllm.txt",
    "requirements-deepswe-vllm-toolchain.txt", "requirements-deepswe-replay.txt",
    "requirements-bizagent-inference.txt", "requirements-bizagent-inference-accelerated.txt", "scripts/bundle_deepswe.py",
    "configs/deepswe/agent.qwen3_8_27b.service.json",
    "configs/deepswe/collection.experiment.json", "configs/deepswe/collection.calibration.json",
    "configs/deepswe/collection.experiment.vllm.json", "configs/deepswe/plan.experiment.vllm.10-40.json",
    "tests/test_deepswe_token_replay.py", "scripts/smoke_deepswe_vllm.py", "tests/test_deepswe_vllm_smoke.py",
    "configs/deepswe/collection.pilot.json", "docs/deepswe.md",
    "tests/test_deepswe_bundle.py", "tests/test_deepswe_collection.py", "tests/test_deepswe_forecast.py",
    "tests/test_deepswe_images.py", "tests/test_deepswe_inference.py", "tests/test_deepswe_plans.py",
    "tests/test_deepswe_runtime.py", "tests/test_deepswe_storage.py", "tests/test_deepswe_baselines.py",
    "scripts/stage_bizagent_inference.py", "tests/test_deepswe_dependencies.py",
    "src/benchmark/deepswe/preflight.py", "scripts/preflight_deepswe.py", "tests/test_deepswe_preflight.py",
    "src/benchmark/deepswe/capacity.py", "src/benchmark/deepswe/capacity_prompts.py",
    "scripts/check_deepswe_capacity.py", "tests/test_deepswe_capacity.py",
    "scripts/replay_deepswe_seed.py", "tests/test_deepswe_seed_replay.py",
    "configs/deepswe/collection.pilot.128k.seeded.json",
    "configs/deepswe/collection.pilot.128k.optimized.json", "configs/deepswe/agent.qwen3_8_27b.128k.optimized.service.json",
    "tests/test_deepswe_capacity_prompts.py", "tests/test_deepswe_capacity_configs.py",
    "configs/deepswe/agent.qwen3_8_27b.262k.service.json", "configs/deepswe/collection.pilot.262k.json",
    "docs/deepswe-capacity.md", "tests/fixtures/qwen3_8_27b/config.json",
    "tests/fixtures/qwen3_8_27b/generation_config.json", "tests/fixtures/qwen3_8_27b/tokenizer_config.json",
    "tests/fixtures/qwen3_8_27b/chat_template.jinja", "tests/fixtures/qwen3_8_27b/source.json",
)


def bundle_paths(root=ROOT):
    """Read the collector's explicit closure without importing ML dependencies."""
    root = Path(root)
    tree = ast.parse((root / "src/benchmark/deepswe/collection.py").read_text())
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "IMPLEMENTATION_PATHS" for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError("Cannot identify the collector's source closure")
    required = ast.literal_eval(assignments[0].value)
    if not isinstance(required, (tuple, list)) or any(not isinstance(name, str) for name in required):
        raise ValueError("Collector source closure must be an explicit sequence of relative paths")
    paths = sorted(set(required) | set(EXTRA_PATHS))
    for name in paths:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("Bundle paths must be portable repository-relative paths")
        if any((root / Path(*path.parts[:index])).is_symlink() for index in range(1, len(path.parts) + 1)):
            raise ValueError(f"Refusing a symlink in the source bundle: {name}")
        if not (root / path).is_file():
            raise FileNotFoundError(f"Required bundle source is missing: {name}")
    return paths


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _archive(files, manifest):
    target = io.BytesIO()
    # Fixed gzip and tar headers remove paths, timestamps and user identities.
    with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, content in sorted({**files, "bundle_manifest.json": manifest}.items()):
                entry = tarfile.TarInfo(f"{PREFIX}/{name}")
                entry.size = len(content)
                entry.mode = 0o755 if name.endswith(".sh") else 0o644
                entry.mtime, entry.uid, entry.gid = 0, 0, 0
                entry.uname = entry.gname = ""
                archive.addfile(entry, io.BytesIO(content))
    return target.getvalue()


def build_bundle(output, *, root=ROOT):
    """Write a new archive and identical embedded/sidecar input manifests."""
    root, output = Path(root), Path(output)
    sidecar = output.with_name(output.name + ".manifest.json")
    files = {name: (root / name).read_bytes() for name in bundle_paths(root)}
    manifest = {"schema_version": 1, "benchmark": "deepswe", "archive_prefix": PREFIX,
                "files": {name: {"sha256": _sha(content), "bytes": len(content)} for name, content in files.items()}}
    manifest_bytes = _canonical(manifest) + b"\n"
    content = _archive(files, manifest_bytes)
    # Exclusive creation protects both ordinary files and dangling symlinks.
    created = []
    try:
        for path, data in ((output, content), (sidecar, manifest_bytes)):
            with path.open("xb") as stream:
                stat = os.fstat(stream.fileno())
                created.append((path, stat.st_dev, stat.st_ino))
                stream.write(data)
    except BaseException:
        for path, device, inode in reversed(created):
            try:
                stat = path.lstat()
                if (stat.st_dev, stat.st_ino) == (device, inode):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise
    return {"archive": str(output), "archive_sha256": _sha(content), "manifest": str(sidecar),
            "manifest_sha256": _sha(manifest_bytes), "source_files": len(files)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--output", type=Path, help="New .tar.gz archive; writes an adjacent .manifest.json")
    choice.add_argument("--list", action="store_true", help="Print the exact allowlist without creating files")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(bundle_paths()))
        return
    print(json.dumps(build_bundle(args.output), indent=2))


if __name__ == "__main__":
    main()
