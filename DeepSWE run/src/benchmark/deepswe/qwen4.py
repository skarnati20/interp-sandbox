"""Pinned Qwen4 FP8 protocol shared by collection, staging and replay."""
from __future__ import annotations

import json
from pathlib import Path

from .common import digest, file_digest

ROOT = Path(__file__).resolve().parents[3]
RELEASE_PATH = ROOT / "configs/deepswe/qwen4.fp8.release.json"
PROFILE = "qwen4_fp8"
REPRESENTATION = "decoder-block-output-concatenated-residual-streams-v1"
TEMPLATE = {"reasoning_effort": "high", "preserve_thinking": True}


def release():
    return json.loads(RELEASE_PATH.read_text())


def cached_snapshot(repo_id, revision, files, *, cache_dir=None):
    from huggingface_hub import snapshot_download
    # New Hub releases check snapshot completeness against the requested file
    # set. Staging deliberately excludes unrelated backends and documentation.
    return snapshot_download(repo_id, revision=revision, allow_patterns=list(files),
                             local_files_only=True, cache_dir=cache_dir)


def is_qwen4(settings):
    return settings.get("profile") == PROFILE


def validate_profile(settings):
    pinned = release()
    expected = {"model": pinned["model"], "model_revision": pinned["revision"],
                "quantization": "fp8", "tokenizer_mode": "qwen4",
                "completion_budget": "remaining_context", "vllm_version": "container-pinned",
                "vllm_image": pinned["vllm_image"], "kv_cache_dtype": "bfloat16",
                "stop_token_ids": [248046, 248044], "top_k": 20,
                "chat_template_kwargs": TEMPLATE}
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Qwen4 requires its pinned official FP8 checkpoint, reference tokenizer and runtime profile")
    if not isinstance(settings.get("runtime_manifest"), str) or not settings["runtime_manifest"]:
        raise ValueError("Qwen4 collection requires the pinned launcher's runtime manifest")
    context = settings.get("expected_context_limit")
    if (type(context) is not int or not 1 < context <= pinned["context_limit"]
            or settings.get("max_tokens") != context - 1):
        raise ValueError("Qwen4 must use an explicit supported context with the remaining-context completion policy")


def profile_identity(settings):
    pinned = release()
    return {"profile": PROFILE, "quantization": "fp8", "tokenizer_mode": "qwen4",
            "tokenizer_source_sha256": digest({name: value for name, value in pinned["files"].items()
                                               if name != "config.json"}),
            "checkpoint_manifest_sha256": digest(pinned["weights"]),
            "fp8_kernel_sha256": digest(pinned["fp8_kernel"]),
            "vllm_image": pinned["vllm_image"], "kv_cache_dtype": settings["kv_cache_dtype"],
            "completion_budget": settings["completion_budget"]}


def runtime_identity(settings):
    manifest = json.loads(Path(settings["runtime_manifest"]).read_text())
    pinned = release()
    expected = {"vllm_image": pinned["vllm_image"], "vllm_build_commit": pinned["vllm_build_commit"],
                "model": pinned["model"], "model_revision": pinned["revision"], "quantization": "fp8",
                "kv_cache_dtype": "bfloat16", "tokenizer_mode": "qwen4", "weights_verified": True,
                "context_limit": settings["expected_context_limit"], "cpu_offload": False}
    if (any(manifest.get(key) != value for key, value in expected.items())
            or not isinstance(manifest.get("vllm_version"), str) or not manifest["vllm_version"]):
        raise ValueError("Qwen4 runtime manifest does not identify the pinned FP8 generation runtime")
    return manifest


def verify_snapshot(snapshot, *, weights=False):
    """Validate official bytes before executing tokenizer code or loading weights."""
    snapshot, pinned = Path(snapshot).absolute(), release()
    expected = ("models--" + pinned["model"].replace("/", "--"), "snapshots", pinned["revision"])
    if snapshot.parts[-3:] != expected:
        raise ValueError("Qwen4 requires the immutable official FP8 Hub snapshot")
    files = {**pinned["files"], **(pinned["weights"] if weights else {})}
    for name, expected_hash in files.items():
        path = snapshot / name
        if not path.is_file() or file_digest(path) != expected_hash["sha256"]:
            raise ValueError(f"Qwen4 snapshot file is missing or changed: {name}")
        if path.stat().st_size != expected_hash["bytes"]:
            raise ValueError(f"Qwen4 snapshot file size changed: {name}")
    return snapshot


def verify_kernel_snapshot(snapshot):
    snapshot, pinned = Path(snapshot), release()["fp8_kernel"]
    if snapshot.name != pinned["revision"]:
        raise ValueError("Use the pinned FP8 replay kernel snapshot")
    for name, expected in pinned["files"].items():
        file = snapshot / name
        if not file.is_file() or file_digest(file) != expected["sha256"] or file.stat().st_size != expected["bytes"]:
            raise ValueError(f"FP8 replay kernel file is missing or changed: {name}")
    metadata = json.loads((snapshot / "build/torch-cuda/metadata.json").read_text())
    if metadata.get("python-depends") or metadata.get("kernel-depends"):
        raise ValueError("The pinned FP8 kernel must not fetch additional code")
    return snapshot


def load_tokenizer(snapshot):
    import importlib.util
    import sys
    from types import ModuleType

    snapshot = verify_snapshot(snapshot)
    # Only these exact, hash-verified upstream files may execute. No Jinja
    # compatibility tokenizer or decode/re-encode round trip is admitted.
    # Import the verified class directly: AutoTokenizer's static import scan
    # incorrectly makes the optional init_xgrammar() dependency mandatory on CPU.
    package = "_deepswe_qwen4_" + release()["revision"]
    if package not in sys.modules:
        namespace = ModuleType(package)
        namespace.__path__ = [str(snapshot)]
        sys.modules[package] = namespace
    name = package + ".tokenization_qwen4"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, snapshot / "tokenization_qwen4.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name].Qwen4Tokenizer.from_pretrained(str(snapshot), local_files_only=True)


def validate_replay_config(config, model):
    validate_profile(model)
    pinned = release()
    expected = {"model": pinned["model"], "model_revision": pinned["revision"],
                "tokenizer": pinned["model"], "tokenizer_revision": pinned["revision"],
                "quantization": "fp8", "profile": PROFILE, "layer_ids": [32], "anchors": ["pre_gen"],
                "representation": REPRESENTATION, "context_limit": model["expected_context_limit"]}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Qwen4 replay must match the official FP8 rollout checkpoint and raw residual representation")


def load_replay_engine(config, artifact_dir):
    if is_qwen4(config):
        from src.bizagent_inference.qwen4 import Qwen4ReplayEngine
        return Qwen4ReplayEngine.from_config(config, artifact_dir)
    from src.bizagent_inference import InferenceEngine
    return InferenceEngine.from_config(config, artifact_dir)
