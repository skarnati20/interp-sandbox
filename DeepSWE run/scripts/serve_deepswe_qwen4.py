"""Print the one-GPU Qwen4 command, or explicitly serve inside its pinned RunPod image."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.common import atomic_json
from src.benchmark.deepswe.inference import validate_settings
from src.benchmark.deepswe.qwen4 import ROOT, release, verify_snapshot


def command(settings, snapshot, port):
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(snapshot),
            "--tokenizer", str(snapshot), "--served-model-name", settings["model"],
            "--trust-remote-code", "--host", "127.0.0.1", "--port", str(port),
            "--tensor-parallel-size", "1", "--max-num-seqs", "1", "--max-num-batched-tokens", "4096",
            "--limit-mm-per-prompt", '{"image":0,"video":0}',
            "--max-model-len", str(settings["expected_context_limit"]), "--quantization", "fp8",
            "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16",
            "--attention-config.indexer_kv_dtype", "bf16", "--generation-config", "vllm",
            "--engram-config", '{"cpu_offload":false}', "--enable-prefix-caching",
            "--enable-prompt-tokens-details", "--enable-scale-out", "--disable-flashinfer-autotune",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection_config", type=Path,
                        default=ROOT / "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18002)
    parser.add_argument("--serve", action="store_true", help="Requires an explicitly identified existing RunPod")
    parser.add_argument("--expected_runpod_pod_id")
    args = parser.parse_args(argv)
    settings = validate_settings(json.loads(args.collection_config.read_text())["model"])
    if not 0 < args.port < 65536:
        parser.error("Invalid port")
    launch = command(settings, args.snapshot.absolute(), args.port)
    if not args.serve:
        print(shlex.join(launch))
        return 0
    pinned = release()
    if (not args.expected_runpod_pod_id or os.environ.get("RUNPOD_POD_ID") != args.expected_runpod_pod_id
            or os.environ.get("VLLM_BUILD_COMMIT") != pinned["vllm_build_commit"]):
        raise ValueError("Serve only on the explicitly identified pod using the digest-pinned Qwen4 image")
    import torch
    if (torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name(0)
            or torch.cuda.get_device_capability()[0] < 9):
        raise ValueError("This capacity profile requires exactly one visible H200")
    if len(os.environ.get(settings["api_key_env"], "")) < 16:
        raise ValueError("Set the private model API key before serving")
    verify_snapshot(args.snapshot, weights=True)
    manifest = {"model": pinned["model"], "model_revision": pinned["revision"],
                "vllm_image": pinned["vllm_image"], "vllm_build_commit": pinned["vllm_build_commit"],
                "vllm_version": importlib.metadata.version("vllm"), "weights_verified": True,
                "quantization": "fp8", "kv_cache_dtype": "bfloat16", "tokenizer_mode": "qwen4",
                "context_limit": settings["expected_context_limit"], "cpu_offload": False}
    atomic_json(Path(settings["runtime_manifest"]), manifest)
    os.environ.update(VLLM_API_KEY=os.environ[settings["api_key_env"]], VLLM_USE_RUST_FRONTEND="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.execv(sys.executable, launch)


if __name__ == "__main__":
    raise SystemExit(main())
