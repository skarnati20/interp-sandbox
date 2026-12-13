#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=python3.12
VENV_DIR="$REPO_ROOT/.venv-deepswe-qwen4-replay"
CHECK_ONLY=0
ALLOW_CPU=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --venv) VENV_DIR="$2"; shift 2 ;;
        --check-only) CHECK_ONLY=1; shift ;;
        --allow-cpu-test) ALLOW_CPU=1; shift ;;
        *) echo "Usage: $0 [--python PYTHON3.12] [--venv PATH] [--check-only] [--allow-cpu-test]" >&2; exit 2 ;;
    esac
done
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12 for the replay profile"'
if [[ "$(uname -s)" == Linux && "$(uname -m)" != x86_64 ]]; then
    echo "The pinned Linux replay closure targets x86-64 H200 hosts." >&2
    exit 1
fi
if [[ "$CHECK_ONLY" -eq 0 ]]; then
    if [[ -e "$VENV_DIR" ]]; then
        echo "Choose a fresh Qwen4 environment; existing benchmark environments are not modified." >&2
        exit 1
    fi
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    if [[ "$(uname -s)" == Linux ]]; then
        "$VENV_DIR/bin/python" -m pip install --require-hashes --only-binary=:all: \
          -r "$REPO_ROOT/requirements-deepswe-qwen4-replay-linux.txt"
    else
        "$VENV_DIR/bin/python" -m pip install --only-binary=:all: -r "$REPO_ROOT/requirements-deepswe-qwen4-replay.txt"
    fi
fi
"$VENV_DIR/bin/python" - "$REPO_ROOT" "$ALLOW_CPU" <<'PY'
import importlib.metadata as m
import json
from pathlib import Path
import sys
import torch
from transformers import Qwen4MoeForConditionalGeneration
if sys.version_info[:2] != (3, 12):
    raise SystemExit("The separate replay profile requires Python 3.12")
for line in (Path(sys.argv[1]) / "requirements-deepswe-qwen4-replay.txt").read_text().splitlines():
    if not line or line.startswith("#"):
        continue
    name, version = line.split("==")
    if m.version(name) != version:
        raise SystemExit(f"Unexpected {name} version: {m.version(name)} != {version}")
if sys.argv[2] != "1" and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9):
    raise SystemExit("Production FP8 replay requires a Hopper-or-newer CUDA GPU; CPU is test-only")
print(json.dumps({"status": "packages_verified", "torch": torch.__version__,
                  "transformers": m.version("transformers"), "gpu_fp8_execution": "pending",
                  "models_loaded": False}))
PY
