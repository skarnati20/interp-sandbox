#!/usr/bin/env bash
# Isolated CPU orchestration. Does not start Docker, inference or cloud jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=python3.12
VENV="$ROOT/.venv-deepswe"
SOURCES="$ROOT/external/deepswe"
ML_PYTHON=
while (($#)); do
  case "$1" in
    --python) PYTHON="$2"; shift 2 ;;
    --venv) VENV="$2"; shift 2 ;;
    --sources_dir) SOURCES="$2"; shift 2 ;;
    --ml_python) ML_PYTHON="$2"; shift 2 ;;
    --help) echo 'Usage: setup_deepswe.sh [--python python3.12] [--venv PATH] [--sources_dir PATH] [--ml_python EXISTING_TORCH_PYTHON]'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
command -v uv >/dev/null || { echo 'Install uv before running this setup.' >&2; exit 2; }
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), "DeepSWE setup requires Python3.12"'
mkdir -p "$SOURCES"
checkout() {
  local repository="$1" revision="$2" destination="$3"
  if [[ ! -d "$destination/.git" ]]; then
    [[ ! -e "$destination" ]] || { echo "Refusing to replace $destination" >&2; exit 2; }
    git clone --filter=blob:none --no-checkout "$repository" "$destination"
    git -C "$destination" fetch --depth 1 origin "$revision"
    git -C "$destination" checkout --detach "$revision"
  fi
  [[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]] || { echo "Incorrect source revision: $destination" >&2; exit 2; }
  git -C "$destination" diff --exit-code HEAD --
}
checkout https://github.com/datacurve-ai/deep-swe 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea "$SOURCES/deep-swe"
checkout https://github.com/datacurve-ai/pier b26211ed2bbee6d145f6b8c5b80e39f18b296f08 "$SOURCES/pier"
checkout https://github.com/SWE-agent/mini-swe-agent 04d809ceab9df28f9adaed044884180159172930 "$SOURCES/mini-swe-agent"
uv venv --allow-existing --python "$PYTHON" "$VENV"
uv pip install --python "$VENV/bin/python" --require-hashes -r "$ROOT/requirements-deepswe-runtime.txt"
uv pip install --python "$VENV/bin/python" --no-deps --no-build-isolation -e "$SOURCES/pier" -e "$SOURCES/mini-swe-agent"
if [[ -n "$ML_PYTHON" ]]; then
  [[ -f "$ROOT/requirements-deepswe-probe.txt" ]] || { echo 'Missing pinned CPU probe dependencies.' >&2; exit 2; }
  uv pip install --python "$VENV/bin/python" --require-hashes --no-deps -r "$ROOT/requirements-deepswe-probe.txt"
  "$VENV/bin/python" - "$ML_PYTHON" <<'PY'
import importlib.metadata, json, pathlib, subprocess, sys, sysconfig
provider = subprocess.check_output([sys.argv[1], "-c", '''import importlib.metadata, json, pathlib, torch
import sys, sysconfig
root = pathlib.Path(torch.__file__).resolve().parent.parent
dist = importlib.metadata.distribution("torch")
info = next(path for path in dist.files if str(path).endswith(".dist-info/METADATA"))
print(json.dumps({"root": str(root), "version": torch.__version__, "metadata": str(pathlib.Path(dist.locate_file(info)).parent), "python_abi": sysconfig.get_config_var("SOABI"), "python": list(sys.version_info[:2]), "platform": sysconfig.get_platform()}))'''], text=True)
info = json.loads(provider)
if (info["python"] != [3, 12] or info["python"] != list(sys.version_info[:2])
    or info["python_abi"] != sysconfig.get_config_var("SOABI") or info["platform"] != sysconfig.get_platform()):
 raise SystemExit("The Torch provider and DeepSWE environment must share the Python3.12 ABI")
target = pathlib.Path(sys.prefix) / "torch-provider"
target.mkdir(exist_ok=True)
for name in ("torch", "functorch", "torchgen"):
 source = pathlib.Path(info["root"]) / name
 link = target / name
 if not source.exists():
  continue
 if link.exists() or link.is_symlink():
  if link.resolve() != source.resolve():
   raise SystemExit("Refusing to change an existing Torch provider")
 else:
  link.symlink_to(source, target_is_directory=True)
metadata = pathlib.Path(info["metadata"])
link = target / metadata.name
if not link.exists():
 link.symlink_to(metadata, target_is_directory=True)
(pathlib.Path(sysconfig.get_paths()["purelib"]) / "deepswe-torch-provider.pth").write_text(str(target) + "\n")
(target / "provider.json").write_text(json.dumps(info, indent=2) + "\n")
PY
fi
cd "$ROOT"
"$VENV/bin/python" - "$SOURCES" <<'PY'
from pathlib import Path
import sys
from src.benchmark.deepswe.runtime import _sources
root = Path(sys.argv[1])
_sources(root / "deep-swe", root / "pier", root / "mini-swe-agent")
print("Pinned DeepSWE/Pier/mini-swe-agent CPU runtime verified. Docker and inference were not started.")
PY
if [[ -n "$ML_PYTHON" ]]; then
  "$VENV/bin/python" - <<'PY'
import importlib.metadata
import torch
from src import store
from src.benchmark.deepswe import forecast
for name, version in (("transformers", "5.8.0"), ("huggingface-hub", "1.12.0"), ("tokenizers", "0.22.2")):
 assert importlib.metadata.version(name) == version, f"Incorrect isolated CPU dependency: {name}"
print(f"CPU store/forecast imports verified with reused Torch {torch.__version__}; no model loaded.")
PY
  uv pip check --python "$VENV/bin/python"
fi
