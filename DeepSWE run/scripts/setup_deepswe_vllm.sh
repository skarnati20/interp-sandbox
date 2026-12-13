#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=python3.12
VENV_DIR="$REPO_ROOT/.venv-deepswe-vllm"
CHECK_ONLY=0

usage() {
    echo "Usage: $0 [--python PYTHON3.12] [--venv PATH] [--check-only]"
    echo "Set up isolated vLLM and CUDA compiler environments and compile a small kernel."
    echo "Run on Linux x86-64. The check uses CPU compilation and loads no model."
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --python|--venv)
            [[ $# -ge 2 ]] || { usage >&2; exit 2; }
            case "$1" in
                --python) PYTHON_BIN="$2" ;;
                --venv) VENV_DIR="$2" ;;
            esac
            shift 2 ;;
        --check-only) CHECK_ONLY=1; shift ;;
        --help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
"$PYTHON_BIN" - <<'PY'
import platform, sys
if sys.version_info[:2] != (3, 12) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("Use Linux x86-64 with Python 3.12 for the pinned vLLM runtime")
PY
VENV_DIR="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).absolute())' "$VENV_DIR")"
TOOLCHAIN_DIR="$VENV_DIR-toolchain"
if [[ "$CHECK_ONLY" -eq 0 ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    "$PYTHON_BIN" -m venv "$TOOLCHAIN_DIR"
    "$VENV_DIR/bin/python" -m pip install --require-hashes --only-binary=:all: -r "$REPO_ROOT/requirements-deepswe-vllm.txt"
    "$TOOLCHAIN_DIR/bin/python" -m pip install --require-hashes --only-binary=:all: -r "$REPO_ROOT/requirements-deepswe-vllm-toolchain.txt"
fi
"$VENV_DIR/bin/python" -m pip check
"$TOOLCHAIN_DIR/bin/python" -m pip check
"$VENV_DIR/bin/python" - "$VENV_DIR" "$TOOLCHAIN_DIR" <<'PY'
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

runtime, toolchain = map(Path, sys.argv[1:])
if sys.prefix == sys.base_prefix:
    raise SystemExit("vLLM setup requires a separate virtual environment")
for name, expected in (("vllm", "0.23.0"), ("torch", "2.11.0"), ("transformers", "4.57.6"),
                       ("flashinfer-python", "0.6.12")):
    if metadata.version(name) != expected:
        raise SystemExit(f"Unexpected {name} version")
sdk = toolchain / "lib/python3.12/site-packages/nvidia/cu13"
for link, target in ((sdk / "lib64", sdk / "lib"), (sdk / "lib/libcudart.so", sdk / "lib/libcudart.so.13")):
    if not target.exists():
        raise SystemExit(f"Missing CUDA runtime library directory or file at {target}")
    if link.is_symlink() or link.exists():
        if link.resolve() != target.resolve():
            raise SystemExit(f"Unexpected existing CUDA linker path at {link}")
    else:
        link.symlink_to(os.path.relpath(target, link.parent))
flashinfer = metadata.distribution("flashinfer-python")
cccl = Path(flashinfer.locate_file("flashinfer/data/cccl/libcudacxx/include"))
environment = {**os.environ, "CUDA_HOME": str(sdk),
               "PATH": os.pathsep.join((str(toolchain / "bin"), str(sdk / "bin"), os.environ["PATH"]))}
with tempfile.TemporaryDirectory(prefix="deepswe-cuda-check-", dir=runtime) as temporary:
    folder = Path(temporary)
    source = folder / "check.cu"
    source.write_text("#include <cuda_runtime.h>\n#include <cuda/std/type_traits>\n"
                      "__global__ void check(int *p) { p[threadIdx.x] = threadIdx.x; }\n")
    subprocess.run([str(sdk / "bin/nvcc"), "-arch=sm_90a", "-Xcompiler=-fPIC", "-shared",
                    "-I" + str(cccl), str(source), "-L" + str(sdk / "lib64"), "-lcudart",
                    "-o", str(folder / "check.so")], env=environment, check=True, timeout=120)
wrapper = runtime / "vllm-python"
wrapper.write_text("#!/usr/bin/env bash\nset -euo pipefail\n"
                   f"export CUDA_HOME={shlex.quote(str(sdk))}\n"
                   f"export PATH={shlex.quote(str(toolchain / 'bin') + os.pathsep + str(sdk / 'bin'))}:\"$PATH\"\n"
                   'export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
                   f"exec {shlex.quote(str(runtime / 'bin/python'))} \"$@\"\n")
wrapper.chmod(0o700)
compiler = subprocess.check_output([str(sdk / "bin/nvcc"), "--version"], text=True)
toolchain_packages = json.loads(subprocess.check_output(
    [str(toolchain / "bin/python"), "-c",
     "import importlib.metadata as m,json; print(json.dumps(sorted((d.metadata['Name'],d.version) for d in m.distributions())))"],
    text=True))
report = {"status": "passed", "cuda_compile_and_link": "passed", "gpu_execution": "pending",
          "compiler": compiler, "wrapper": str(wrapper),
          "toolchain_packages": toolchain_packages,
          "packages": sorted((item.metadata["Name"], item.version) for item in metadata.distributions())}
(runtime / "runtime_preflight.json").write_text(json.dumps(report, indent=2) + "\n")
print(f"vLLM runtime ready at {wrapper}")
print("CPU compiler/linker check passed. GPU serving still requires the saved-prompt smoke.")
PY
