#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="python3.12"
VENV_DIR="${REPO_ROOT}/.venv-bizagent-inference"
REUSE_TORCH=0
ALLOW_CPU_TEST=0
CHECK_ONLY=0
WITH_COLLECTOR=0
WITH_DEEPSWE_REPLAY=0
ACCELERATED=0
WHEELHOUSE=""
UPSTREAM_DIR="${REPO_ROOT}/external/BizAgentBench"
DATA_DIR="${REPO_ROOT}/external/bizagentbench-data"

usage() {
    echo "Usage: $0 --reuse-torch [--python PYTHON] [--venv PATH] [--accelerated] [--wheelhouse PATH] [--with-deepswe-replay] [--with-collector] [--upstream_dir PATH] [--data_dir SNAPSHOT_ROOT] [--allow-cpu-test] [--check-only]"
    echo "Reuse the selected interpreter's PyTorch 2.8.0+cu128; install only pinned non-CUDA inference dependencies."
    echo "--allow-cpu-test permits CPU PyTorch 2.8.0 for local software checks only. No models or services are started."
    echo "--check-only checks the selected interpreter without creating an environment or installing packages."
    echo "--accelerated installs pinned local FLA/convolution kernels using the provider's existing Torch/Triton."
    echo "--with-collector adds pinned CPU/native dependencies and frozen benchmark code/data."
    echo "--with-deepswe-replay adds the replay loader dependencies and retains the inference Transformers version."
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --python|--venv|--upstream_dir|--data_dir|--wheelhouse)
            if [[ $# -lt 2 ]]; then usage >&2; exit 1; fi
            case "$1" in
                --python) PYTHON_BIN="$2" ;;
                --venv) VENV_DIR="$2" ;;
                --upstream_dir) UPSTREAM_DIR="$2" ;;
                --data_dir) DATA_DIR="$2" ;;
                --wheelhouse) WHEELHOUSE="$2" ;;
            esac
            shift 2
            ;;
        --reuse-torch) REUSE_TORCH=1; shift ;;
        --allow-cpu-test) ALLOW_CPU_TEST=1; shift ;;
        --check-only) CHECK_ONLY=1; shift ;;
        --with-collector) WITH_COLLECTOR=1; shift ;;
        --with-deepswe-replay) WITH_DEEPSWE_REPLAY=1; shift ;;
        --accelerated) ACCELERATED=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 1 ;;
    esac
done
if [[ "${REUSE_TORCH}" -ne 1 ]]; then
    echo "Specify --reuse-torch. This setup never installs or upgrades PyTorch/CUDA/NCCL." >&2
    exit 1
fi
PACKAGE_INDEX_ARGS=()
if [[ -n "${WHEELHOUSE}" ]]; then
    if [[ ! -d "${WHEELHOUSE}" ]]; then
        echo "The staged wheelhouse directory does not exist." >&2
        exit 1
    fi
    PACKAGE_INDEX_ARGS=(--no-index --find-links "${WHEELHOUSE}")
    VERIFY_REPLAY_ARGS=()
    if [[ "${WITH_DEEPSWE_REPLAY}" -eq 1 ]]; then VERIFY_REPLAY_ARGS=(--deepswe-replay); fi
    "${PYTHON_BIN}" -B "${REPO_ROOT}/scripts/stage_bizagent_inference.py" --verify "${WHEELHOUSE}" ${VERIFY_REPLAY_ARGS[@]+"${VERIFY_REPLAY_ARGS[@]}"}
fi
if [[ "${ACCELERATED}" -eq 1 && "${ALLOW_CPU_TEST}" -eq 1 ]]; then
    echo "Accelerated inference requires the CUDA runtime." >&2
    exit 1
fi

# Only inspect the installed package/build. Do not initialize a CUDA device.
TORCH_IDENTITY="$("${PYTHON_BIN}" - "${ALLOW_CPU_TEST}" <<'PY'
import json
from pathlib import Path
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit("Inference setup requires Python 3.12")
try:
    import torch
except ImportError as exc:
    raise SystemExit("The selected interpreter must already provide PyTorch 2.8.0; setup will not download it") from exc
version = torch.__version__
if version.split("+")[0] != "2.8.0":
    raise SystemExit(f"Expected preinstalled PyTorch 2.8.0; found {version}")
if sys.argv[1] != "1" and (version != "2.8.0+cu128" or torch.version.cuda != "12.8"):
    raise SystemExit("Production setup requires the RunPod image's existing torch 2.8.0+cu128 / CUDA 12.8 build")
if sys.argv[1] == "1" and torch.version.cuda is not None:
    raise SystemExit("--allow-cpu-test is reserved for a CPU-only PyTorch installation")
print(json.dumps({"version": version, "cuda_build": torch.version.cuda,
                  "path": str(Path(torch.__file__).resolve())}))
PY
)"

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    INFERENCE_PYTHON="${PYTHON_BIN}"
else
    VENV_DIR="$("${PYTHON_BIN}" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${VENV_DIR}")"
    if [[ ! -e "${VENV_DIR}" ]]; then
        "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
    fi
    INFERENCE_PYTHON="${VENV_DIR}/bin/python"
    # RunPod may itself expose torch through a virtual environment. A .pth
    # reference reuses that exact package tree without copying or changing it.
    "${INFERENCE_PYTHON}" - "${TORCH_IDENTITY}" <<'PY'
import json
from pathlib import Path
import sys
import sysconfig
if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
    raise SystemExit("Choose an isolated Python 3.12 virtual environment")
site = Path(sysconfig.get_path("purelib"))
provider = Path(json.loads(sys.argv[1])["path"]).parent.parent
(site / "bizagent_provider_torch.pth").write_text(str(provider) + "\n")
PY
    # Bash 3.2 (macOS) treats an empty array as unset under nounset.
    "${INFERENCE_PYTHON}" -m pip install ${PACKAGE_INDEX_ARGS[@]+"${PACKAGE_INDEX_ARGS[@]}"} --no-deps --only-binary=:all: -r "${REPO_ROOT}/requirements-bizagent-inference.txt"
    if [[ "${ACCELERATED}" -eq 1 ]]; then
        "${INFERENCE_PYTHON}" -c 'import triton; assert triton.__version__ == "3.4.0", "This accelerated profile requires the provider Triton 3.4.0"'
        if [[ -n "${WHEELHOUSE}" ]]; then
            "${INFERENCE_PYTHON}" -c 'import torch; assert torch._C._GLIBCXX_USE_CXX11_ABI, "The staged convolution wheel requires the provider CXX11 ABI"'
        fi
        kernel_packages=()
        while IFS= read -r requirement; do
            case "${requirement}" in
                ""|\#*) continue ;;
                causal-conv1d==*) convolution_package="${requirement}" ;;
                *) kernel_packages+=("${requirement}") ;;
            esac
        done < "${REPO_ROOT}/requirements-bizagent-inference-accelerated.txt"
        "${INFERENCE_PYTHON}" -m pip install ${PACKAGE_INDEX_ARGS[@]+"${PACKAGE_INDEX_ARGS[@]}"} --no-deps --only-binary=:all: "${kernel_packages[@]}"
        if [[ -n "${WHEELHOUSE}" ]]; then
            "${INFERENCE_PYTHON}" -m pip install "${PACKAGE_INDEX_ARGS[@]}" --no-deps --only-binary=:all: "${convolution_package}"
        else
            "${INFERENCE_PYTHON}" -m pip install --no-deps --no-build-isolation "${convolution_package}"
        fi
    fi
    if [[ "${WITH_DEEPSWE_REPLAY}" -eq 1 ]]; then
        "${INFERENCE_PYTHON}" -m pip install ${PACKAGE_INDEX_ARGS[@]+"${PACKAGE_INDEX_ARGS[@]}"} --no-deps --only-binary=:all: -r "${REPO_ROOT}/requirements-deepswe-replay.txt"
    fi
    if [[ "${WITH_COLLECTOR}" -eq 1 ]]; then
        "${INFERENCE_PYTHON}" -m pip install --no-deps --only-binary=:all: -r "${REPO_ROOT}/requirements-bizagent-collection.txt"
        UPSTREAM_DIR="$("${INFERENCE_PYTHON}" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${UPSTREAM_DIR}")"
        if [[ ! -e "${UPSTREAM_DIR}" ]]; then
            mkdir -p "$(dirname "${UPSTREAM_DIR}")"
            git clone --no-checkout https://github.com/ant-intl/BizAgentBench.git "${UPSTREAM_DIR}"
            git -C "${UPSTREAM_DIR}" checkout --detach 670ec25cd934ae8c18e18f5c8f91fdfa0bb571d4
        fi
        if [[ "$(git -C "${UPSTREAM_DIR}" rev-parse HEAD)" != "670ec25cd934ae8c18e18f5c8f91fdfa0bb571d4" ]]; then
            echo "Use a clean upstream checkout at the frozen BizAgentBench revision." >&2
            exit 1
        fi
        git -C "${UPSTREAM_DIR}" diff HEAD --quiet --
        "${INFERENCE_PYTHON}" -m pip install --no-deps -e "${UPSTREAM_DIR}/third_party/tau2-bench"
        "${INFERENCE_PYTHON}" - "${DATA_DIR}" <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import sys
snapshot_download(repo_id="ant-intl/BizAgentBench", repo_type="dataset",
                  revision="89c01eb4f3f144c793eba357bcc1578ec21763b6",
                  local_dir=str(Path(sys.argv[1]).resolve()))
PY
    fi
fi

"${INFERENCE_PYTHON}" - "${REPO_ROOT}" "${TORCH_IDENTITY}" "${WITH_COLLECTOR}" "${UPSTREAM_DIR}" "${DATA_DIR}" "${ACCELERATED}" "${WITH_DEEPSWE_REPLAY}" <<'PY'
import importlib.metadata
import json
from pathlib import Path
import sys
import torch
from packaging.version import Version

root = Path(sys.argv[1])
expected_torch = json.loads(sys.argv[2])
observed_torch = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                  "path": str(Path(torch.__file__).resolve())}
if observed_torch != expected_torch:
    raise SystemExit("The inference environment changed the provider's PyTorch identity")
pins = {}
requirements = [root / "requirements-bizagent-inference.txt"]
if sys.argv[3] == "1":
    requirements.append(root / "requirements-bizagent-collection.txt")
if sys.argv[6] == "1":
    requirements.append(root / "requirements-bizagent-inference-accelerated.txt")
if sys.argv[7] == "1":
    requirements.append(root / "requirements-deepswe-replay.txt")
for requirements_path in requirements:
    for line in requirements_path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, version = line.split("==")
            pins[name] = version
            observed = importlib.metadata.version(name)
            allowed = {version}
            if name == "causal-conv1d" and version == "1.7.0":
                allowed.add("1.7.0+cu12torch2.8cxx11abitrue")
                observed = str(Version(observed))
            if observed not in allowed:
                raise SystemExit(f"Dependency pin mismatch: {name} must be {version}")
# Import definitions only: no tokenizer/model download, random model, or GPU work.
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
import accelerate
sys.path.insert(0, str(root))
from src.bizagent_inference import InferenceEngine, create_server
if sys.argv[7] == "1":
    from src.benchmark.deepswe.token_replay import replay_collection
if sys.argv[6] == "1":
    if importlib.metadata.version("triton") != "3.4.0":
        raise SystemExit("This accelerated profile requires the provider Triton 3.4.0")
    kernels = InferenceEngine._hybrid_kernel_identity_for("qwen3_5", Qwen3_5ForConditionalGeneration.__module__)
    if kernels.get("hybrid_kernel_backend") != "optional-accelerated":
        raise SystemExit("One or more accelerated kernels fell back to the reference implementation")
    print("Verified local accelerated dispatch:", kernels)
if sys.argv[3] == "1":
    if importlib.metadata.version("tau2") != "1.0.1":
        raise SystemExit("The frozen vendored tau2 package must be installed")
    upstream, data = Path(sys.argv[4]).resolve(), Path(sys.argv[5]).resolve() / "payment" / "data"
    from src.benchmark.bizagentbench.collection import asset_identity
    from src.benchmark.bizagentbench.runtime import _load_official
    print("Verified exact benchmark assets:", asset_identity(upstream, data))
    sys.path[:0] = [str(upstream), str(upstream / "third_party" / "tau2-bench" / "src")]
    _load_official(upstream)  # Import the native scheduler; do not execute a task.
print(json.dumps({"pytorch_reused": observed_torch, "inference_packages": pins,
                  "validation": "imports only; CUDA/model execution not tested"}, indent=2))
PY

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    echo "Activate with: source ${VENV_DIR}/bin/activate"
fi
echo "No model weights, model inference, CUDA tests, model requests, or cloud resources were started."
