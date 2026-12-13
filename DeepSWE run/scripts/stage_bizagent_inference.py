"""Stage pinned Linux/Python 3.12 inference packages without installing or using a GPU.

Downloads PyPI artifacts and one hash-pinned official CUDA convolution wheel,
checks their hashes and dependency closure, and retains a manifest. Actual
accelerated execution must still be checked on CUDA.
"""
import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
CONVOLUTION_WHEEL = {
    # Upstream's download name has a local build suffix, but its METADATA
    # Version is 1.7.0. Pip rejects that mismatch; rename unchanged bytes.
    "filename": "causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl",
    "upstream_filename": "causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    "url": "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    "digests": {"sha256": "a1fcd5d022b67ddfc9e1c291f890004c1c081a03d66b532f6eebe31219168e0e"},
}
PLATFORMS = [f"manylinux_2_{minor}_x86_64" for minor in range(28, 4, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
TAGS = set(cpython_tags((3, 12), abis=["cp312"], platforms=PLATFORMS)) | set(compatible_tags((3, 12), interpreter="cp312", platforms=PLATFORMS))


def _fetch(url):
    if not url.startswith(("https://pypi.org/pypi/", "https://files.pythonhosted.org/")) and url != CONVOLUTION_WHEEL["url"]:
        raise ValueError("Only official PyPI artifacts and the pinned upstream convolution wheel are accepted")
    with urlopen(url, timeout=60) as response:
        data = response.read(256 * 1024 * 1024 + 1)
    if len(data) > 256 * 1024 * 1024:
        raise ValueError("Unexpectedly large package artifact")
    return data


def choose_artifact(metadata):
    candidates = []
    for item in metadata["urls"]:
        if item.get("yanked"):
            continue
        if item.get("requires_python") and "3.12.13" not in SpecifierSet(item["requires_python"]):
            continue
        acceptable = item["packagetype"] == "bdist_wheel" and bool(parse_wheel_filename(item["filename"])[3] & TAGS)
        if acceptable:
            candidates.append(item)
    if not candidates:
        raise ValueError("No pinned artifact supports Linux x86_64 / CPython 3.12")
    return sorted(candidates, key=lambda item: item["filename"])[0]


def check_closure(requirements, pins):
    environment = {**default_environment(), "python_version": "3.12", "python_full_version": "3.12.13",
                   "sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix", "extra": ""}
    external = set()
    for text in requirements:
        requirement = Requirement(text)
        if requirement.marker and not any(requirement.marker.evaluate({**environment, "extra": extra}) for extra in ("", "cuda")):
            continue
        name = canonicalize_name(requirement.name)
        if name == "triton":
            external.add(str(requirement))
            continue
        version = "2.8.0" if name == "torch" else pins.get(name)
        if version is None or version not in requirement.specifier:
            raise ValueError(f"Pinned inference dependency closure is unsatisfied: {requirement}")
        if name == "torch":
            external.add(str(requirement))
    return sorted(external)


def wheel_requirements(path):
    """Match pip's filename/metadata identity checks before a paid deployment."""
    name, version, _, _ = parse_wheel_filename(path.name)
    with zipfile.ZipFile(path) as wheel:
        files = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        if len(files) != 1:
            raise ValueError("Wheel must contain one package metadata file")
        package = BytesParser().parsebytes(wheel.read(files[0]))
    if canonicalize_name(package["Name"]) != name or Version(package["Version"]) != version:
        raise ValueError("Wheel filename and internal package version differ")
    if package.get("Requires-Python") and "3.12.13" not in SpecifierSet(package["Requires-Python"]):
        raise ValueError("Staged wheel does not support Python 3.12")
    return package.get_all("Requires-Dist", [])


def verify_wheelhouse(output):
    output = Path(output)
    report = json.loads((output / "dependency-preflight.json").read_text())
    if report.get("status") != "passed_artifact_checks_cuda_pending" or not report.get("packages"):
        raise ValueError("Wheelhouse does not have a passing artifact manifest")
    expected = {}
    requirements = ["requirements-bizagent-inference.txt", "requirements-bizagent-inference-accelerated.txt"]
    if report.get("deepswe_replay"):
        requirements.append("requirements-deepswe-replay.txt")
    for name in requirements:
        expected.update({canonicalize_name(package): version for package, version in
                         re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", (ROOT / name).read_text(), re.MULTILINE)})
    if {name: item["version"] for name, item in report["packages"].items()} != expected:
        raise ValueError("Staged package pins differ from the current inference requirements")
    dependencies = []
    for item in report["packages"].values():
        path = output / item["file"]
        if (Path(item["file"]).name != item["file"] or path.is_symlink()
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]):
            raise ValueError("Staged package artifact hash mismatch")
        if path.suffix == ".whl":
            dependencies.extend(wheel_requirements(path))
    if check_closure(dependencies, expected) != report["external_requirements"]:
        raise ValueError("Staged external CUDA requirements differ from the artifact manifest")
    convolution = report["packages"].get("causal-conv1d")
    if convolution and (convolution["file"] != CONVOLUTION_WHEEL["filename"]
                        or convolution["sha256"] != CONVOLUTION_WHEEL["digests"]["sha256"]):
        raise ValueError("Staged convolution must use the pinned provider-compatible upstream wheel")
    return report


def stage(output, *, root=ROOT, fetch=_fetch, deepswe_replay=False):
    output = Path(output)
    pins = {}
    requirements = ["requirements-bizagent-inference.txt", "requirements-bizagent-inference-accelerated.txt"]
    if deepswe_replay:
        requirements.append("requirements-deepswe-replay.txt")
    for name in requirements:
        for package, version in re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", (Path(root) / name).read_text(), re.MULTILINE):
            pins[canonicalize_name(package)] = version
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "target": "CPython 3.12 / Linux x86_64 / provider Torch 2.8.0+cu128",
              "cuda_execution_verified": False, "packages": {}, "external_requirements": []}
    if deepswe_replay:
        report["deepswe_replay"] = True
    try:
        dependencies = []
        for name, version in sorted(pins.items()):
            if name == "causal-conv1d":
                if version != "1.7.0":
                    raise ValueError("Update the upstream convolution wheel lock for this dependency version")
                item = CONVOLUTION_WHEEL
            else:
                metadata = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))
                item = choose_artifact(metadata)
            content = fetch(item["url"])
            sha256 = hashlib.sha256(content).hexdigest()
            if sha256 != item["digests"]["sha256"] or Path(item["filename"]).name != item["filename"]:
                raise ValueError(f"Invalid package artifact: {name}")
            path = output / item["filename"]
            with path.open("xb") as stream:
                stream.write(content)
            dependencies.extend(wheel_requirements(path))
            report["packages"][name] = {"version": version, "file": path.name, "sha256": sha256, "url": item["url"],
                                        "upstream_file": item.get("upstream_filename",path.name),
                                        "kind": "wheel"}
        report["external_requirements"] = check_closure(dependencies, pins)
        report["status"] = "passed_artifact_checks_cuda_pending"
        report["runtime_prerequisites"] = ["provider Torch 2.8.0+cu128 with CXX11 ABI enabled and Triton 3.4.0",
                                            "actual accelerated dispatch and a CUDA smoke test"]
        return report
    except BaseException as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        (output / "dependency-preflight.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output_dir", type=Path, help="New wheelhouse directory; never installs packages")
    action.add_argument("--verify", type=Path, help="Recheck an existing wheelhouse and its current pins without network")
    parser.add_argument("--deepswe-replay", action="store_true", help="Include pinned DeepSWE replay loader dependencies")
    args = parser.parse_args(argv)
    report = verify_wheelhouse(args.verify) if args.verify else stage(args.output_dir, deepswe_replay=args.deepswe_replay)
    if args.deepswe_replay and not report.get("deepswe_replay"):
        parser.error("This wheelhouse was staged without DeepSWE replay dependencies")
    print(f"{report['status']}: {len(report['packages'])} pinned artifacts verified at {args.verify or args.output_dir}")
    return report


if __name__ == "__main__":
    main()
