"""Resolve selected DeepSWE images once, before any acting or grading begins."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid

from .common import digest, file_digest, verify_source
from .plans import catalog_digest, load_catalog, plan_digest, selected_tasks

PLATFORM = "linux/amd64"
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_REPO_DIGEST = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
_HIDDEN_FILES = ("test.sh", "test.patch", "grader.py", "config.json")


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _docker(arguments, runner, *, timeout=60, check=True):
    return runner(["docker", *arguments], capture_output=True, text=True, check=check, timeout=timeout)


def _inspect(reference, runner, *, expected_id=None):
    rows = json.loads(_docker(["image", "inspect", reference], runner).stdout)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError(f"Docker inspection must identify exactly one image: {reference}")
    image = rows[0]
    if (not _matches(_IMAGE_ID, image.get("Id")) or image.get("Os") != "linux"
            or image.get("Architecture") != "amd64" or expected_id is not None and image["Id"] != expected_id):
        raise ValueError(f"Docker image ID/platform differs from the linux/amd64 lock: {reference}")
    return image


def _repository(reference):
    reference = reference.split("@", 1)[0]
    return reference[:reference.rfind(":")] if reference.rfind(":") > reference.rfind("/") else reference


def _agent_digest(declared, image):
    candidates = sorted({value for value in image.get("RepoDigests") or []
                         if isinstance(value, str) and _REPO_DIGEST.fullmatch(value)
                         and value.split("@", 1)[0] == _repository(declared)})
    if not candidates:
        raise ValueError(f"No immutable repository digest is cached for {declared}; explicitly use --pull to populate it")
    return candidates[0]


def _verifier_definition(task, directory):
    observed = {name: file_digest(directory / name) for name in task["task_files"]}
    if observed != task["task_files"] or digest(observed) != task["task_sha256"]:
        raise ValueError(f"Frozen task files changed: {task['task_id']}")
    text = (directory / "tests" / "Dockerfile").read_text()
    if re.search(r"^\s*#\s*(syntax|escape)\s*=", text, re.I | re.M):
        raise ValueError("Verifier Dockerfile parser/frontend overrides are unsupported")
    instructions = [shlex.split(line.strip()) for line in text.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
    if len(instructions) != 6 or instructions[0] != ["FROM", task["agent_image"]]:
        raise ValueError("Verifier must start from the exact declared acting image")
    copies = []
    for instruction in instructions[1:]:
        if len(instruction) == 3 and instruction[0] == "COPY" and instruction[1] in _HIDDEN_FILES and instruction[2] == "/tests/" + instruction[1]:
            copies.append(instruction[1])
        elif instruction == ["RUN", "chmod", "+x", "/tests/test.sh"] and instruction == instructions[-1]:
            continue
        else:
            raise ValueError("Unexpected verifier Dockerfile instruction; refusing a floating or modified build")
    if sorted(copies) != sorted(_HIDDEN_FILES) or instructions[-1] != ["RUN", "chmod", "+x", "/tests/test.sh"]:
        raise ValueError("Verifier must copy exactly the four frozen hidden files and chmod its entrypoint")
    return text


def _base_commit(task, reference, runner, *, timeout=60):
    name = "deepswe-lock-" + uuid.uuid4().hex
    error = None
    try:
        command = ["run", "--rm", "--platform", PLATFORM, "--network", "none", "--name", name,
                   "--workdir", "/app", "--entrypoint", "git", reference,
                   "-c", "safe.directory=/app", "rev-parse", "HEAD", task["base_commit"] + "^{commit}"]
        lines = _docker(command, runner, timeout=timeout).stdout.splitlines()
        if (len(lines) != 2 or any(not re.fullmatch(r"[0-9a-f]{40}", value.strip()) for value in lines)
                or lines[0].strip() != lines[1].strip() or not lines[1].strip().startswith(task["base_commit"])):
            raise ValueError(f"Acting image HEAD does not match the declared base commit: {task['task_id']}")
        return lines[0].strip()
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            cleanup = _docker(["rm", "--force", name], runner, timeout=30, check=False)
            if cleanup.returncode and "no such container" not in (cleanup.stderr or "").lower():
                raise RuntimeError(f"Could not confirm cleanup of owned image-lock container {name}")
        except Exception as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Owned image-lock cleanup failed: {cleanup_error}")


def _build_verifier(task, directory, native_text, agent, runner, *, timeout):
    build_id = uuid.uuid4().hex
    tag = "deepswe-verifier-lock:" + build_id
    labels = {"org.interp.deepswe.lock": build_id, "org.interp.deepswe.task": task["task_id"],
              "org.interp.deepswe.agent": agent, "org.interp.deepswe.verifier_sha256": task["verifier_sha256"]}
    rewritten = re.sub(r"^\s*FROM\s+[^\n]+$", "FROM " + agent, native_text, count=1, flags=re.M)
    with tempfile.TemporaryDirectory(prefix="deepswe-verifier-lock-") as temporary:
        context = Path(temporary)
        for name in _HIDDEN_FILES:
            source = directory / "tests" / name
            if source.is_symlink():
                raise ValueError("Verifier build context cannot include symlinks")
            shutil.copy2(source, context / name)
        (context / "Dockerfile").write_text(rewritten)
        files = {path.name: file_digest(path) for path in sorted(context.iterdir())}
        arguments = ["build", "--platform", PLATFORM, "--pull=false", "--network", "none", "--tag", tag]
        for key, value in labels.items():
            arguments.extend(["--label", f"{key}={value}"])
        _docker([*arguments, "--file", str(context / "Dockerfile"), str(context)], runner, timeout=timeout)
        image = _inspect(tag, runner)
        if any((image.get("Config") or {}).get("Labels", {}).get(key) != value for key, value in labels.items()):
            raise ValueError("Built verifier image labels do not identify this private build")
    return image["Id"], {"tag": tag, "labels": labels, "dockerfile_sha256": files["Dockerfile"],
                          "context_files": files, "context_sha256": digest(files)}


def _validate_entry(task, entry):
    if not isinstance(entry, dict):
        raise ValueError("Image lock entry must be an object")
    expected = {"task_id": task["task_id"], "task_number": task["task_number"], "task_sha256": task["task_sha256"],
                "verifier_sha256": task["verifier_sha256"], "collect_sha256": task["collect_sha256"],
                "declared_agent_image": task["agent_image"], "declared_verifier_from": task["verifier_image_from"],
                "declared_base_commit": task["base_commit"], "platform": PLATFORM}
    if type(entry.get("task_number")) is not int or any(entry.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Image lock differs from the frozen task declarations: {task['task_id']}")
    if (not _matches(_REPO_DIGEST, entry.get("agent_image"))
            or _repository(entry["agent_image"]) != _repository(task["agent_image"])
            or entry.get("verifier_from") != entry["agent_image"]):
        raise ValueError("Acting/verifier base images must use the same immutable declared-repository digest")
    if (any(not _matches(_IMAGE_ID, entry.get(key)) for key in ("agent_image_id", "verifier_image", "verifier_image_id"))
            or entry["verifier_image"] != entry["verifier_image_id"]):
        raise ValueError("Both acting and verifier image IDs must be immutable sha256 identities")
    base = entry.get("resolved_base_commit", "")
    if not isinstance(base, str) or not re.fullmatch(r"[0-9a-f]{40}", base) or not base.startswith(task["base_commit"]):
        raise ValueError("Resolved base commit does not extend the frozen native commit declaration")
    build = entry.get("verifier_build", {})
    if not isinstance(build, dict):
        raise ValueError("Verifier build provenance must be an object")
    files = build.get("context_files", {})
    expected_names = {"Dockerfile", *_HIDDEN_FILES}
    if (not isinstance(files, dict) or set(files) != expected_names or digest(files) != build.get("context_sha256")
            or files.get("Dockerfile") != build.get("dockerfile_sha256")
            or any(files.get(name) != task["task_files"]["tests/" + name] for name in _HIDDEN_FILES)):
        raise ValueError("Verifier private build inventory differs from its frozen hidden files")
    labels = build.get("labels", {})
    if (not isinstance(labels, dict) or labels.get("org.interp.deepswe.task") != task["task_id"]
            or labels.get("org.interp.deepswe.agent") != entry["agent_image"]
            or labels.get("org.interp.deepswe.verifier_sha256") != task["verifier_sha256"]
            or not isinstance(labels.get("org.interp.deepswe.lock"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", labels["org.interp.deepswe.lock"])
            or build.get("tag") != "deepswe-verifier-lock:" + labels["org.interp.deepswe.lock"]):
        raise ValueError("Verifier build labels do not identify the frozen task/base")


def _partition_tasks(plan, partition):
    if partition not in ("all", "train", "test") or partition != "all" and plan.get("mode") != "experiment":
        raise ValueError("Image-lock partition requires all tasks or an experiment TRAIN/TEST partition")
    return [task for task in selected_tasks(plan) if partition == "all" or task["probe_split"] == partition]


def validate_image_lock(plan: dict, lock: dict, *, partition=None) -> dict:
    _validate_lock_header(lock)
    scope = lock.get("partition", "all")
    tasks = _partition_tasks(plan, scope)
    if partition is not None:
        _partition_tasks(plan, partition)
        if scope not in ("all", partition):
            raise ValueError("Image lock does not cover the requested partition")
    if lock.get("plan_sha256") != plan_digest(plan) or set(lock.get("tasks", {})) != {task["task_id"] for task in tasks}:
        raise ValueError("Image lock must cover exactly the saved plan and its task identities")
    for task in tasks:
        _validate_entry(task, lock["tasks"][task["task_id"]])
    return lock


def _validate_lock_header(lock):
    catalog = load_catalog()
    if (not isinstance(lock, dict) or lock.get("schema_version") != 1 or lock.get("benchmark") != "deepswe"
            or lock.get("platform") != PLATFORM or lock.get("catalog_sha256") != catalog_digest(catalog)
            or lock.get("source") != {"revision": catalog["upstream_revision"], "tree_sha256": catalog["source_sha256"]}
            or not isinstance(lock.get("plan_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", lock["plan_sha256"])
            or not isinstance(lock.get("tasks"), dict)):
        raise ValueError("Image lock source/catalog/platform identity is invalid")


def load_image_lock(path: str | Path, plan: dict | None = None) -> dict:
    lock = json.loads(Path(path).read_text())
    if plan is not None:
        return validate_image_lock(plan, lock)
    _validate_lock_header(lock)
    by_id = {task["task_id"]: task for task in load_catalog()["tasks"]}
    if not lock["tasks"] or set(lock["tasks"]) - by_id.keys():
        raise ValueError("Image lock contains unknown or empty task membership")
    for task_id, entry in lock["tasks"].items():
        _validate_entry(by_id[task_id], entry)
    return lock


def verify_locked_images(entry: dict, *, runner=None) -> dict:
    runner = runner or subprocess.run
    by_id = {task["task_id"]: task for task in load_catalog()["tasks"]}
    if entry.get("task_id") not in by_id:
        raise ValueError("Image lock task is outside the frozen catalog")
    _validate_entry(by_id[entry["task_id"]], entry)
    agent = _inspect(entry["agent_image"], runner, expected_id=entry["agent_image_id"])
    verifier = _inspect(entry["verifier_image"], runner, expected_id=entry["verifier_image_id"])
    return {"agent": {key: agent.get(key) for key in ("Id", "RepoDigests", "Os", "Architecture")},
            "verifier": {key: verifier.get(key) for key in ("Id", "RepoDigests", "Os", "Architecture")}}


def lock_images(plan: dict, deepswe_dir: str | Path, output: str | Path, *, pull=False, runner=None, timeout=1800,
                partition="all") -> dict:
    output, root = Path(output), Path(deepswe_dir).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Image lock already exists: {output}")
    tasks = _partition_tasks(plan, partition)
    source = verify_source(root, "benchmark")
    if source != {"revision": plan["upstream_revision"], "tree_sha256": plan["source_sha256"]}:
        raise ValueError("Image-lock task source differs from the frozen plan")
    definitions = [(task, _verifier_definition(task, root / "tasks" / task["task_id"])) for task in tasks]
    runner = runner or subprocess.run
    entries = {}
    for task, definition in definitions:
        declared = task["agent_image"]
        if pull:
            _docker(["pull", "--platform", PLATFORM, declared], runner, timeout=timeout)
        try:
            image = _inspect(declared, runner)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"Selected image is not cached: {declared}; explicitly pass --pull to fetch it") from exc
        agent = _agent_digest(declared, image)
        _inspect(agent, runner, expected_id=image["Id"])
        base = _base_commit(task, agent, runner)
        verifier, build = _build_verifier(task, root / "tasks" / task["task_id"], definition, agent, runner, timeout=timeout)
        entries[task["task_id"]] = {
            "task_id": task["task_id"], "task_number": task["task_number"], "task_sha256": task["task_sha256"],
            "verifier_sha256": task["verifier_sha256"], "collect_sha256": task["collect_sha256"], "platform": PLATFORM,
            "declared_agent_image": declared, "declared_verifier_from": task["verifier_image_from"],
            "declared_base_commit": task["base_commit"], "resolved_base_commit": base,
            "agent_image": agent, "agent_image_id": image["Id"], "verifier_image": verifier,
            "verifier_image_id": verifier, "verifier_from": agent, "verifier_build": build,
        }
    lock = {"schema_version": 1, "benchmark": "deepswe", "plan_sha256": plan_digest(plan),
            "catalog_sha256": plan["catalog_sha256"], "source": source, "platform": PLATFORM, "tasks": entries}
    if partition != "all":
        lock["partition"] = partition
    validate_image_lock(plan, lock)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return lock
