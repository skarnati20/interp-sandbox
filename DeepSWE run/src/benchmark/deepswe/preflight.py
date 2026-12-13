"""CPU-only reference/empty calibration through native Pier separate verifiers.

Invoking this module runs Docker against the caller's existing endpoint. It
never selects a context, starts a daemon, pulls/builds images or contacts a model.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit, urlunsplit

from .common import atomic_json, digest, file_digest
from .images import validate_image_lock, verify_locked_images
from .plans import plan_digest, selected_tasks
from . import runtime
from .storage import verify_docker_mount

CALIBRATION_TASK_NUMBERS = {1, 2, 3}


def _endpoint(value):
    if not value:
        return None
    parsed = urlsplit(value)
    if parsed.password:
        host = parsed.hostname or ""
        if parsed.port:
            host += ":" + str(parsed.port)
        return urlunsplit((parsed.scheme, host, parsed.path, "", ""))
    return value


def docker_identity(*, runner=None):
    """Read the actual endpoint/context and daemon capacity without changing it."""
    runner = runner or subprocess.run
    def command(arguments):
        return runner(["docker", *arguments], check=True, capture_output=True, text=True, timeout=30).stdout
    name = command(["context", "show"]).strip()
    contexts = json.loads(command(["context", "inspect", name]))
    if len(contexts) != 1:
        raise ValueError("Docker context inspection must identify one context")
    endpoint = contexts[0].get("Endpoints", {}).get("docker", {}).get("Host")
    info = json.loads(command(["info", "--format", "{{json .}}"] ))
    keys = ("ID", "Name", "ServerVersion", "OSType", "Architecture", "NCPU", "MemTotal", "OperatingSystem", "KernelVersion", "Driver")
    identity = {key: info.get(key) for key in keys}
    if identity["OSType"] != "linux" or type(identity["NCPU"]) is not int or type(identity["MemTotal"]) is not int:
        raise ValueError("Preflight requires an existing Linux Docker daemon with reported CPU/RAM capacity")
    host_override = os.environ.get("DOCKER_HOST")
    return {"context_name": name, "context_endpoint": _endpoint(endpoint), "docker_host_override": _endpoint(host_override),
            "docker_context_override": os.environ.get("DOCKER_CONTEXT"),
            "effective_endpoint": _endpoint(endpoint if os.environ.get("DOCKER_CONTEXT") or not host_override else host_override),
            "daemon": identity}


def _selection(plan, task_numbers):
    tasks = selected_tasks(plan)
    numbers = {task["task_number"] for task in tasks}
    if plan.get("mode") != "calibration" or not numbers or not numbers <= CALIBRATION_TASK_NUMBERS:
        raise ValueError("Preflight requires a saved calibration-mode plan containing only fixed tasks1,2,3")
    if task_numbers is not None:
        if (not isinstance(task_numbers, (tuple, list)) or not task_numbers
                or any(type(number) is not int for number in task_numbers) or len(set(task_numbers)) != len(task_numbers)
                or not set(task_numbers) <= numbers):
            raise ValueError("task_numbers must be a nonempty, distinct subset of the saved fixed calibration tasks")
        tasks = [task for task in tasks if task["task_number"] in task_numbers]
    return tasks


def _capacity(root, tasks, identity):
    import tomllib

    requirements = []
    for task in tasks:
        config = tomllib.loads((root / "tasks" / task["task_id"] / "task.toml").read_text())
        for role, settings in (("agent", config["environment"]), ("verifier", config["verifier"]["environment"])):
            requirements.append({"task_id": task["task_id"], "role": role, "cpus": settings["cpus"],
                                 "memory_mb": settings["memory_mb"], "storage_mb_declared": settings.get("storage_mb"),
                                 "storage_quota_enforced": False})
    cpus = max(row["cpus"] for row in requirements)
    memory = max(row["memory_mb"] for row in requirements) * 1024 * 1024
    actual = identity["daemon"]
    return {"native_requirements": requirements, "required_cpus": cpus, "required_memory_bytes": memory,
            "actual_cpus": actual["NCPU"], "actual_memory_bytes": actual["MemTotal"],
            "sufficient": actual["NCPU"] >= cpus and actual["MemTotal"] >= memory,
            "policy": "Native declarations are retained; CPU/RAM limits are never lowered to fit the daemon."}


def _case(deepswe_dir, pier_dir, mini_dir, task, entry, folder, mode, *, environment_factory, docker_runner):
    folder.mkdir(parents=True)
    expected = 1 if mode == "reference" else 0
    row = {"task_id": task["task_id"], "task_number": task["task_number"], "case": mode, "expected_reward": expected,
           "status": "running", "model_endpoint_used": False}
    error = None
    result = None
    try:
        config = {"model": "calibration/no-model", "image_lock_entry": deepcopy(entry)}
        result = runtime._run_episode(deepswe_dir, pier_dir, mini_dir, task, config, folder, model_callback=None,
                                      environment_factory=environment_factory, calibration_mode=mode)
        atomic_json(folder / "native_outcome.json", result)
        native = folder / result["runtime"]["native_folder"]
        patch = native / "artifacts" / "model.patch"
        before = json.loads((folder / "before_verifier.json").read_text())
        row.update(observed_reward=result.get("reward"), native_status=result.get("status"),
                   native_outcome_sha256=file_digest(folder / "native_outcome.json"),
                   model_patch_sha256=file_digest(patch), model_patch_bytes=patch.stat().st_size,
                   native_folder=native.relative_to(folder).as_posix())
        if (result.get("status") != "completed" or type(result.get("reward")) not in (int, float)
                or result["reward"] not in (0, 1) or result.get("infrastructure_error") or result.get("censored")
                or result.get("truncated")):
            raise runtime.DeepSWEInfrastructureError("Native verifier did not produce an uncensored binary calibration outcome")
        if (result.get("actual_agent_turns") != 0 or result.get("agent_calls") or before.get("model_calls") != 0
                or before.get("agent_stopped") is not True or before.get("model_patch_sha256") != row["model_patch_sha256"]):
            raise runtime.DeepSWEInfrastructureError("Native no-model/committed-patch/verifier ordering evidence is invalid")
        oracle_exit = native / "agent" / "exit-code.txt"
        if oracle_exit.is_file():
            row["oracle_exit_code"] = oracle_exit.read_text().strip()
        patch_matches = row["model_patch_bytes"] > 0 if mode == "reference" else row["model_patch_bytes"] == 0
        row["status"] = "passed" if result["reward"] == expected and patch_matches and not oracle_exit.exists() else "failed"
        row["objective"] = {"reward_matches": result["reward"] == expected, "committed_patch_matches_case": patch_matches,
                            "oracle_script_success": not oracle_exit.exists()}
    except BaseException as caught:
        error = caught
        row.update(status="interrupted" if isinstance(caught, (KeyboardInterrupt, asyncio.CancelledError)) else "error",
                   error={"type": type(caught).__name__, "message": str(caught)})
    finally:
        try:
            row["cleanup"] = runtime.reconcile_owned_cleanup(folder, runner=docker_runner)
        except BaseException as cleanup_error:
            row.update(status="interrupted" if runtime._cancellation(cleanup_error) else "error",
                       cleanup_error={"type": type(cleanup_error).__name__, "message": str(cleanup_error)})
            error = error or cleanup_error
        row["files"] = {path.relative_to(folder).as_posix(): file_digest(path) for path in folder.rglob("*") if path.is_file()}
        try:
            atomic_json(folder / "case.json", row)
        except BaseException:
            if error is None:
                raise
    if error is not None and runtime._cancellation(error):
        raise runtime._cancellation(error)
    return row


def run_preflight(deepswe_dir, pier_dir, mini_dir, plan, image_lock, output, *, task_numbers=None,
                  environment_factory=None, docker_runner=None):
    """Run reference-pass and empty-fail checks on saved calibration tasks1–3.

    Injection hooks are offline tests only and can never claim real Docker
    readiness. Use a new output directory on each repeat; all evidence survives.
    """
    tasks = _selection(plan, task_numbers)
    validate_image_lock(plan, image_lock)
    roots = runtime._sources(deepswe_dir, pier_dir, mini_dir)
    references = {}
    for task in tasks:
        solution = roots["benchmark"] / "tasks" / task["task_id"] / "solution"
        paths = [solution / "solve.sh", solution / "solution.patch"]
        if any(not path.is_file() or path.is_symlink() for path in paths):
            raise ValueError("Pinned reference solution script and patch must be regular files")
        references[task["task_id"]] = {path.name: file_digest(path) for path in paths}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    release = json.loads(Path(__file__).with_name("release.json").read_text())
    report = {"schema_version": 1, "benchmark": "deepswe", "kind": "reference_empty_preflight", "status": "running",
              "ready": False, "real_docker_verified": False, "model_endpoint_used": False,
              "validation_backend": "injected_environment" if environment_factory is not None else "native_docker",
              "plan_sha256": plan_digest(plan), "image_lock_sha256": digest(image_lock),
              "sources": {name: {key: value[key] for key in ("revision", "tree_sha256")} for name, value in release["sources"].items()},
              "selected_tasks": [{"task_id": task["task_id"], "task_number": task["task_number"]} for task in tasks],
              "reference_assets": references, "cases": [], "started_at_unix": time.time()}
    atomic_json(output / "selection.json", plan)
    atomic_json(output / "image_lock.json", image_lock)
    atomic_json(output / "preflight.json", report)
    error = None
    try:
        report["docker"] = docker_identity(runner=docker_runner)
        report["capacity"] = _capacity(roots["benchmark"], tasks, report["docker"])
        if not report["capacity"]["sufficient"]:
            report["status"] = "underprovisioned"
            return report
        report["image_inspections"] = {task["task_id"]: verify_locked_images(image_lock["tasks"][task["task_id"]], runner=docker_runner) for task in tasks}
        report["output_mount"] = verify_docker_mount(output, image_lock["tasks"][tasks[0]["task_id"]]["verifier_image_id"], runner=docker_runner)
        for task in tasks:
            for mode in ("reference", "empty"):
                folder = output / "cases" / task["task_id"] / mode
                row = _case(deepswe_dir, pier_dir, mini_dir, task, image_lock["tasks"][task["task_id"]], folder, mode,
                            environment_factory=environment_factory, docker_runner=docker_runner)
                row["folder"] = folder.relative_to(output).as_posix()
                report["cases"].append(row)
                atomic_json(output / "preflight.json", report)
        report["docker_after"] = docker_identity(runner=docker_runner)
        if (report["docker_after"]["effective_endpoint"] != report["docker"]["effective_endpoint"]
                or report["docker_after"]["daemon"]["ID"] != report["docker"]["daemon"]["ID"]):
            raise runtime.DeepSWEInfrastructureError("Docker endpoint/daemon changed during calibration")
        runtime._sources(deepswe_dir, pier_dir, mini_dir)
        report["status"] = "passed" if all(row["status"] == "passed" for row in report["cases"]) else "failed"
        report["real_docker_verified"] = report["status"] == "passed" and environment_factory is None
        report["ready"] = report["real_docker_verified"]
        return report
    except BaseException as caught:
        error = caught
        report.update(status="interrupted" if runtime._cancellation(caught) else "error",
                      error={"type": type(caught).__name__, "message": str(caught)})
        if runtime._cancellation(caught):
            raise runtime._cancellation(caught)
        return report
    finally:
        report["duration_seconds"] = time.time() - report["started_at_unix"]
        try:
            atomic_json(output / "preflight.json", report)
        except BaseException:
            if error is None:
                raise
