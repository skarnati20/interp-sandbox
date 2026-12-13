"""Pinned Pier trial lifecycle with a host-side native mini-swe-agent model hook.

The task container receives shell commands, never model credentials, source
checkouts, held-out tests or reference solutions. Pier alone collects committed
changes and starts the separate, pristine verifier.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

DEEPSWE_REVISION = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
PIER_REVISION = "b26211ed2bbee6d145f6b8c5b80e39f18b296f08"
MINI_REVISION = "04d809ceab9df28f9adaed044884180159172930"
_LOCK = threading.RLock()
_EPISODES: dict[str, dict] = {}


class DeepSWEInfrastructureError(RuntimeError):
    """A run lacks a trustworthy native grade and must remain missing."""


def _cancellation(error):
    seen = set()
    pending = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (KeyboardInterrupt, asyncio.CancelledError)):
            return current
        pending.extend(item for item in (current.__cause__, current.__context__) if item is not None)
    return None


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources(deepswe_dir, pier_dir, mini_dir):
    from .common import verify_source

    roots = dict(benchmark=Path(deepswe_dir).resolve(), pier=Path(pier_dir).resolve(), mini_swe_agent=Path(mini_dir).resolve())
    for name, root in roots.items():
        verify_source(root, name)
    return roots


def _config(config):
    result = deepcopy(config)
    if not isinstance(result.get("model"), str) or not result["model"]:
        raise ValueError("A single acting model is required")
    result.setdefault("model_kwargs", {})
    if not isinstance(result["model_kwargs"], dict):
        raise ValueError("model_kwargs must be a dictionary")
    for key in ("max_agent_turns", "agent_timeout_seconds", "verifier_timeout_seconds"):
        result.setdefault(key, None)
        value = result[key]
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"{key} must be a positive integer or null")
    result.setdefault("command_timeout_seconds", 30)
    if type(result["command_timeout_seconds"]) is not int or result["command_timeout_seconds"] <= 0:
        raise ValueError("command_timeout_seconds must be a positive integer")
    return result


def _locked_images(config):
    entry = config.get("image_lock_entry")
    if not isinstance(entry, dict):
        raise ValueError("A resolved image_lock_entry is required before collection")
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", entry.get("agent_image", "")):
        raise ValueError("agent_image must be an immutable repository digest")
    for key in ("agent_image_id", "verifier_image"):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", entry.get(key, "")):
            raise ValueError(f"{key} must be an immutable Docker image ID")
    return entry


def _inspect_image(image: str, expected_id: str):
    completed = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, check=True, timeout=30)
    rows = json.loads(completed.stdout)
    if len(rows) != 1 or rows[0].get("Id") != expected_id:
        raise DeepSWEInfrastructureError(f"Resolved Docker image changed: {image}")
    return {key: rows[0].get(key) for key in ("Id", "RepoDigests", "Architecture", "Os")}


def _save_owned(state):
    _write(state["folder"] / "owned_environments.json", {
        "schema_version": 1, "owner_token": state.get("token"), "task_id": state.get("task_id"),
        "environments": [record for _, record in state["environments"]]})


def reconcile_owned_cleanup(folder, *, runner=None, timeout=30):
    """Reconcile a terminated worker's exact, durably registered Docker projects.

    Only resources with independently verified native Compose ownership labels
    are removed. Immutable images are retained. Errors leave the attempt missing.
    """
    folder = Path(folder)
    path = folder / "owned_environments.json"
    if not path.is_file():
        return {"status": "no_resources", "environments": []}
    if type(timeout) is not int or not 0 < timeout <= 30:
        raise ValueError("Cleanup command timeout must be an integer in [1,30]")
    ledger = json.loads(path.read_text())
    token = ledger.get("owner_token", "")
    if ledger.get("schema_version") != 1 or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise DeepSWEInfrastructureError("Invalid owned-environment ledger")
    projects = {"deepswe-" + token, "deepswe-" + token + "__verifier__trial"}
    records = ledger.get("environments")
    if not isinstance(records, list) or any(not isinstance(record, dict) or record.get("session_id") not in projects for record in records):
        raise DeepSWEInfrastructureError("Cleanup ledger contains a project outside this episode")
    runner = runner or subprocess.run
    failures = []
    active_error = None

    def command(arguments, record):
        completed = runner(["docker", *arguments], check=False, capture_output=True, text=True, timeout=timeout)
        record.setdefault("reconciliation_commands", []).append({"command": ["docker", *arguments],
            "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr})
        if completed.returncode != 0:
            raise DeepSWEInfrastructureError(f"Owned cleanup command failed: {completed.stderr or completed.stdout}")
        return completed.stdout.strip()

    def listing(kind, project, record):
        arguments = [kind, "ls", "--quiet"]
        if kind == "container":
            arguments += ["--all", "--no-trunc"]
        elif kind == "network":
            arguments += ["--no-trunc"]
        arguments += ["--filter", "label=com.docker.compose.project=" + project]
        return command(arguments, record).splitlines()

    try:
        for record in records:
            if record.get("stopped") is True:
                continue
            record["stopped"] = False
            project = record["session_id"]
            try:
                for kind in ("container", "network", "volume"):
                    identifiers = listing(kind, project, record)
                    for identifier in identifiers:
                        pattern = r"[0-9a-f]{12,64}" if kind != "volume" else r"[A-Za-z0-9][A-Za-z0-9_.-]*"
                        if not re.fullmatch(pattern, identifier):
                            raise DeepSWEInfrastructureError("Docker returned an invalid owned resource identifier")
                        template = "{{json .Config.Labels}}" if kind == "container" else "{{json .Labels}}"
                        labels = json.loads(command([kind, "inspect", "--format", template, identifier], record))
                        if not isinstance(labels, dict) or labels.get("com.docker.compose.project") != project:
                            raise DeepSWEInfrastructureError("Refusing to remove a resource with mismatched Compose ownership")
                        command([kind, "rm", *( ["--force"] if kind == "container" else []), identifier], record)
                    if listing(kind, project, record):
                        raise DeepSWEInfrastructureError("Owned Docker resources remain after cleanup")
                record.update(stopped=True, reconciled_at_unix=time.time())
                record.pop("cleanup_error", None)
            except Exception as error:
                record.update(stopped=False, cleanup_error=f"{type(error).__name__}: {error}")
                failures.append(record["cleanup_error"])
    except BaseException as error:
        active_error = error
        raise
    finally:
        try:
            _write(path, ledger)
            _write(folder / "pending_cleanup.json", [record for record in records if not record.get("stopped")])
        except BaseException:
            if active_error is None:
                raise
    if failures:
        raise DeepSWEInfrastructureError("Owned Docker reconciliation failed: " + "; ".join(failures))
    return {"status": "clean", "environments": records}


def _decorate_environment(env, state, *, verifier, expected_image, expected_id, test_environment):
    """Track only environments created by this unique native trial."""
    original_start, original_stop, original_exec = env.start, env.stop, env.exec
    record = {"session_id": env.session_id, "role": "verifier" if verifier else "agent", "stopped": False,
              "image": expected_image, "image_id": expected_id,
              "limits": {"cpus": env.task_env_config.cpus, "memory_mb": env.task_env_config.memory_mb,
                         "storage_mb_declared": env.task_env_config.storage_mb, "storage_enforced": False}}
    state["environments"].append((env, record))
    # This reaches disk before native start can create a container or network,
    # so a coordinator can reconcile even after SIGKILL.
    _save_owned(state)

    async def start(*args, **kwargs):
        if not test_environment:
            record["image_inspection"] = await asyncio.to_thread(_inspect_image, expected_image, expected_id)
        await original_start(*args, **kwargs)
        record["started"] = True
        _save_owned(state)

    async def stop(delete=False):
        # Native Docker.stop swallows cleanup errors and can remove cached
        # images with --rmi all. Keep immutable images; check owned resources.
        try:
            if test_environment:
                await original_stop(delete=False)
            else:
                completed = await asyncio.wait_for(env._run_docker_compose_command(["down", "--volumes", "--remove-orphans"]), timeout=30)
                if completed.return_code != 0:
                    raise DeepSWEInfrastructureError(f"Owned Docker compose cleanup failed: {completed.stderr or completed.stdout}")
                env._cleanup_resources_compose_file()
            record["stopped"] = True
            record.pop("cleanup_error", None)
            _save_owned(state)
        except BaseException as error:
            record["stopped"] = False
            record["cleanup_error"] = f"{type(error).__name__}: {error}"
            try:
                _save_owned(state)
                _write(state["folder"] / "pending_cleanup.json", [item for _, item in state["environments"] if not item["stopped"]])
            except BaseException:
                if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)):
                    raise error from None
                raise
            raise

    async def execute(*args, **kwargs):
        result = await original_exec(*args, **kwargs)
        command = kwargs.get("command", args[0] if args else "")
        if verifier and command.endswith(f") > {env.env_paths.verifier_dir}/test-stdout.txt 2>&1"):
            state["verifier_exit_code"] = result.return_code
        if not verifier and command in state["collect_commands"]:
            state["collect_results"].append({"command": command, "return_code": result.return_code,
                                              "stdout": result.stdout, "stderr": result.stderr})
        return result

    env.start, env.stop, env.exec = start, stop, execute
    return env


async def _run(state, roots, task_path, config, environment_factory, before_verifier, *, agent_config_override=None):
    from pier.environments.factory import EnvironmentFactory
    from pier.models.task.task import Task
    from pier.models.trial.config import TrialConfig
    from pier.trial.hooks import TrialEvent
    from pier.trial.trial import Trial

    task = Task(task_path)
    if task.has_steps or task.config.verifier.environment_mode.value != "separate":
        raise ValueError("DeepSWE requires the native single-step separate verifier protocol")
    if task.config.environment.allow_internet or task.config.verifier.environment.allow_internet:
        raise ValueError("Acting and verifier environments must retain native no-network policy")
    state["collect_commands"] = [hook.command for hook in task.config.verifier.collect]
    if not state["collect_commands"] or any("git diff --binary" not in command or " HEAD > /logs/artifacts/model.patch" not in command for command in state["collect_commands"]):
        raise ValueError("Task must retain the native committed HEAD patch collect hook")
    state["task"] = task
    images = _locked_images(config)
    if environment_factory is None:
        from .images import verify_locked_images
        if images.get("task_id") != state["task_id"]:
            raise ValueError("Image lock task differs from the requested native task")
        state["verified_images"] = await asyncio.to_thread(verify_locked_images, images)
    official_factory = EnvironmentFactory.create_environment_from_config
    factory_descriptor = EnvironmentFactory.__dict__["create_environment_from_config"]

    def factory(*args, **kwargs):
        verifier = Path(kwargs["environment_dir"]).resolve() == task.paths.tests_dir.resolve()
        settings = kwargs["task_env_config"].model_copy(deep=True)
        settings.docker_image = images["verifier_image"] if verifier else images["agent_image"]
        kwargs["task_env_config"] = settings
        # These are the standard Pier log mounts, never a task/source mount.
        env = (environment_factory or official_factory)(*args, **kwargs)
        return _decorate_environment(env, state, verifier=verifier, expected_image=settings.docker_image,
                                     expected_id=images["verifier_image"] if verifier else images["agent_image_id"],
                                     test_environment=environment_factory is not None)

    class StrictTrial(Trial):
        async def _run_collect_hooks(self, step_cfg=None):
            await super()._run_collect_hooks(step_cfg)
            rows = state["collect_results"]
            if len(rows) != len(state["collect_commands"]) or any(row["return_code"] != 0 for row in rows):
                raise DeepSWEInfrastructureError("Native committed-patch collection failed")

    native_config = TrialConfig(
        task={"path": task_path}, trials_dir=state["folder"] / "native", trial_name=state["trial_name"],
        agent=(agent_config_override if agent_config_override is not None else
               {"import_path": "src.benchmark.deepswe.native:NativeMiniAgent", "model_name": config["model"],
                "override_timeout_sec": config["agent_timeout_seconds"], "kwargs": {"episode_token": state["token"]}}),
        environment={"type": "docker", "delete": False, "cpu_enforcement_policy": "limit", "memory_enforcement_policy": "limit"},
        verifier={"override_timeout_sec": config["verifier_timeout_seconds"]},
    )
    EnvironmentFactory.create_environment_from_config = factory
    try:
        trial = StrictTrial(native_config, _task=task)
        state["native_folder"] = trial.trial_dir

        async def verify_hook(event):
            if any(not record["stopped"] for _, record in state["environments"] if record["role"] == "agent"):
                raise DeepSWEInfrastructureError("Acting environment must stop before grading")
            patch_path = trial.trial_dir / "artifacts" / "model.patch"
            event = {"event": "before_verifier", "task_id": state["task_id"], "trial_name": state["trial_name"],
                     "model_calls": len([row for row in state["calls"] if row.get("response")]),
                     "model_calls_sha256": _sha(state["folder"] / "model_calls.jsonl") if state["calls"] else None,
                     "model_patch_sha256": _sha(patch_path) if patch_path.is_file() else None,
                     "agent_stopped": True}
            _write(state["folder"] / "before_verifier.json", event)
            if before_verifier is not None:
                result = before_verifier(deepcopy(event))
                if hasattr(result, "__await__"):
                    await result

        trial.add_hook(TrialEvent.VERIFICATION_START, verify_hook)
        return await trial.run()
    finally:
        EnvironmentFactory.create_environment_from_config = factory_descriptor


def run_episode(deepswe_dir, pier_dir, mini_dir, task, config, folder, *, model_callback, before_verifier=None, environment_factory=None):
    """Run one pinned native trial; return observed grade plus full provenance.

    ``model_callback(messages=..., tools=..., model=..., **kwargs)`` returns an
    OpenAI response dictionary. It must finish extraction/prediction before
    returning. ``environment_factory`` is an explicit offline-test hook only.
    """
    return _run_episode(deepswe_dir, pier_dir, mini_dir, task, config, folder, model_callback=model_callback,
                        before_verifier=before_verifier, environment_factory=environment_factory)


def _run_episode(deepswe_dir, pier_dir, mini_dir, task, config, folder, *, model_callback,
                 before_verifier=None, environment_factory=None, calibration_mode=None):
    """Shared native lifecycle; only preflight may choose Oracle/Nop agents."""
    if calibration_mode is not None and calibration_mode not in {"reference", "empty"}:
        raise ValueError("Unsupported native calibration case")
    with _LOCK:
        roots = _sources(deepswe_dir, pier_dir, mini_dir)
        config = _config(config)
        _locked_images(config)
        task_id = task["task_id"] if isinstance(task, dict) else task
        if not isinstance(task_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", task_id):
            raise ValueError("task_id must be an original DeepSWE directory ID")
        folder = Path(folder).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "model_calls.jsonl").exists() or (folder / "runtime_metadata.json").exists():
            raise FileExistsError("Use a fresh attempt directory for each native episode")
        token = uuid.uuid4().hex
        state = {"token": token, "task_id": task_id, "trial_name": "deepswe-" + token, "folder": folder,
                 "config": config, "callback": model_callback, "calls": [], "environments": [], "collect_results": [],
                 "cancel": threading.Event(), "started": time.time()}
        metadata = {"schema_version": 1, "task_id": task_id, "pins": {name: json.loads(Path(__file__).with_name("release.json").read_text())["sources"][name]["revision"] for name in roots},
                    "agent": "native-mini-swe-agent-2.4.6-host-Pier-environment-bridge", "image_lock_entry": config["image_lock_entry"],
                    "max_agent_turns": config["max_agent_turns"], "test_environment": environment_factory is not None, "status": "running"}
        if calibration_mode is not None:
            metadata.update(agent="native-Pier-" + ("oracle" if calibration_mode == "reference" else "nop"),
                            calibration_only=True, calibration_mode=calibration_mode, model_endpoint_used=False)
        owned_config = folder / (".native-config-" + token)
        owned_config.mkdir(mode=0o700)
        original_path = list(sys.path)
        sys.path[:0] = [str(roots["pier"] / "src"), str(roots["mini_swe_agent"] / "src")]
        overrides = {"MSWEA_GLOBAL_CONFIG_DIR": str(owned_config), "MSWEA_SILENT_STARTUP": "1",
                     "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "10", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
        original_environment = {key: os.environ.get(key) for key in overrides}
        os.environ.update(overrides)
        metadata.update(native_config_dir=owned_config.relative_to(folder).as_posix(), model_retry_attempts=10)
        _EPISODES[token] = state
        primary = None
        try:
            for module_name, source in (("pier", roots["pier"]), ("minisweagent", roots["mini_swe_agent"])):
                module = importlib.import_module(module_name)
                if not Path(module.__file__).resolve().is_relative_to(source):
                    raise ValueError(f"Already imported {module_name} comes from another source checkout")
            if calibration_mode is None:
                native = asyncio.run(_run(state, roots, roots["benchmark"] / "tasks" / task_id, config, environment_factory, before_verifier))
            else:
                override = {"name": "oracle" if calibration_mode == "reference" else "nop", "model_name": None,
                            "override_timeout_sec": config["agent_timeout_seconds"]}
                native = asyncio.run(_run(state, roots, roots["benchmark"] / "tasks" / task_id, config, environment_factory,
                                          before_verifier, agent_config_override=override))
            rewards = native.verifier_result.rewards if native.verifier_result else {}
            reward = rewards.get("reward")
            valid = type(reward) in (int, float) and math.isfinite(reward) and reward in (0, 1)
            native_reward = reward if valid else None
            verifier_exit = state.get("verifier_exit_code")
            infrastructure_error = None
            exception_type = native.exception_info.exception_type if native.exception_info else None
            if exception_type == "AgentTimeoutError":
                state["censored"] = "agent_timeout"
            elif exception_type is not None:
                # A plausible-looking score cannot turn provider, environment,
                # verifier or evidence failures into a business negative.
                valid = False
                infrastructure_error = native.exception_info.model_dump(mode="json")
            if verifier_exit in (126, 127):
                # The trusted verifier driver failed to start or find a command.
                # Ordinary failures may also omit test rows, so keep the
                # independent shell exit evidence and the grade separately.
                valid = False
                infrastructure_error = {"exception_type": "VerifierCommandUnavailable", "exit_code": verifier_exit,
                                        "native_exception": infrastructure_error}
            exit_status = state.get("exit_status")
            truncated = exit_status == "LimitsExceeded" and config["max_agent_turns"] is not None
            classification = state.get("censored") or ("agent_turn_limit" if truncated else "success" if valid and reward == 1 else "failure" if valid else "infrastructure_invalid")
            if valid and not truncated and not state.get("censored"):
                if exit_status == "RepeatedFormatError":
                    classification = "agent_protocol_error"
            result = {"task_id": task_id, "status": "completed" if valid else "missing", "reward": reward if valid else None,
                      "success": bool(reward) if valid and not truncated and not state.get("censored") else None, "truncated": truncated,
                      "censored": state.get("censored"), "probe_eligible": valid and not truncated and not state.get("censored") and calibration_mode is None,
                      "classification": classification,
                      "termination": exit_status or (native.exception_info.exception_type if native.exception_info else "unknown"),
                      "infrastructure_error": infrastructure_error, "native_reward": native_reward,
                      "verifier_exit_code": verifier_exit,
                      "native_result": native.model_dump(mode="json"), "rewards": rewards,
                      "agent_calls": state["calls"], "actual_agent_turns": len([row for row in state["calls"] if row.get("response")]),
                      "runtime": metadata}
            metadata["status"] = result["status"]
            _sources(deepswe_dir, pier_dir, mini_dir)
            return result
        except BaseException as error:
            primary = _cancellation(error) or error
            metadata.update(status="interrupted" if isinstance(primary, (KeyboardInterrupt, asyncio.CancelledError)) else "error", error=f"{type(primary).__name__}: {primary}")
            if primary is not error:
                raise primary from None
            raise
        finally:
            state["cancel"].set()
            failures = []
            cleanup_cancellation = None
            for env, record in reversed(state["environments"]):
                if not record["stopped"]:
                    try:
                        asyncio.run(env.stop(delete=False))
                    except BaseException as error:
                        failures.append(f"{record['session_id']}: {error}")
                        cleanup_cancellation = cleanup_cancellation or _cancellation(error)
            metadata.update(environments=[record for _, record in state["environments"]], duration_seconds=time.time() - state["started"],
                            native_folder=state.get("native_folder", folder).relative_to(folder).as_posix(), collect_results=state["collect_results"],
                            initial_head=state.get("initial_head"), resolved_base_commit=state.get("resolved_base_commit"),
                            verified_images=state.get("verified_images"), platform=state.get("platform"),
                            command_policy=state.get("command_policy"), callback_cancelled=state.get("callback_cancelled", False),
                            callback_cancel_error=state.get("callback_cancel_error"))
            if failures:
                metadata.update(cleanup_failed=True, cleanup_errors=failures)
                if primary is None:
                    metadata["status"] = "interrupted" if cleanup_cancellation else "cleanup_failed"
            _EPISODES.pop(token, None)
            sys.path[:] = original_path
            for key, value in original_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            try:
                pending_path = folder / "pending_cleanup.json"
                if pending_path.exists():
                    _write(pending_path, [item for _, item in state["environments"] if not item["stopped"]])
                _write(folder / "runtime_metadata.json", metadata)
            except BaseException:
                if primary is None and cleanup_cancellation is None:
                    raise
            if cleanup_cancellation is not None and primary is None:
                raise cleanup_cancellation
            if failures and primary is None:
                raise DeepSWEInfrastructureError("Owned Docker cleanup failed: " + "; ".join(failures))
