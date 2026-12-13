"""Transactional native DeepSWE collection, including genuinely pregrade forecasts."""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

import numpy as np

from .common import (REPLAY_CHECKPOINT_OPTIONS, REPLAY_FEATURE_ORIGIN, activation_turns, atomic_json, cutoff_report,
                     digest, file_digest, publish_episode, rollout_protocol_sha256, storage_preflight,
                     verify_files, verify_natural_replay_label, verify_source)
from .inference import ActivationClient, context_capacity, extractor_identity, normalized_identity, validate_settings
from .plans import load_plan, plan_digest, plan_report, selected_tasks
from .recovery import (RETRYABLE, RecoveryServiceUnavailable, attempt_failure, attempts_for,
                       recovery_policy, wait_for_model)

ROOT = Path(__file__).resolve().parents[3]
IMPLEMENTATION_PATHS = (
    "src/__init__.py", "src/benchmark/__init__.py", "src/benchmark/deepswe/__init__.py",
    "src/benchmark/deepswe/catalog.json", "src/benchmark/deepswe/release.json",
    "src/benchmark/deepswe/plans.py", "src/benchmark/deepswe/common.py", "src/benchmark/deepswe/inference.py",
    "src/benchmark/deepswe/images.py", "src/benchmark/deepswe/runtime.py", "src/benchmark/deepswe/native.py", "src/benchmark/deepswe/collection.py",
    "src/benchmark/deepswe/storage.py", "src/benchmark/deepswe/baselines.py",
    "src/benchmark/deepswe/vllm.py", "src/benchmark/deepswe/token_replay.py", "scripts/replay_deepswe_activations.py",
    "src/benchmark/deepswe/qwen4.py", "configs/deepswe/qwen4.fp8.release.json",
    "src/benchmark/deepswe/worker.py", "src/benchmark/deepswe/forecast.py", "src/store.py", "src/activations.py",
    "src/generation.py", "src/hf.py", "src/probe/__init__.py", "src/probe/manifest.py", "src/probe/base.py",
    "src/probe/split.py", "src/probe/probes/__init__.py", "src/probe/probes/linear_probe.py",
    "scripts/collect_deepswe.py", "scripts/prepare_deepswe.py", "scripts/lock_deepswe_images.py",
    "scripts/probe_deepswe.py", "scripts/predict_deepswe.py", "scripts/setup_deepswe.sh",
    "src/benchmark/deepswe/cross_validation.py", "src/benchmark/deepswe/training.py", "scripts/merge_deepswe_train.py",
    "src/benchmark/deepswe/recovery.py",
    "requirements-deepswe-runtime.txt", "requirements-deepswe-probe.txt",
)


def implementation_identity():
    return {name: file_digest(ROOT / name) for name in IMPLEMENTATION_PATHS}


def runtime_identity():
    packages = {}
    for name in ("requirements-deepswe-runtime.txt", "requirements-deepswe-probe.txt"):
        for package, expected in re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", (ROOT / name).read_text(), re.MULTILINE):
            observed = importlib.metadata.version(package)
            if observed != expected:
                raise ValueError(f"{package} must use locked version {expected}; found {observed}")
            packages[package] = observed
    for package, expected in (("datacurve-pier", "0.3.1"), ("mini-swe-agent", "2.4.6")):
        observed = importlib.metadata.version(package)
        if observed != expected:
            raise ValueError(f"Unexpected native {package} version {observed}")
        packages[package] = observed
    packages["torch"] = importlib.metadata.version("torch")
    return {"python": sys.version, "packages": packages}


@contextmanager
def output_lock(output):
    """An OS-owned lock survives crashes without stale-PID recovery races."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".collector.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another DeepSWE collector owns this output directory") from exc
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()) + "\n")
        stream.flush()
        # Workers inherit this same open file description. Closing the parent
        # alone must not unlock a still-running worker after coordinator death.
        yield stream.fileno()


def validate_config(config, plan):
    result = deepcopy(config)
    if type(result.get("new_train_only", False)) is not bool:
        raise ValueError("new_train_only must be boolean")
    defaults = {"schema_version": 1, "n_rollouts": 1, "workers": 1, "seed": 0, "mode": plan["mode"],
                "max_agent_turns": None, "agent_timeout_seconds": 10800, "verifier_timeout_seconds": 1800,
                "command_timeout_seconds": 120, "wall_clock_seconds": 18000, "checkpoints": [1, 5, 10, 25, 50, 75],
                "outcome_policy": "natural_completion_only"}
    for key, value in defaults.items():
        result.setdefault(key, value)
    if result["mode"] == "pilot":
        if "agent_timeout_seconds" not in config:
            result["agent_timeout_seconds"] = 5400
        if "wall_clock_seconds" not in config:
            result["wall_clock_seconds"] = 7800
    if result["mode"] != plan["mode"]:
        raise ValueError("Collection mode must match the saved experiment/calibration/pilot plan")
    for key in ("n_rollouts", "workers", "agent_timeout_seconds", "verifier_timeout_seconds", "command_timeout_seconds", "wall_clock_seconds"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    schedule = result.get("seed_schedule", "per_rollout")
    if schedule not in ("per_rollout", "per_response_v1"):
        raise ValueError("Unknown DeepSWE seed schedule")
    if result["workers"] > 113 or type(result["seed"]) is not int or not 0 <= result["seed"] < 2**63:
        raise ValueError("Invalid concurrency or rollout seed")
    if schedule == "per_rollout" and result["seed"] + result["n_rollouts"] - 1 >= 2**63:
        raise ValueError("Rollout seeds must fit the model service's signed 63-bit range")
    if result["mode"] == "pilot" and (result["agent_timeout_seconds"] > 5400
            or result["verifier_timeout_seconds"] > 1800 or result["wall_clock_seconds"] > 7800):
        raise ValueError("Engineering pilots permit at most 5400s acting, 1800s verifier, and 7800s overall")
    cap = result["max_agent_turns"]
    if cap is not None and (type(cap) is not int or cap < 1 or result["mode"] != "pilot"):
        raise ValueError("Artificial assistant-response caps require a separate pilot plan")
    points = result["checkpoints"]
    if (not isinstance(points, list) or not points or any(type(point) is not int or point < 1 for point in points)
            or points != sorted(set(points))):
        raise ValueError("Checkpoints must be sorted, distinct positive assistant-response counts")
    if result["outcome_policy"] not in ("natural_completion_only", "native_verifier"):
        raise ValueError("Unknown DeepSWE outcome policy")
    capture = result.get("activation_capture", "all")
    if capture not in ("all", "checkpoints", "replay"):
        raise ValueError("Activation capture must use all turns, saved checkpoints, or offline replay")
    if capture == "replay":
        minimum = result.setdefault("min_train_tasks_per_class", 3)
        if type(minimum) is not int or minimum < 3:
            raise ValueError("vLLM replay requires at least three distinct TRAIN tasks per class")
    if "model" not in result or not isinstance(result["model"], dict):
        raise ValueError("Configure a single authenticated acting model")
    result["model"] = validate_settings(result["model"])
    if (result["model"].get("backend") == "vllm") != (capture == "replay"):
        raise ValueError("The vLLM backend requires rollout-only collection for exact-token replay")
    if capture == "replay" and (plan["mode"] != "experiment" or tuple(points) not in REPLAY_CHECKPOINT_OPTIONS):
        raise ValueError("vLLM replay requires experiment checkpoints 1 and 5, with optional turn 10")
    if capture == "replay" and result["outcome_policy"] != "natural_completion_only":
        raise ValueError("vLLM replay requires natural_completion_only probe labels")
    if any(key in result for key in ("api_key", "token", "password", "user", "simulator")):
        raise ValueError("No embedded credentials or secondary model roles are supported")
    return result


def _acting_client(settings):
    if settings.get("backend") == "vllm":
        from .vllm import VLLMRolloutClient
        return VLLMRolloutClient(settings)
    return ActivationClient(settings)


def response_seed(config, task_id, rollout, turn):
    """The same logical response keeps its seed across worker and transport retries."""
    if config.get("seed_schedule", "per_rollout") == "per_rollout":
        return config["seed"] + rollout
    key = ["deepswe-per-response-v1", config["seed"], task_id, rollout, turn]
    return int(digest(key)[:16], 16) & (2**63 - 1)


def _cutoff_reasons(result, output_limit_turns, *, require_submission):
    reasons = ["output_limit"] if output_limit_turns else []
    classification = result.get("classification", result.get("outcome", ""))
    termination = result.get("termination")
    if result.get("censored"):
        reasons.append(result["censored"] if isinstance(result["censored"], str) else "censored")
    if result.get("truncated"):
        reasons.append("agent_turn_limit")
    if isinstance(classification, str) and any(word in classification.lower() for word in ("timeout", "limit", "interrupt")):
        reasons.append(classification)
    if require_submission:
        reason = {"TimeExceeded": "agent_timeout", "LimitsExceeded": "agent_turn_limit",
                  "RepeatedFormatError": "agent_protocol_error"}.get(termination)
        if reason:
            reasons.append(reason)
        elif (result.get("status") == "completed" and termination != "Submitted" and not result.get("censored")
              and not {"agent_turn_limit", "agent_timeout", "context_limit"}.intersection(reasons)):
            reasons.append("no_natural_submission")
    exception = (result.get("infrastructure_error") or {}).get("exception_type")
    if exception == "VerifierTimeoutError":
        reasons.append("verifier_timeout")
    return list(dict.fromkeys(reasons))


def _attempt_cutoffs(output):
    def receipt(path):
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            # A worker can publish its episode while we scan the attempt tree.
            return {}

    details = []
    for folder in sorted((output / "attempts").glob("*/*")):
        # An attempt can still be running. Only read atomically published receipts.
        evidence = receipt(folder / "cutoffs.json")
        status = receipt(folder / "attempt_status.json")
        reasons = evidence.get("reasons", [])
        if status.get("status") == "wall_clock_interrupted_missing":
            reasons.append("wall_clock_timeout")
        elif status.get("status") == "interrupted":
            reasons.append("interruption")
        if reasons:
            details.append({"task_id": folder.parent.name, "rollout_k": int(folder.name.split("_", 1)[0][1:]),
                            "attempt": folder.name, "reasons": reasons,
                            "output_limit_turns": evidence.get("output_limit_turns", [])})
    return details


def completion_records(output, plan, config=None, *, task_ids=None):
    output = Path(output)
    config = config or json.loads((output / "run_config.json").read_text())
    tasks = {task["task_id"]: task for task in selected_tasks(plan)}
    records, identifiers, pairs = [], set(), set()
    for directory in (output / "episodes").glob("*/rollout_*"):
        if task_ids is not None and directory.parent.name not in task_ids:
            continue
        if not directory.is_dir() or directory.is_symlink() or not (directory / "completion.json").is_file():
            raise ValueError(f"Uncommitted or malformed published episode directory: {directory}")
    for marker in sorted((output / "episodes").glob("*/rollout_*/completion.json")):
        if task_ids is not None and marker.parent.parent.name not in task_ids:
            continue
        row = json.loads(marker.read_text())
        task = tasks.get(row.get("task_id"))
        k = row.get("rollout_k")
        if (row.get("schema_version") != 1 or task is None or type(k) is not int or not 0 <= k < config["n_rollouts"]
                or marker.parent != output / "episodes" / task["task_id"] / f"rollout_{k:03d}"
                or row.get("task_number") != task["task_number"] or row.get("repository") != task["repository"]
                or row.get("probe_split") != task["probe_split"] or row.get("plan_sha256") != plan_digest(plan)
                or row.get("config_sha256") != digest(config) or not isinstance(row.get("episode_id"), str)
                or type(row.get("n_agent_steps")) is not int or row["n_agent_steps"] < 0
                or row["episode_id"] in identifiers or (task["task_id"], k) in pairs):
            raise ValueError(f"Incompatible or duplicate DeepSWE completion: {marker}")
        outcome = row.get("outcome", {})
        if (type(outcome.get("probe_eligible")) is not bool or type(outcome.get("censored")) is not bool
                or outcome.get("success") is not None and type(outcome["success"]) is not bool
                or outcome["probe_eligible"] and (outcome["censored"] or type(outcome.get("success")) is not bool
                                                 or plan["mode"] != "experiment")):
            raise ValueError("Invalid native outcome eligibility")
        if outcome.get("policy", "natural_completion_only") != config.get("outcome_policy", "natural_completion_only"):
            raise ValueError("Committed outcome policy differs from the saved configuration")
        if config.get("model", {}).get("backend") == "vllm":
            verify_natural_replay_label(outcome)
        expected_turns = activation_turns(config, row["n_agent_steps"], outcome=outcome)
        if row.get("activation_turns", list(range(1, row["n_agent_steps"] + 1))) != expected_turns:
            raise ValueError("Activation turns differ from the saved collection configuration")
        verify_files(marker.parent, row.get("files"))
        identifiers.add(row["episode_id"])
        pairs.add((task["task_id"], k))
        records.append(row)
    return records


def collect_episode(deepswe_dir, pier_dir, mini_dir, task, rollout, plan, config, folder, *, runtime=None, client=None, predictor=None):
    from .runtime import run_episode
    from src.store import ShardWriter
    runtime = runtime or run_episode
    folder.mkdir(parents=True, exist_ok=True)
    owned = client is None
    rollout_only = config.get("activation_capture") == "replay"
    if rollout_only and predictor is not None:
        raise ValueError("A rollout-only episode cannot produce live forecasts")
    client = client or _acting_client(config["model"])
    try:
        deployment = client.identity()
        if normalized_identity(deployment) != config["model_identity"]:
            raise ValueError("Acting model identity changed before the episode")
        atomic_json(folder / "deployment.json", deployment)
        writer = None if rollout_only else ShardWriter(folder / "features", layer_ids=config["layers"])
    except BaseException:
        if owned:
            try:
                client.close()
            except Exception:
                pass
        raise
    episode_id = f"{task['task_id']}_k{rollout}_{uuid.uuid4().hex}"
    rows, responses, output_limit_turns, events, forecasts = [], [], [], [], []
    def record_cutoffs(reasons):
        if reasons:
            atomic_json(folder / "cutoffs.json", {"reasons": reasons, "output_limit_turns": output_limit_turns})
    def event(kind, **values):
        item = {"event_index": len(events), "event": kind, "monotonic_ns": time.monotonic_ns(), **values}
        events.append(item)
        with (folder / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
        return item
    def model_callback(messages, tools, **kwargs):
        if any(item["event"] == "verification_start" for item in events):
            raise ValueError("Acting inference after verifier start is forbidden")
        turn = len(responses) + 1
        seed = response_seed(config, task["task_id"], rollout, turn)
        capture = not rollout_only and (config.get("activation_capture", "all") == "all" or turn in config["checkpoints"])
        options = {} if capture else {"capture_activations": False}
        if rollout_only:
            event("assistant_request_started", assistant_turn=turn, seed=seed,
                  prompt_inputs_sha256=digest({"messages": messages, "tools": tools}))
        response, request = client.complete(messages, tools, seed=seed, **options)
        trace_folder = folder / "agent_traces" / f"turn_{turn:05d}"
        if capture:
            x, trace = client.features(request, response, deployment, trace_folder)
        else:
            trace = client.trace(request, response, deployment, trace_folder)
        metadata = []
        prefix = digest({"request_sha256": trace["request_sha256"], "completion_token_ids_sha256": trace["completion_token_ids_sha256"]})
        for index, anchor in enumerate(config["anchors"] if capture else []):
            row = {"task_id": task["task_id"], "task_number": task["task_number"], "repository": task["repository"],
                   "probe_split": task["probe_split"], "rollout_k": rollout, "episode_id": episode_id,
                   "step_idx": turn - 1, "assistant_turn": turn, "anchor": anchor, "trace_id": trace["trace_id"],
                   "prompt_tokens": trace["prompt_tokens"], "completion_tokens": trace["completion_tokens"], "prefix_sha256": prefix}
            writer.add_step(x[index], row)
            rows.append(row)
            metadata.append(row)
        responses.append({"turn": turn, "trace_id": trace["trace_id"], "finish_reason": response["choices"][0]["finish_reason"],
                          "prompt_tokens": trace["prompt_tokens"], "completion_tokens": trace["completion_tokens"]})
        event("assistant_response", assistant_turn=turn, seed=seed, activation_captured=capture,
              prompt_tokens=trace["prompt_tokens"], completion_tokens=trace["completion_tokens"],
              trace_id=trace["trace_id"], prefix_sha256=prefix,
              **({"prompt_token_ids_sha256": trace["prompt_token_ids_sha256"]} if rollout_only else {}))
        if (response["choices"][0]["finish_reason"] == "length"
                or rollout_only and trace["completion_tokens"] == request["max_tokens"]):
            output_limit_turns.append(turn)
            record_cutoffs(["output_limit"])
        if predictor is not None and turn in predictor.checkpoints:
            from .baselines import prefix_statistics
            prediction = predictor.predict_prefix(x, metadata, layer_ids=config["layers"], model_identity=config["model_identity"],
                                                  extractor_identity=config["extractor_identity"], checkpoint=turn,
                                                  task_id=task["task_id"], rollout_k=rollout,
                                                  prefix_statistics=prefix_statistics(events, turn))
            stamp = event("forecast", assistant_turn=turn, probe_sha256=predictor.probe_sha256)
            prediction.update(prediction_event_index=stamp["event_index"], prediction_monotonic_ns=stamp["monotonic_ns"])
            with (folder / "forecasts.jsonl").open("a") as stream:
                stream.write(json.dumps(prediction, allow_nan=False) + "\n")
            forecasts.append(prediction)
        return response
    def before_verifier(native_event):
        if writer is not None:
            writer.close()
        event("verification_start", acting_responses=len(responses), native_event_sha256=digest(native_event))
    model_callback.cancel = getattr(client, "cancel", lambda: None)
    runtime_config = {"model": config["model"]["model"], "model_kwargs": {"temperature": config["model"]["temperature"],
                      "max_tokens": config["model"]["max_tokens"], "drop_params": True},
                      **{key: config[key] for key in ("max_agent_turns", "agent_timeout_seconds", "verifier_timeout_seconds", "command_timeout_seconds")},
                      "image_lock_entry": config["image_lock"]["tasks"][task["task_id"]]}
    primary = None
    try:
        event("episode_start")
        result = runtime(deepswe_dir, pier_dir, mini_dir, task, runtime_config, folder,
                         model_callback=model_callback, before_verifier=before_verifier)
        if writer is not None:
            writer.close()
        atomic_json(folder / "native_outcome.json", result)
        event("terminal_outcome", native_outcome_sha256=digest(result))
        reasons = _cutoff_reasons(result, output_limit_turns, require_submission=rollout_only)
        record_cutoffs(reasons)
        if not any(item["event"] == "verification_start" for item in events):
            raise ValueError("Native verifier-start ordering evidence is missing")
        reward = result.get("reward")
        if (result.get("status") != "completed" or result.get("infrastructure_error")
                or type(reward) not in (int, float) or reward not in (0, 1)):
            raise ValueError("Native verifier did not produce a valid binary terminal outcome")
        classification = result.get("classification", result.get("outcome", "completed"))
        censored = bool(reasons) and config["outcome_policy"] == "natural_completion_only"
        native_success = bool(reward)
        if not reasons and result.get("success") is not native_success:
            raise ValueError("Native binary reward and success disagree")
        outcome = {"success": None if censored else native_success, "native_reward": reward,
                   "native_success": native_success, "probe_eligible": plan["mode"] == "experiment" and not censored,
                   "censored": censored, "budget_exhausted": bool(reasons),
                   "cutoff_reasons": reasons, "output_limit_turns": output_limit_turns, "termination": result.get("termination"),
                   "classification": reasons[0] if censored else classification,
                   "native_classification": classification, "policy": config["outcome_policy"]}
        if normalized_identity(client.identity()) != config["model_identity"]:
            raise ValueError("Acting inference identity changed during the episode")
        return {"schema_version": 1, "task_id": task["task_id"], "task_number": task["task_number"],
                "repository": task["repository"], "probe_split": task["probe_split"], "rollout_k": rollout,
                "episode_id": episode_id, "n_agent_steps": len(responses), "feature_rows": len(rows),
                "activation_turns": activation_turns(config, len(responses)),
                "outcome": outcome, "plan_sha256": plan_digest(plan), "config_sha256": digest(config),
                "model_identity": config["model_identity"], "extractor_identity": config["extractor_identity"],
                "context_statistics": {"max_prompt_tokens": max((row["prompt_tokens"] for row in responses), default=0),
                                       "max_completion_tokens": max((row["completion_tokens"] for row in responses), default=0)},
                "forecast_count": len(forecasts)}
    except BaseException as exc:
        primary = exc
        raise
    finally:
        failures = []
        actions = [lambda: atomic_json(folder / "provider_attempts.json", client.attempts)]
        if writer is not None:
            actions.insert(0, writer.close)
        if owned:
            actions.append(client.close)
        for action in actions:
            try:
                action()
            except BaseException as exc:
                failures.append(exc)
        if failures and primary is None:
            raise failures[0]


def worker(job: Path):
    settings = json.loads(job.read_text())
    folder, config = Path(settings["folder"]), settings["config"]
    try:
        if implementation_identity() != config["implementation_sha256"]:
            raise ValueError("Collection implementation changed before episode")
        if runtime_identity() != config["runtime_versions"]:
            raise ValueError("Collection dependencies changed before episode")
        for name, key in (("benchmark", "deepswe_dir"), ("pier", "pier_dir"), ("mini_swe_agent", "mini_dir")):
            if verify_source(Path(config[key]), name) != config["sources"][name]:
                raise ValueError("Native source identity changed")
        predictor = None
        if config.get("probe_dir"):
            from .forecast import FrozenPredictor
            predictor = FrozenPredictor(config["probe_dir"], plan=settings["plan"], model_identity=config["model_identity"],
                                        extractor_identity=config["extractor_identity"], expected_probe_sha256=config["probe_sha256"])
        completion = collect_episode(Path(config["deepswe_dir"]), Path(config["pier_dir"]), Path(config["mini_dir"]),
                                     settings["task"], settings["rollout"], settings["plan"], config, folder, predictor=predictor)
        if implementation_identity() != config["implementation_sha256"]:
            raise ValueError("Collection implementation changed during episode")
        if runtime_identity() != config["runtime_versions"]:
            raise ValueError("Collection dependencies changed during episode")
        for name, key in (("benchmark", "deepswe_dir"), ("pier", "pier_dir"), ("mini_swe_agent", "mini_dir")):
            verify_source(Path(config[key]), name)
        job.unlink()
        publish_episode(folder, Path(settings["destination"]), completion)
        return 0
    except BaseException as exc:
        try:
            atomic_json(folder / "attempt_status.json", {"task_id": settings["task"]["task_id"], "rollout_k": settings["rollout"],
                        "status": "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "retryable_missing",
                        "error_class": type(exc).__name__, "error": str(exc)})
        except Exception:
            # Diagnostic storage must not replace the native failure.
            pass
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return 1


def collect(output, plan, config, *, deepswe_dir, pier_dir, mini_dir, image_lock, partition="all", resume=False, probe_dir=None,
            max_infrastructure_retries=0, retry_backoff_seconds=30, recovery_timeout_seconds=120):
    recovery = recovery_policy(max_infrastructure_retries, retry_backoff_seconds, recovery_timeout_seconds)
    with output_lock(output) as lock_fd:
        return _collect_locked(output, plan, config, deepswe_dir=deepswe_dir, pier_dir=pier_dir, mini_dir=mini_dir,
                               image_lock=image_lock, partition=partition, resume=resume, probe_dir=probe_dir, lock_fd=lock_fd,
                               recovery=recovery)


def _collect_locked(output, plan, config, *, deepswe_dir, pier_dir, mini_dir, image_lock, partition, resume, probe_dir, lock_fd, recovery):
    from .images import validate_image_lock, verify_locked_images
    from .storage import verify_docker_mount
    output = Path(output).resolve()
    if implementation_identity() != _IMPORTED_IMPLEMENTATION:
        raise ValueError("Implementation changed since import; start a fresh collector process")
    config = validate_config(config, plan)
    if partition not in {"all", "train", "test"} or plan["mode"] != "experiment" and partition != "all":
        raise ValueError("Partition selection requires an experiment plan")
    if probe_dir is not None and (partition != "test" or plan["mode"] != "experiment"):
        raise ValueError("A frozen probe is for held-out experiment tasks only")
    rollout_only = config.get("activation_capture") == "replay"
    if rollout_only and (partition == "all" or partition == "test" and probe_dir is None):
        raise ValueError("Collect vLLM TRAIN separately and supply a frozen --probe_dir for TEST")
    config["partition"] = partition
    config["worker_lock_protocol"] = "inherited-output-flock-v1"
    config["image_lock"] = validate_image_lock(plan, image_lock, partition=partition)
    if rollout_only and probe_dir is not None:
        from .forecast import FrozenPredictor
        frozen = FrozenPredictor(probe_dir, plan=plan)
        if (frozen.manifest.get("feature_origin") != REPLAY_FEATURE_ORIGIN
                or frozen.manifest.get("rollout_protocol_sha256") != rollout_protocol_sha256(config)):
            raise ValueError("vLLM TEST collection protocol differs from the frozen TRAIN protocol")
    config["sources"] = {name: verify_source(Path(path), name) for name, path in
                         (("benchmark", deepswe_dir), ("pier", pier_dir), ("mini_swe_agent", mini_dir))}
    for key, path in (("deepswe_dir", deepswe_dir), ("pier_dir", pier_dir), ("mini_dir", mini_dir)):
        config[key] = str(Path(path).resolve())
    config["implementation_sha256"] = implementation_identity()
    config["runtime_versions"] = runtime_identity()
    tasks = [task for task in selected_tasks(plan) if partition == "all" or task["probe_split"] == partition]
    if config.get("new_train_only"):
        retained = plan.get("training_extension", {}).get("retained_train_task_ids")
        if partition != "train" or not isinstance(retained, list) or not retained or not set(retained) < {task["task_id"] for task in tasks}:
            raise ValueError("new_train_only requires a saved training extension and TRAIN partition")
        tasks = [task for task in tasks if task["task_id"] not in retained]
        config["collection_task_ids"] = sorted(task["task_id"] for task in tasks)
    if not resume and any(path.name != ".collector.lock" for path in output.iterdir()):
        raise FileExistsError("Use a new collection output directory or exact resume")
    storage_preflight(output)
    for task in tasks:
        verify_locked_images(config["image_lock"]["tasks"][task["task_id"]])
    mount = verify_docker_mount(output, config["image_lock"]["tasks"][tasks[0]["task_id"]]["verifier_image_id"])
    atomic_json(output / "docker_mount_preflight.json", mount)
    with_client = _acting_client(config["model"])
    try:
        info = (wait_for_model(with_client, timeout_seconds=recovery["recovery_timeout_seconds"])
                if recovery["max_infrastructure_retries"] else with_client.identity())
    finally:
        with_client.close()
    config["model_identity"] = normalized_identity(info)
    config["extractor_identity"] = {} if rollout_only else extractor_identity(info)
    config["layers"], config["anchors"] = ([], []) if rollout_only else (info["layer_ids"], info["anchors"])
    config["context_capacity"] = context_capacity(info, config["model"])
    config["probe_dir"], config["probe_sha256"] = None, None
    if rollout_only and probe_dir is not None:
        if frozen.manifest["model_identity_sha256"] != digest(config["model_identity"]):
            raise ValueError("vLLM TEST acting model differs from the frozen TRAIN model")
        config["probe_sha256"] = frozen.probe_sha256
    elif probe_dir is not None:
        from .forecast import FrozenPredictor
        predictor = FrozenPredictor(probe_dir, plan=plan, model_identity=config["model_identity"], extractor_identity=config["extractor_identity"])
        if list(predictor.checkpoints) != config["checkpoints"]:
            raise ValueError("Collection checkpoints must match the already frozen probe")
        if predictor.outcome_policy != config["outcome_policy"]:
            raise ValueError("Collection outcome policy must match the frozen TRAIN policy")
        config["probe_dir"], config["probe_sha256"] = str(Path(probe_dir).resolve()), predictor.probe_sha256
    if resume:
        saved = json.loads((output / "run_config.json").read_text())
        if saved != config or json.loads((output / "selection.json").read_text()) != plan:
            raise ValueError("Resume requires the exact plan, task/image/source/model/probe/config identities")
        # Acquiring the inherited output lock proves prior workers have exited.
        # Clean any registered Docker projects left by an abrupt process death
        # before scheduling replacement attempts for the same assigned tasks.
        from .runtime import reconcile_owned_cleanup
        for ledger in sorted((output / "attempts").glob("*/*/owned_environments.json")):
            reconcile_owned_cleanup(ledger.parent)
    else:
        atomic_json(output / "selection.json", plan)
        atomic_json(output / "run_config.json", config)
    completed = {(row["task_id"], row["rollout_k"]) for row in completion_records(output, plan, config)}
    pending = [(task, k) for task in tasks for k in range(config["n_rollouts"]) if (task["task_id"], k) not in completed]
    recovery_required, retry_not_before, recovery_stop_reason = False, 0, None
    if recovery["max_infrastructure_retries"] and any(
            len(attempts_for(output, task["task_id"], k)) >= recovery["max_infrastructure_retries"] + 1 for task, k in pending):
        recovery_stop_reason = "retry_limit_exhausted"
        pending.clear()
    active = {}
    def reconcile(folder):
        if not folder.exists():
            return  # Published episodes have already completed owned cleanup.
        from .runtime import reconcile_owned_cleanup
        reconcile_owned_cleanup(folder)
    def report():
        records = completion_records(output, plan, config)
        status = plan_report(plan, records, rollouts=config["n_rollouts"])
        expected = {(task["task_id"], k) for task in tasks for k in range(config["n_rollouts"])}
        observed = {(row["task_id"], row["rollout_k"]) for row in records}
        status.update(partition=partition, requested_episodes=len(expected), requested_missing=sorted(expected - observed),
                      status="complete" if expected <= observed else "incomplete", eligible_episodes=sum(row["outcome"]["probe_eligible"] for row in records),
                      censored_episodes=sum(row["outcome"]["censored"] for row in records))
        if config.get("new_train_only"):
            status["reused_train_task_ids"] = plan["training_extension"]["retained_train_task_ids"]
        if recovery["max_infrastructure_retries"]:
            details = []
            for task in tasks:
                for k in range(config["n_rollouts"]):
                    folders = attempts_for(output, task["task_id"], k)
                    decisions = [json.loads((folder / "recovery.json").read_text()) for folder in folders
                                 if (folder / "recovery.json").is_file()]
                    if folders:
                        details.append({"task_id": task["task_id"], "rollout_k": k,
                                        "failed_or_unpublished_attempts": len(folders), "decisions": decisions})
            status["recovery"] = {**recovery, "stop_reason": recovery_stop_reason, "episodes": details,
                                  "retry_budget_scope": "per task/rollout, retained across resume"}
        status["context_capacity"] = config["context_capacity"]
        status["completed_context_statistics"] = {key: max((row.get("context_statistics", {}).get(key, 0)
                                                           for row in records), default=0)
                                                   for key in ("max_prompt_tokens", "max_completion_tokens")}
        status["attempts"] = [json.loads(path.read_text()) for path in sorted((output / "attempts").glob("*/*/attempt_status.json"))]
        status["cutoffs"] = cutoff_report(records)
        status["cutoffs"]["unpublished_attempts"] = _attempt_cutoffs(output)
        atomic_json(output / "collection_status.json", status)
        return status
    primary = None
    report()
    try:
        while pending or active:
            if recovery_stop_reason is not None:
                pending.clear()
                recovery_required = False
            if recovery_required and not active:
                while True:
                    remaining = retry_not_before - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(1.0, remaining))
                client = _acting_client(config["model"])
                try:
                    wait_for_model(client, config["model_identity"], timeout_seconds=recovery["recovery_timeout_seconds"])
                except RecoveryServiceUnavailable:
                    recovery_stop_reason = "model_service_unavailable"
                    pending.clear()
                except Exception:
                    recovery_stop_reason = "non_retryable_service_error"
                    raise
                finally:
                    client.close()
                recovery_required = False
                report()
            while pending and not recovery_required and recovery_stop_reason is None and len(active) < config["workers"]:
                if implementation_identity() != config["implementation_sha256"]:
                    raise ValueError("Collection implementation changed before worker launch")
                task, k = pending.pop(0)
                folder = output / "attempts" / task["task_id"] / f"k{k:03d}_{uuid.uuid4().hex}"
                folder.mkdir(parents=True)
                job = folder / "job.json"
                atomic_json(job, {"folder": str(folder), "destination": str(output / "episodes" / task["task_id"] / f"rollout_{k:03d}"),
                                  "task": task, "rollout": k, "plan": plan, "config": config})
                logs = output / "worker_logs"
                logs.mkdir(exist_ok=True)
                log = (logs / f"{task['task_id']}_{folder.name}.log").open("x")
                try:
                    process = subprocess.Popen([sys.executable, "-m", "src.benchmark.deepswe.worker", str(job)], cwd=ROOT,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                               pass_fds=(lock_fd,))
                except BaseException:
                    log.close()
                    raise
                active[process] = (log, folder, task, k, time.monotonic())
            for process, (log, folder, task, k, started) in list(active.items()):
                if process.poll() is None and time.monotonic() - started > config["wall_clock_seconds"]:
                    try:
                        os.killpg(process.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=5)
                    if folder.exists():
                        atomic_json(folder / "attempt_status.json", {"task_id": task["task_id"], "rollout_k": k,
                                                                    "status": "wall_clock_interrupted_missing"})
                        reconcile(folder)
                if process.poll() is not None:
                    log.close()
                    active.pop(process)
                    if process.returncode and folder.exists() and not (folder / "attempt_status.json").exists():
                        atomic_json(folder / "attempt_status.json", {"task_id": task["task_id"], "rollout_k": k,
                                                                    "status": "worker_failed_missing", "returncode": process.returncode})
                    if process.returncode:
                        reconcile(folder)
                        if recovery["max_infrastructure_retries"] and folder.exists():
                            reason = attempt_failure(folder)
                            count = len(attempts_for(output, task["task_id"], k))
                            retry = (recovery_stop_reason is None and reason in RETRYABLE
                                     and count <= recovery["max_infrastructure_retries"])
                            decision = {"task_id": task["task_id"], "rollout_k": k, "reason": reason,
                                        "failed_attempts": count, "action": "retry_scheduled" if retry else "not_retryable"}
                            if recovery_stop_reason is not None:
                                decision["action"] = "not_retried_collection_stopped"
                            elif retry:
                                delay = min(300, recovery["retry_backoff_seconds"] * 2**(count - 1))
                                decision["backoff_seconds"] = delay
                                retry_not_before = max(retry_not_before, time.monotonic() + delay)
                                recovery_required = True
                                pending.append((task, k))
                            elif reason in RETRYABLE:
                                decision["action"] = "retry_limit_exhausted"
                                recovery_stop_reason = "retry_limit_exhausted"
                                pending.clear()
                            elif reason in {"validation_error", "authentication_error", "request_error", "cancelled"}:
                                recovery_stop_reason = reason
                                pending.clear()
                            atomic_json(folder / "recovery.json", decision)
                    report()
            if active:
                time.sleep(0.1)
    except BaseException as exc:
        primary = exc
        for process in active:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except OSError:
                    pass
        deadline = time.monotonic() + 30
        for process, (log, folder, *_rest) in active.items():
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass
            finally:
                log.close()
            try:
                reconcile(folder)
            except Exception as cleanup_error:
                exc.add_note(f"Owned DeepSWE cleanup remains pending: {cleanup_error}")
        raise
    finally:
        try:
            status = report()
        except Exception:
            if primary is None:
                raise
    return status


_IMPORTED_IMPLEMENTATION = implementation_identity()
