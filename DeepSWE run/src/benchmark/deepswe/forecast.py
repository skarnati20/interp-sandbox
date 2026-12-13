"""Frozen checkpoint probes: fit on terminal TRAIN labels, predict before grading.

An example is the selected layer/anchor at exactly one assistant turn. Its
hidden state already contains the preceding context; no later turn is pooled
into a prediction. Outcomes remain in completion records, never feature rows.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.probe.probes.linear_probe import LinearProbe
from src.store import ActivationDataset
from .common import (REPLAY_CHECKPOINT_OPTIONS, REPLAY_CHECKPOINTS, REPLAY_FEATURE_ORIGIN, REPLAY_PRIMARY_CHECKPOINTS,
                     activation_turns, cutoff_report, rollout_protocol_sha256, verify_natural_replay_label)
from .baselines import FEATURES, fit_baselines, predict_baselines, prefix_statistics, validate_baselines

DEFAULT_CHECKPOINTS = (1, 5, 10, 25, 50, 75)
_ROW_FIELDS = {"task_id", "task_number", "repository", "probe_split", "rollout_k", "episode_id",
               "step_idx", "assistant_turn", "anchor", "trace_id", "prompt_tokens", "completion_tokens", "prefix_sha256"}
_PUBLIC_MODEL_FIELDS = {"model", "model_revision", "resolved_model_revision", "tokenizer", "tokenizer_revision",
                        "resolved_tokenizer_revision", "model_type", "text_model_type", "hidden_size",
                        "num_hidden_layers", "chat_template_sha256", "tokenizer_sha256", "context_limit",
                        "max_new_tokens", "inference_code_sha256", "model_source_sha256", "checkpoint_manifest_sha256",
                        "backend", "vllm_version"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _plan(value):
    from .plans import load_plan, plan_digest, selected_tasks
    plan = load_plan(value) if isinstance(value, (str, Path)) else value
    tasks = selected_tasks(plan)
    if plan.get("mode") != "experiment" or not {"train", "test"} <= {task.get("probe_split") for task in tasks}:
        raise ValueError("Forecasts require a saved experiment with TRAIN and held-out TEST tasks")
    return plan, {task["task_id"]: task for task in tasks}, plan_digest(plan)


def _checkpoints(values):
    if (not isinstance(values, (list, tuple)) or not values or any(type(value) is not int or value < 1 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("Checkpoints must be distinct positive one-based assistant turns")
    return tuple(sorted(values))


def _identity(value, name):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"A nonempty {name} is required")
    return _digest(value)


def _vector_hash(value):
    return hashlib.sha256(np.asarray(value, dtype="<f4").tobytes()).hexdigest()


def _prevalence_baseline(checkpoint, episodes):
    """Freeze a constant from TRAIN labels, giving each task total weight one."""
    counts = Counter(item["task_id"] for item in episodes)
    if not episodes or any(type(item.get("success")) is not int or item["success"] not in (0, 1) for item in episodes):
        raise ValueError("TRAIN prevalence requires binary labeled source episodes")
    weights = np.asarray([1 / counts[item["task_id"]] for item in episodes])
    p_success = float(np.average([item["success"] for item in episodes], weights=weights))
    evidence = {"checkpoint": checkpoint, "label_target": "verifier_success", "episodes": episodes,
                "weighting": "equal task weight; equal eligible checkpoint rollouts within each task"}
    baseline = {"source": "checkpoint_completed_eligible_train", "weighting": evidence["weighting"],
            "p_failure": 1 - p_success, "p_success": p_success, "train_tasks": len(counts), "train_episodes": len(episodes),
            "class_counts": {"success": sum(item["success"] == 1 for item in episodes),
                             "failure": sum(item["success"] == 0 for item in episodes)},
            "source_episodes_sha256": _digest(evidence), "task_ids": sorted(counts)}
    return {**baseline, "baseline_sha256": _digest(baseline)}


def _frozen_train_baseline(manifest, checkpoint):
    """Recompute baseline evidence from the frozen TRAIN assignment and labels."""
    train = set(manifest["train_task_ids"])
    if train & set(manifest["test_task_ids"]):
        raise ValueError("Frozen baseline TRAIN/TEST assignments overlap")
    labels, steps, pairs = {}, {}, set()
    for episode in manifest["observed_train_episodes"]:
        key = (episode.get("task_id"), episode.get("rollout_k"), episode.get("episode_id"))
        if (key[0] not in train or key in labels or key[:2] in pairs
                or type(key[1]) is not int or key[1] < 0 or not isinstance(key[2], str) or not key[2]
                or type(episode.get("success")) is not int or episode["success"] not in (0, 1)
                or type(episode.get("n_agent_steps")) is not int or episode["n_agent_steps"] < 0):
            raise ValueError("Invalid frozen TRAIN baseline label source")
        labels[key] = episode["success"]
        steps[key] = episode["n_agent_steps"]
        pairs.add(key[:2])
    info = manifest["checkpoint_models"][str(checkpoint)]
    episodes, seen = [], set()
    for sample in info["source_samples"]:
        key = (sample.get("task_id"), sample.get("rollout_k"), sample.get("episode_id"))
        if key not in labels or key in seen or sample.get("assistant_turn") != checkpoint or steps[key] < checkpoint:
            raise ValueError("Invalid frozen checkpoint TRAIN baseline source")
        seen.add(key)
        episodes.append({"task_id": key[0], "rollout_k": key[1], "episode_id": key[2], "success": labels[key]})
    expected = _prevalence_baseline(checkpoint, episodes)
    if (type(info.get("samples")) is not int or info["samples"] != len(episodes)
            or not all(expected["class_counts"].values())
            or _canonical(info.get("class_counts")) != _canonical({"0": expected["class_counts"]["failure"], "1": expected["class_counts"]["success"]})
            or info.get("labels_sha256") != hashlib.sha256(np.asarray([item["success"] for item in episodes], dtype="<i8").tobytes()).hexdigest()
            or _canonical(info.get("train_prevalence_baseline")) != _canonical(expected)):
        raise ValueError("Frozen TRAIN baseline prevalence/counts/source digest are inconsistent")
    return expected


def _frozen_prefix_baselines(manifest, checkpoint):
    info = manifest["checkpoint_models"][str(checkpoint)]
    if "prefix_baselines" not in info:
        return {"status": "unavailable_legacy_frozen_probe", "models": {}}
    labels = {(item["task_id"], item["rollout_k"], item["episode_id"]): item["success"]
              for item in manifest["observed_train_episodes"]}
    episodes = [{**{key: sample[key] for key in ("task_id", "rollout_k", "episode_id")},
                 "success": labels[(sample["task_id"], sample["rollout_k"], sample["episode_id"])],
                 "prefix_statistics": sample.get("prefix_statistics")} for sample in info["source_samples"]]
    return validate_baselines(info["prefix_baselines"], episodes)


def _prefix_journal(directory, completion):
    if "events.jsonl" not in completion["files"]:
        return None
    content = _safe_file(directory, "events.jsonl").read_bytes()
    if hashlib.sha256(content).hexdigest() != completion["files"]["events.jsonl"]:
        raise ValueError("Committed prefix journal hash mismatch")
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def _validate_row(row, task, *, rollout=None, episode_id=None, maximum=None):
    if not isinstance(row, dict) or set(row) != _ROW_FIELDS:
        raise ValueError("Activation metadata must contain exactly the outcome-free prefix fields")
    for key in ("task_id", "task_number", "repository", "probe_split"):
        if row[key] != task[key]:
            raise ValueError(f"Activation {key} differs from the saved task assignment")
    if (type(row["task_number"]) is not int or type(row["rollout_k"]) is not int or row["rollout_k"] < 0
            or rollout is not None and row["rollout_k"] != rollout
            or not isinstance(row["episode_id"], str) or not row["episode_id"]
            or episode_id is not None and row["episode_id"] != episode_id):
        raise ValueError("Activation rollout/episode identity is inconsistent")
    if (type(row["step_idx"]) is not int or row["step_idx"] < 0
            or type(row["assistant_turn"]) is not int or row["assistant_turn"] != row["step_idx"] + 1
            or maximum is not None and row["assistant_turn"] > maximum):
        raise ValueError("Activation row contains a future or invalid assistant turn")
    if (not isinstance(row["anchor"], str) or not row["anchor"]
            or not isinstance(row["trace_id"], str) or not row["trace_id"]
            or type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 1
            or type(row["completion_tokens"]) is not int or row["completion_tokens"] < 0
            or not isinstance(row["prefix_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["prefix_sha256"])):
        raise ValueError("Invalid prefix token, trace, anchor, or digest metadata")


def _array(value, metadata, layer_ids):
    x = np.asarray(value)
    if (x.ndim != 3 or x.shape[0] != len(metadata) or not x.shape[0] or x.shape[2] < 1
            or not isinstance(layer_ids, list) or x.shape[1] != len(layer_ids)
            or any(type(layer) is not int or layer < 0 for layer in layer_ids)
            or len(set(layer_ids)) != len(layer_ids) or x.dtype.kind != "f" or not np.isfinite(x).all()):
        raise ValueError("Expected finite activation features [rows, layers, hidden] and matching metadata/layer IDs")
    return x


def _selected_vector(x, rows, layers, *, layer, anchor, checkpoint):
    if layer not in layers:
        raise ValueError(f"Configured forecast layer {layer} is missing")
    selected = [index for index, row in enumerate(rows) if row["assistant_turn"] == checkpoint and row["anchor"] == anchor]
    if len(selected) != 1:
        raise ValueError(f"Checkpoint {checkpoint} requires exactly one {anchor} activation")
    index = selected[0]
    with np.errstate(over="ignore"):
        vector = np.asarray(x[index, layers.index(layer)], dtype=np.float32).copy()
    if not np.isfinite(vector).all():
        raise ValueError("Selected activation cannot be represented as finite float32 features")
    return vector, rows[index]


def _safe_file(directory, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Invalid relative input path")
    path = directory / relative
    if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(directory.resolve())
            or any((directory / parent).is_symlink() for parent in Path(relative).parents if parent != Path("."))):
        raise ValueError(f"Input file is absent, a symlink, or escapes its episode: {relative}")
    return path


def _verified_episode(directory, task, plan_hash, config_hash):
    completion = _read_json(_safe_file(directory, "completion.json"))
    for key in ("task_id", "task_number", "repository", "probe_split"):
        if completion.get(key) != task[key]:
            raise ValueError(f"Committed {key} differs from the saved task assignment")
    rollout = completion.get("rollout_k")
    if (type(rollout) is not int or rollout < 0 or directory.name != f"rollout_{rollout:03d}"
            or directory.parent.name != task["task_id"] or completion.get("plan_sha256") != plan_hash
            or completion.get("config_sha256") != config_hash
            or not isinstance(completion.get("episode_id"), str) or not completion["episode_id"]):
        raise ValueError("Invalid committed episode/plan/config identity")
    files = completion.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Committed episode requires an input hash manifest")
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file() and path != directory / "completion.json"}
    if set(files) != actual or any(path.is_symlink() for path in directory.rglob("*")):
        raise ValueError("Committed file manifest does not cover exactly the episode files")
    for relative, expected in files.items():
        if _hash_file(_safe_file(directory, relative)) != expected:
            raise ValueError(f"Committed input hash mismatch: {relative}")
    return completion


def _episode_features(directory, completion, task, config=None):
    turns = completion.get("activation_turns", list(range(1, completion["n_agent_steps"] + 1)))
    if (not isinstance(turns, list)
            or any(type(turn) is not int or not 1 <= turn <= completion["n_agent_steps"] for turn in turns)
            or turns != sorted(set(turns))
            or config is not None and turns != activation_turns(config, completion["n_agent_steps"], outcome=completion["outcome"])):
        raise ValueError("Activation turns differ from the saved capture schedule")
    rows, arrays, layer_ids = [], [], None
    features = sorted((directory / "features").glob("feat.shard*.npz"))
    metas = set((directory / "features").glob("meta.shard*.jsonl"))
    for path in features:
        meta = path.with_name(path.name.replace("feat.", "meta.").replace(".npz", ".jsonl"))
        if meta not in metas:
            raise ValueError("Activation shard is missing its metadata pair")
        metas.remove(meta)
        records = [json.loads(line) for line in meta.read_text().splitlines() if line.strip()]
        with np.load(path, allow_pickle=False) as archive:
            layers = archive["layer_ids"].tolist()
            x = _array(archive["X"], records, layers)
            if layer_ids is not None and layers != layer_ids:
                raise ValueError("Activation layers differ across shards")
            layer_ids = layers
            arrays.append(x.copy())
        for row in records:
            _validate_row(row, task, rollout=completion["rollout_k"], episode_id=completion["episode_id"], maximum=completion["n_agent_steps"])
        rows.extend(records)
    if metas or len(rows) != completion.get("feature_rows"):
        raise ValueError("Committed activation row count or shard pairing mismatch")
    if len({(row["step_idx"], row["anchor"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate activation step/anchor")
    anchors = config["anchors"] if config is not None else {row["anchor"] for row in rows}
    if {(row["step_idx"], row["anchor"]) for row in rows} != {
            (turn - 1, anchor) for turn in turns for anchor in anchors}:
        raise ValueError("Incomplete activation step/anchor coverage")
    if not arrays:
        return None, [], []
    return np.concatenate(arrays), rows, layer_ids


def _outcome(record):
    outcome = record.get("outcome")
    if not isinstance(outcome, dict) or type(outcome.get("censored")) is not bool or type(outcome.get("probe_eligible")) is not bool:
        raise ValueError("Outcome must explicitly identify eligibility and censoring")
    if (outcome["censored"] and outcome["probe_eligible"]
            or outcome.get("success") is not None and type(outcome["success"]) is not bool
            or not isinstance(outcome.get("classification"), str) or not outcome["classification"]):
        raise ValueError("Contradictory or malformed native outcome eligibility")
    if (record.get("model_identity") or {}).get("backend") == "vllm":
        verify_natural_replay_label(outcome)
    if outcome["censored"]:
        return "censored", None
    if not outcome["probe_eligible"]:
        return "ineligible", None
    if (type(outcome.get("success")) is not bool or not isinstance(outcome.get("classification"), str)
            or not outcome["classification"] or "infra" in outcome["classification"].lower()):
        raise ValueError("Eligible terminal outcomes require a native binary success label")
    return "eligible", int(outcome["success"])


def freeze_probe(plan_path, collection_dir, output_dir, *, layer: int, anchor="post_gen",
                 checkpoints=DEFAULT_CHECKPOINTS, c_reg=1.0, max_iter=1000, cross_validation=None):
    """Fit existing LinearProbe only on verified, eligible, completed TRAIN tasks."""
    plan, tasks, plan_hash = _plan(plan_path)
    saved_cv = plan.get("cross_validation")
    if saved_cv is not None and cross_validation is not None and saved_cv != cross_validation:
        raise ValueError("CV settings differ from the frozen experiment plan")
    cv_settings = saved_cv if saved_cv is not None else cross_validation
    if cv_settings is not None:
        from .cross_validation import validate_settings
        cv_settings = validate_settings(cv_settings)
    checkpoints = _checkpoints(checkpoints)
    if (type(layer) is not int or layer < 0 or not isinstance(anchor, str) or not anchor
            or type(c_reg) not in (int, float) or not math.isfinite(c_reg) or c_reg <= 0
            or type(max_iter) is not int or max_iter < 1):
        raise ValueError("Invalid forecast layer, anchor, or LinearProbe hyperparameters")
    collection_dir, output_dir = Path(collection_dir), Path(output_dir)
    common = {name: _safe_file(collection_dir, name).read_bytes() for name in ("selection.json", "run_config.json")}
    if json.loads(common["selection.json"]) != plan:
        raise ValueError("Collection selection differs from the saved experiment plan")
    config = json.loads(common["run_config.json"])
    if not isinstance(config, dict):
        raise ValueError("Collection run configuration must be an object")
    config_hash = _digest(config)
    policy = config.get("outcome_policy", "natural_completion_only")
    if policy not in ("natural_completion_only", "native_verifier"):
        raise ValueError("Unknown training outcome policy")
    if type(config.get("n_rollouts")) is not int or config["n_rollouts"] < 1:
        raise ValueError("Collection requires a positive n_rollouts")
    if config.get("activation_capture") == "replay":
        raise ValueError("Extract the vLLM rollout activations before fitting the probe")
    replay = config.get("feature_origin") == REPLAY_FEATURE_ORIGIN
    boundary = config.get("prefix_boundary", "response")
    if replay and (checkpoints not in REPLAY_CHECKPOINT_OPTIONS or list(checkpoints) != config["checkpoints"]
                   or anchor != "pre_gen" or layer != 32 or boundary != "request"):
        raise ValueError("Use the saved replay checkpoints with layer 32 pre_gen")
    if replay and policy != "natural_completion_only":
        raise ValueError("The replay experiment requires natural_completion_only probe labels")
    if replay and config.get("partition") != "train":
        raise ValueError("Freeze the replay probe from a separate TRAIN collection")
    samples = {checkpoint: [] for checkpoint in checkpoints}
    observed, excluded, present_pairs, inputs, identities, public_model = [], [], set(), {}, None, None
    train_cutoffs = []
    for name in ("selection.json", "run_config.json"):
        inputs[name] = hashlib.sha256(common[name]).hexdigest()
    if (collection_dir / "training_sources.json").exists():
        inputs["training_sources.json"] = _hash_file(_safe_file(collection_dir, "training_sources.json"))
    # Deliberately do not enumerate or open held-out episode directories here.
    for task in tasks.values():
        if task["probe_split"] != "train":
            continue
        for marker in sorted((collection_dir / "episodes" / task["task_id"]).glob("rollout_*/completion.json")):
            directory = marker.parent
            marker_hash = _hash_file(_safe_file(directory, "completion.json"))
            record = _verified_episode(directory, task, plan_hash, config_hash)
            if record["rollout_k"] >= config["n_rollouts"]:
                raise ValueError("Committed TRAIN rollout is outside the run configuration")
            if type(record.get("n_agent_steps")) is not int or record["n_agent_steps"] < 0:
                raise ValueError("Invalid completed assistant-turn count")
            sample_id = {"task_id": task["task_id"], "rollout_k": record["rollout_k"], "episode_id": record["episode_id"]}
            pair = (task["task_id"], record["rollout_k"])
            if pair in present_pairs:
                raise ValueError("Duplicate TRAIN task/rollout")
            present_pairs.add(pair)
            # Exclusion evidence is part of the frozen input identity too.
            for name in ["completion.json", *record["files"]]:
                path = _safe_file(directory, name)
                inputs[path.relative_to(collection_dir).as_posix()] = marker_hash if name == "completion.json" else record["files"][name]
            status, success = _outcome(record)
            if record["outcome"].get("cutoff_reasons") or status == "censored":
                train_cutoffs.append(record)
            if record["outcome"].get("policy", "natural_completion_only") != policy:
                raise ValueError("TRAIN outcome policy differs from the collection configuration")
            if status != "eligible":
                excluded.append({**sample_id, "status": status, "reason": record["outcome"]["classification"],
                                 "n_agent_steps": record["n_agent_steps"]})
                continue
            identity = (_identity(record.get("model_identity"), "model_identity"),
                        _identity(record.get("extractor_identity"), "extractor_identity"))
            if identities is not None and identity != identities:
                raise ValueError("TRAIN model/extractor identities differ")
            identities = identity
            public_model = {key: value for key, value in record["model_identity"].items()
                            if key in _PUBLIC_MODEL_FIELDS and (type(value) in (str, bool, int, float) or value is None)}
            x, rows, layers = _episode_features(directory, record, task, config)
            journal = _prefix_journal(directory, record)
            observed.append({**sample_id, "n_agent_steps": record["n_agent_steps"], "success": success})
            for checkpoint in checkpoints:
                # Hold the TRAIN examples fixed for the primary comparison.
                minimum_turn = max(REPLAY_PRIMARY_CHECKPOINTS[-1], checkpoint) if replay else checkpoint
                if record["n_agent_steps"] < minimum_turn:
                    continue
                if x is None:
                    raise ValueError("A TRAIN episode reaching a checkpoint has no activation features")
                vector, row = _selected_vector(x, rows, layers, layer=layer, anchor=anchor, checkpoint=checkpoint)
                samples[checkpoint].append((vector, success, {**sample_id, "assistant_turn": checkpoint,
                                                              "feature_sha256": _vector_hash(vector), "prefix_sha256": row["prefix_sha256"],
                                                              "prefix_statistics": prefix_statistics(journal, checkpoint, boundary=boundary) if journal is not None else None}))
    if not observed:
        if excluded:
            raise ValueError(f"No eligible completed TRAIN episodes; excluded {len(excluded)} censored/ineligible episodes")
        raise ValueError("No completed TRAIN episodes are available")
    if cv_settings is not None:
        missing = [(task["task_id"], k) for task in tasks.values() if task["probe_split"] == "train"
                   for k in range(config["n_rollouts"]) if (task["task_id"], k) not in present_pairs]
        if missing:
            raise ValueError(f"CV requires collection of every assigned TRAIN episode; missing {len(missing)}: {missing}")
    replay_coverage = {}
    if replay:
        minimum = config.get("min_train_tasks_per_class", 3)
        if type(minimum) is not int or minimum < 3:
            raise ValueError("vLLM replay requires at least three distinct TRAIN tasks per class")
        for checkpoint, examples in list(samples.items()):
            distinct = {label: len({row["task_id"] for _, y, row in examples if y == label}) for label in (0, 1)}
            ready = min(distinct.values()) >= minimum
            replay_coverage[str(checkpoint)] = {"status": "ready" if ready else "insufficient_train_coverage",
                                                "distinct_tasks_per_class": distinct, "min_train_tasks_per_class": minimum}
            if not ready:
                if checkpoint in REPLAY_PRIMARY_CHECKPOINTS:
                    raise ValueError(f"Insufficient distinct TRAIN tasks per class at turn 5: {distinct}; minimum {minimum}")
                del samples[checkpoint]
        later = REPLAY_CHECKPOINTS[-1]
        if later in samples:
            matched_ids = {(row["task_id"], row["rollout_k"]) for _, _, row in samples[later]}
            for turn in REPLAY_PRIMARY_CHECKPOINTS:
                samples[turn] = [(vector, label, row) for vector, label, row in samples[turn]
                                 if (row["task_id"], row["rollout_k"]) in matched_ids]
    untrainable = []
    for checkpoint, examples in samples.items():
        counts = Counter(label for _, label, _ in examples)
        if set(counts) != {0, 1}:
            untrainable.append(f"Checkpoint {checkpoint} needs nonempty TRAIN features with both success classes "
                               f"(samples={len(examples)}, class_counts={{0: {counts[0]}, 1: {counts[1]}}}, "
                               f"early_completed={len(observed) - len(examples)})")
    if untrainable:
        raise ValueError("; ".join(untrainable))
    cv_report = None
    if cv_settings is not None:
        from .cross_validation import select_regularization
        c_reg, cv_report = select_regularization(samples, cv_settings, max_iter=max_iter)
    weights, checkpoint_info, hidden_size = {}, {}, None
    for checkpoint, examples in samples.items():
        vectors, labels, source = zip(*examples)
        if len({vector.shape for vector in vectors}) != 1:
            raise ValueError("TRAIN activation dimensions differ")
        x, y = np.stack(vectors), np.asarray(labels, dtype=np.int64)
        if hidden_size is not None and x.shape[1] != hidden_size:
            raise ValueError("TRAIN activation dimensions differ across checkpoints")
        hidden_size = x.shape[1]
        probe = LinearProbe(c_reg=c_reg, max_iter=max_iter)
        probe.fit(ActivationDataset(x, y, [layer], pd.DataFrame(list(source))))
        for key, value in (("mean", probe.scaler.mean_), ("scale", probe.scaler.scale_),
                           ("coef", probe.classifier.coef_[0]), ("intercept", probe.classifier.intercept_)):
            weights[f"{key}_{checkpoint}"] = value
        checkpoint_info[str(checkpoint)] = {"samples": len(examples), "class_counts": {str(label): int((y == label).sum()) for label in (0, 1)},
                                             "source_samples": list(source),
                                             "early_completed_train_episodes": sum(row["n_agent_steps"] < checkpoint for row in observed),
                                             "feature_matrix_sha256": _vector_hash(x), "labels_sha256": hashlib.sha256(y.astype("<i8").tobytes()).hexdigest()}
        labeled = [{"task_id": sample["task_id"], "rollout_k": sample["rollout_k"], "episode_id": sample["episode_id"], "success": int(label)}
                   for sample, label in zip(source, labels)]
        checkpoint_info[str(checkpoint)]["train_prevalence_baseline"] = _prevalence_baseline(checkpoint, labeled)
        checkpoint_info[str(checkpoint)]["prefix_baselines"] = fit_baselines(
            [{**item, "prefix_statistics": sample["prefix_statistics"]} for item, sample in zip(labeled, source)],
            c_reg=c_reg, max_iter=max_iter)
    # Recheck observed bytes before sealing: a concurrent collector cannot silently
    # substitute features/outcomes between verification and fitting.
    for relative, expected in inputs.items():
        if _hash_file(_safe_file(collection_dir, relative)) != expected:
            raise ValueError("TRAIN inputs changed during probe fitting")
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "weights.npz").open("xb") as stream:
        np.savez_compressed(stream, **weights)
    selection_bytes = (_canonical(plan) + "\n").encode()
    (output_dir / "selection.json").write_bytes(selection_bytes)
    manifest = {"schema_version": 1, "benchmark": "deepswe", "status": "frozen", "probe_class": "LinearProbe",
                "target": "verifier_success", "label_target": "verifier_success", "polarity": "p_failure = 1 - p_success; success is class 1",
                "outcome_policy": policy,
                "feature_policy": "exact-checkpoint-selected-layer-anchor", "layer": layer, "anchor": anchor,
                "checkpoints": list(samples), "hidden_size": hidden_size, "plan_sha256": plan_hash,
                "train_task_ids": sorted(task["task_id"] for task in tasks.values() if task["probe_split"] == "train"),
                "test_task_ids": sorted(task["task_id"] for task in tasks.values() if task["probe_split"] == "test"),
                "observed_train_episodes": observed, "checkpoint_models": checkpoint_info,
                "training_coverage": {"planned_tasks": sum(task["probe_split"] == "train" for task in tasks.values()),
                                      "planned_episodes": sum(task["probe_split"] == "train" for task in tasks.values()) * config["n_rollouts"],
                                      "observed_tasks": len({task_id for task_id, _ in present_pairs}),
                                      "observed_episodes": len(present_pairs), "eligible_episodes": len(observed),
                                      "excluded_episodes": len(excluded),
                                      "excluded_episode_details": excluded,
                                      "censored_episodes": sum(item["status"] == "censored" for item in excluded),
                                      "cutoffs": cutoff_report(train_cutoffs),
                                      "ineligible_episodes": sum(item["status"] == "ineligible" for item in excluded),
                                      "missing_episodes": [{"task_id": task["task_id"], "rollout_k": rollout}
                                                           for task in tasks.values() if task["probe_split"] == "train"
                                                           for rollout in range(config["n_rollouts"])
                                                           if (task["task_id"], rollout) not in present_pairs]},
                "model_identity_sha256": identities[0], "extractor_identity_sha256": identities[1],
                "model_identity": public_model,
                "training_inputs": inputs, "training_inputs_sha256": _digest(inputs), "training_config_sha256": config_hash,
                "hyperparameters": {"c_reg": c_reg, "max_iter": max_iter},
                "software_versions": {name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn")},
                "forecast_code_sha256": _hash_file(Path(__file__)),
                "linear_probe_code_sha256": _hash_file(Path(__file__).parents[2] / "probe" / "probes" / "linear_probe.py"),
                "files": {"weights.npz": _hash_file(output_dir / "weights.npz"), "selection.json": hashlib.sha256(selection_bytes).hexdigest()}}
    if replay:
        comparison, primary = REPLAY_PRIMARY_CHECKPOINTS
        manifest.update(feature_origin=REPLAY_FEATURE_ORIGIN, prefix_boundary=boundary, primary_checkpoint=primary,
                        comparison_checkpoint=comparison, training_min_agent_steps=max(samples),
                        planned_checkpoints=list(checkpoints), checkpoint_train_coverage=replay_coverage,
                        rollout_protocol_sha256=rollout_protocol_sha256(config))
    if cv_report is not None:
        manifest["cross_validation"] = cv_report
        manifest["cross_validation_code_sha256"] = _hash_file(Path(__file__).with_name("cross_validation.py"))
    (output_dir / "manifest.json").write_text(_canonical(manifest) + "\n")
    return {**manifest, "probe_sha256": _hash_file(output_dir / "manifest.json")}


class FrozenPredictor:
    """Numeric frozen LinearProbe; prediction never accepts a terminal label."""
    def __init__(self, artifact_dir, *, plan=None, model_identity=None, extractor_identity=None, expected_probe_sha256=None):
        root = Path(artifact_dir)
        manifest_bytes = _safe_file(root, "manifest.json").read_bytes()
        self.manifest = json.loads(manifest_bytes)
        self.probe_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if expected_probe_sha256 is not None and self.probe_sha256 != expected_probe_sha256:
            raise ValueError("Frozen probe manifest differs from the expected artifact hash")
        manifest = self.manifest
        if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("benchmark") != "deepswe"
                or manifest.get("status") != "frozen" or manifest.get("probe_class") != "LinearProbe"
                or manifest.get("target") != "verifier_success" or manifest.get("label_target") != "verifier_success"
                or manifest.get("feature_policy") != "exact-checkpoint-selected-layer-anchor"
                or set(manifest.get("files", {})) != {"weights.npz", "selection.json"}):
            raise ValueError("Unsupported frozen forecast artifact")
        for name, expected in manifest["files"].items():
            if _hash_file(_safe_file(root, name)) != expected:
                raise ValueError(f"Frozen artifact hash mismatch: {name}")
        self.plan, self.tasks, self.plan_sha256 = _plan(root / "selection.json")
        if manifest["plan_sha256"] != self.plan_sha256 or plan is not None and _plan(plan)[2] != self.plan_sha256:
            raise ValueError("Frozen probe and collection plan differ")
        if (manifest["train_task_ids"] != sorted(task["task_id"] for task in self.tasks.values() if task["probe_split"] == "train")
                or manifest["test_task_ids"] != sorted(task["task_id"] for task in self.tasks.values() if task["probe_split"] == "test")):
            raise ValueError("Frozen artifact task partitions differ from the saved plan")
        self.checkpoints = _checkpoints(manifest["checkpoints"])
        self.outcome_policy = manifest.get("outcome_policy", "natural_completion_only")
        if self.outcome_policy not in ("natural_completion_only", "native_verifier"):
            raise ValueError("Unsupported frozen outcome policy")
        self.train_prevalence_baselines = {checkpoint: _frozen_train_baseline(manifest, checkpoint) for checkpoint in self.checkpoints}
        self.prefix_baselines = {checkpoint: _frozen_prefix_baselines(manifest, checkpoint) for checkpoint in self.checkpoints}
        self.layer, self.anchor, self.hidden_size = manifest["layer"], manifest["anchor"], manifest["hidden_size"]
        if (type(self.layer) is not int or self.layer < 0 or not isinstance(self.anchor, str) or not self.anchor
                or type(self.hidden_size) is not int or self.hidden_size < 1
                or _digest(manifest.get("training_inputs")) != manifest.get("training_inputs_sha256")):
            raise ValueError("Invalid frozen feature configuration or training input manifest")
        self.weights = {}
        with np.load(root / "weights.npz", allow_pickle=False) as archive:
            if set(archive.files) != {f"{key}_{checkpoint}" for checkpoint in self.checkpoints for key in ("mean", "scale", "coef", "intercept")}:
                raise ValueError("Frozen numeric parameter arrays are incomplete")
            for checkpoint in self.checkpoints:
                parameters = {key: np.asarray(archive[f"{key}_{checkpoint}"], dtype=np.float64).copy()
                              for key in ("mean", "scale", "coef", "intercept")}
                if (any(parameters[key].shape != (self.hidden_size,) for key in ("mean", "scale", "coef"))
                        or parameters["intercept"].shape != (1,) or (parameters["scale"] <= 0).any()
                        or not all(np.isfinite(array).all() for array in parameters.values())):
                    raise ValueError("Invalid frozen numeric parameter shape or values")
                self.weights[checkpoint] = parameters
        if any(_hash_file(_safe_file(root, name)) != expected for name, expected in manifest["files"].items()):
            raise ValueError("Frozen artifact files changed while loading")
        for value, key in ((model_identity, "model_identity"), (extractor_identity, "extractor_identity")):
            if value is not None and _identity(value, key) != manifest[f"{key}_sha256"]:
                raise ValueError(f"Frozen probe {key} differs from collection")

    def verify_training_inputs(self, collection_dir):
        """Verify recorded TRAIN byte hashes after moving/copying the source run."""
        root = Path(collection_dir)
        for relative, expected in self.manifest["training_inputs"].items():
            if _hash_file(_safe_file(root, relative)) != expected:
                raise ValueError(f"TRAIN input fingerprint mismatch: {relative}")
        return True

    def predict_prefix(self, features, metadata, *, layer_ids, model_identity, extractor_identity,
                       checkpoint=None, task_id=None, rollout_k=None, mode="live_pregrade", prefix_statistics=None):
        if mode not in {"live_pregrade", "retrospective_prefix_analysis"}:
            raise ValueError("Prediction mode must explicitly distinguish live and retrospective analysis")
        for value, key in ((model_identity, "model_identity"), (extractor_identity, "extractor_identity")):
            if _identity(value, key) != self.manifest[f"{key}_sha256"]:
                raise ValueError(f"Frozen probe {key} differs from prediction")
        if not isinstance(metadata, list) or not metadata or any(not isinstance(row, dict) for row in metadata):
            raise ValueError("Prediction requires outcome-free prefix metadata")
        task_id = metadata[0].get("task_id") if task_id is None else task_id
        task = self.tasks.get(task_id)
        if task is None or task["probe_split"] != "test" or task_id in self.manifest["train_task_ids"]:
            raise ValueError("Forecast task must be held out from all probe training tasks")
        rollout_k = metadata[0].get("rollout_k") if rollout_k is None else rollout_k
        episode_id = metadata[0].get("episode_id")
        for row in metadata:
            _validate_row(row, task, rollout=rollout_k, episode_id=episode_id)
        checkpoint = max(row["assistant_turn"] for row in metadata) if checkpoint is None else checkpoint
        if type(checkpoint) is not int or checkpoint not in self.checkpoints:
            raise ValueError("Prediction turn has no frozen checkpoint model")
        for row in metadata:
            _validate_row(row, task, rollout=rollout_k, episode_id=episode_id, maximum=checkpoint)
        if len({(row["step_idx"], row["anchor"]) for row in metadata}) != len(metadata):
            raise ValueError("Duplicate prediction prefix step/anchor")
        x = _array(features, metadata, layer_ids)
        vector, row = _selected_vector(x, metadata, layer_ids, layer=self.layer, anchor=self.anchor, checkpoint=checkpoint)
        if vector.shape != (self.hidden_size,):
            raise ValueError("Prediction feature dimension differs from the frozen probe")
        parameters = self.weights[checkpoint]
        logit = float(((vector.astype(np.float64) - parameters["mean"]) / parameters["scale"]) @ parameters["coef"] + parameters["intercept"][0])
        p_success = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
        baseline_predictions = predict_baselines(self.prefix_baselines[checkpoint], prefix_statistics)
        return {"schema_version": 1, "benchmark": "deepswe", "mode": mode,
                "prediction_stage": "before_native_verifier" if mode == "live_pregrade" else "retrospective_after_collection",
                "created_at": datetime.now(timezone.utc).isoformat(), "probe_sha256": self.probe_sha256,
                "plan_sha256": self.plan_sha256, "task_id": task_id, "task_number": task["task_number"],
                "repository": task["repository"], "probe_split": "test", "rollout_k": rollout_k, "episode_id": episode_id,
                "checkpoint": checkpoint, "assistant_turn": checkpoint, "layer": self.layer, "anchor": self.anchor,
                "trace_id": row["trace_id"], "prefix_sha256": row["prefix_sha256"],
                "feature_sha256": _vector_hash(vector), "prefix_metadata_sha256": _digest(metadata),
                "model_identity_sha256": self.manifest["model_identity_sha256"],
                "extractor_identity_sha256": self.manifest["extractor_identity_sha256"],
                "p_success": p_success, "p_failure": 1 - p_success,
                "prefix_statistics": prefix_statistics, "baseline_predictions": baseline_predictions}


def score_forecasts(plan, predictions, outcomes, *, checkpoints=DEFAULT_CHECKPOINTS, rollouts=1, probe_sha256=None, frozen_manifest=None):
    """Join predictions to later terminal labels; each task has equal metric weight."""
    _, tasks, plan_hash = _plan(plan)
    checkpoints = _checkpoints(checkpoints)
    if type(rollouts) is not int or rollouts < 1:
        raise ValueError("rollouts must be positive")
    train_baselines, prefix_baselines = {}, {}
    if frozen_manifest is not None:
        if (frozen_manifest.get("plan_sha256") != plan_hash
                or frozen_manifest.get("train_task_ids") != sorted(task["task_id"] for task in tasks.values() if task["probe_split"] == "train")
                or frozen_manifest.get("test_task_ids") != sorted(task["task_id"] for task in tasks.values() if task["probe_split"] == "test")):
            raise ValueError("Frozen TRAIN baseline plan/partitions differ from evaluation")
        train_baselines = {checkpoint: _frozen_train_baseline(frozen_manifest, checkpoint) for checkpoint in checkpoints}
        prefix_baselines = {checkpoint: _frozen_prefix_baselines(frozen_manifest, checkpoint) for checkpoint in checkpoints}
    expected = {(task["task_id"], rollout) for task in tasks.values() if task["probe_split"] == "test" for rollout in range(rollouts)}
    records, forecasts, modes, forecast_identity = {}, {}, set(), None
    for record in outcomes:
        key = (record.get("task_id"), record.get("rollout_k"))
        if type(record.get("rollout_k")) is not int or key not in expected or key in records:
            raise ValueError("Unexpected or duplicate held-out outcome task/rollout")
        task = tasks[key[0]]
        if (record.get("plan_sha256") != plan_hash
                or any(record.get(field) != task[field] for field in ("task_number", "repository", "probe_split"))
                or type(record.get("n_agent_steps")) is not int or record["n_agent_steps"] < 0):
            raise ValueError("Outcome identity or terminal turn count differs from the plan")
        records[key] = record
        _outcome(record)
        if (frozen_manifest is not None and record["outcome"].get("policy", "natural_completion_only")
                != frozen_manifest.get("outcome_policy", "natural_completion_only")):
            raise ValueError("Evaluation outcome policy differs from the frozen TRAIN policy")
    for record in predictions:
        if {"outcome", "success", "reward", "labels", "grade", "native_result", "classification", "termination", "future_features"} & set(record):
            raise ValueError("Forecast records must remain outcome-free and contain no future features")
        key = (record.get("task_id"), record.get("rollout_k"))
        checkpoint = record.get("checkpoint")
        forecast_key = (*key, checkpoint)
        if (type(record.get("rollout_k")) is not int or type(checkpoint) is not int
                or key not in expected or checkpoint not in checkpoints or forecast_key in forecasts):
            raise ValueError("Unexpected or duplicate held-out checkpoint prediction")
        task = tasks[key[0]]
        if (record.get("plan_sha256") != plan_hash or any(record.get(field) != task[field] for field in ("task_number", "repository", "probe_split"))
                or record.get("mode") not in {"live_pregrade", "retrospective_prefix_analysis"}
                or record.get("prediction_stage") != ("before_native_verifier" if record.get("mode") == "live_pregrade" else "retrospective_after_collection")
                or record.get("assistant_turn") != checkpoint
                or probe_sha256 is not None and record.get("probe_sha256") != probe_sha256):
            raise ValueError("Prediction identity, stage, or frozen artifact differs")
        identity = tuple(record.get(key) for key in ("probe_sha256", "model_identity_sha256", "extractor_identity_sha256", "layer", "anchor"))
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in identity[:3]):
            raise ValueError("Prediction requires immutable probe/model/extractor identities")
        if forecast_identity is not None and identity != forecast_identity:
            raise ValueError("Predictions from different frozen artifacts or extractors cannot be mixed")
        forecast_identity = identity
        for name in ("p_success", "p_failure"):
            value = record.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Forecast probabilities must be finite and within [0,1]")
        if not math.isclose(record["p_failure"], 1 - record["p_success"], abs_tol=1e-12):
            raise ValueError("Forecast failure/success probability polarity is inconsistent")
        if checkpoint in prefix_baselines:
            expected_baselines = predict_baselines(prefix_baselines[checkpoint], record.get("prefix_statistics"))
            if record.get("baseline_predictions", {}) != expected_baselines:
                raise ValueError("Forecast scalar baseline probabilities differ from frozen TRAIN parameters")
        if key in records and (records[key]["n_agent_steps"] < checkpoint or records[key].get("episode_id") != record.get("episode_id")):
            raise ValueError("Prediction occurs after the episode ended or refers to another episode")
        modes.add(record["mode"])
        forecasts[forecast_key] = record
    if len(modes) > 1:
        raise ValueError("Live predictions and retrospective prefix analysis must be scored separately")
    report = {"schema_version": 1, "benchmark": "deepswe", "plan_sha256": plan_hash,
              "probe_sha256": probe_sha256 or (forecast_identity[0] if forecast_identity else None),
              "mode": next(iter(modes), None), "polarity": "failure is positive; p_failure = 1 - p_success",
              "decision_rule": "predict failure when p_failure >= 0.5",
              "metric_unit": "task; rollouts of the same task share total weight 1",
              "coverage_unit": "episodes; task categories can overlap across rollouts",
              "cutoffs": cutoff_report(records.values()), "checkpoints": {}}
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
    for checkpoint in checkpoints:
        coverage = Counter()
        category_tasks = {}
        scored = []
        eligible_labels, reached_labels = [], []
        for key in sorted(expected):
            record = records.get(key)
            prediction = forecasts.get((*key, checkpoint))
            if record is None:
                coverage["missing_outcome_episodes"] += 1
                category_tasks.setdefault("missing_outcome_tasks", set()).add(key[0])
                continue
            status, success = _outcome(record)
            if status == "eligible":
                eligible_labels.append(success)
                if record["n_agent_steps"] >= checkpoint:
                    reached_labels.append(success)
            if status != "eligible":
                coverage[f"{status}_episodes"] += 1
                category_tasks.setdefault(f"{status}_tasks", set()).add(key[0])
            elif record["n_agent_steps"] < checkpoint:
                coverage["early_completed_episodes"] += 1
                category_tasks.setdefault("early_completed_tasks", set()).add(key[0])
            elif prediction is None:
                coverage["missing_prediction_episodes"] += 1
                category_tasks.setdefault("missing_prediction_tasks", set()).add(key[0])
            else:
                coverage["scored_episodes"] += 1
                scored.append((key[0], 1 - success, prediction["p_failure"]))
        task_counts = Counter(task for task, _, _ in scored)
        metrics = None
        baseline_metrics = {"always_fail": {"source": "predeclared_constant_failure", "p_failure": 1.0, "p_success": 0.0, "metrics": None},
                            "train_prevalence": {"status": "unavailable_frozen_manifest_not_supplied", "metrics": None}}
        for name in FEATURES:
            frozen = prefix_baselines.get(checkpoint, {"status": "unavailable_frozen_manifest_not_supplied"})
            baseline_metrics[name] = {"status": frozen["status"], "metrics": None,
                                      "feature": FEATURES[name], "baseline_sha256": frozen.get("baseline_sha256")}
        if checkpoint in train_baselines:
            baseline_metrics["train_prevalence"] = {"status": "frozen_train_only", **train_baselines[checkpoint],
                                                       "probe_sha256": report["probe_sha256"],
                                                       "training_inputs_sha256": frozen_manifest["training_inputs_sha256"], "metrics": None}
        def calculate(y, p, weights):
            return {"failure_brier": float(brier_score_loss(y, p, sample_weight=weights)),
                    "failure_log_loss": float(log_loss(y, np.column_stack((1 - p, p)), sample_weight=weights, labels=[0, 1])),
                    "failure_accuracy": float(accuracy_score(y, p >= 0.5, sample_weight=weights)),
                    "failure_roc_auc": float(roc_auc_score(y, p, sample_weight=weights)) if len(set(y)) == 2 else None}
        if scored:
            y = np.asarray([label for _, label, _ in scored])
            p = np.asarray([probability for _, _, probability in scored])
            weights = np.asarray([1 / task_counts[task] for task, _, _ in scored])
            metrics = calculate(y, p, weights)
            for baseline in baseline_metrics.values():
                if "p_failure" not in baseline:
                    continue
                baseline["metrics"] = calculate(y, np.full(len(y), baseline["p_failure"]), weights)
                baseline["probe_improvement"] = {"failure_brier": baseline["metrics"]["failure_brier"] - metrics["failure_brier"],
                                                  "failure_log_loss": baseline["metrics"]["failure_log_loss"] - metrics["failure_log_loss"],
                                                  "failure_accuracy": metrics["failure_accuracy"] - baseline["metrics"]["failure_accuracy"]}
            for name in FEATURES:
                baseline = baseline_metrics[name]
                if baseline["status"] != "frozen_train_only":
                    continue
                probabilities = np.asarray([forecasts[(*key, checkpoint)]["baseline_predictions"][name]["p_failure"]
                                            for key in sorted(expected)
                                            if key in records and _outcome(records[key])[0] == "eligible"
                                            and records[key]["n_agent_steps"] >= checkpoint and (*key, checkpoint) in forecasts])
                baseline["metrics"] = calculate(y, probabilities, weights)
                baseline["probe_improvement"] = {"failure_brier": baseline["metrics"]["failure_brier"] - metrics["failure_brier"],
                                                  "failure_log_loss": baseline["metrics"]["failure_log_loss"] - metrics["failure_log_loss"],
                                                  "failure_accuracy": metrics["failure_accuracy"] - baseline["metrics"]["failure_accuracy"]}
        scored_success = sum(label == 0 for _, label, _ in scored)
        scored_failure = len(scored) - scored_success
        task_labels = {task: {label for candidate, label, _ in scored if candidate == task} for task in task_counts}
        diagnostic = ("No scored episodes; predictive skill cannot be assessed" if not scored else
                      "Scored TEST episodes contain only " + ("successes" if not scored_failure else "failures") +
                      "; ROC-AUC and ranking skill are undefined, and accuracy alone does not establish predictive skill"
                      if not scored_success or not scored_failure else
                      "Both TEST outcome classes are present; metric differences are comparisons, not a predictive-skill claim")
        report["checkpoints"][str(checkpoint)] = {"planned_tasks": len({key[0] for key in expected}),
                                                  "planned_episodes": len(expected), "predicted_episodes": sum((*key, checkpoint) in forecasts for key in expected),
                                                  "scored_tasks": len(task_counts),
                                                  **{key: len(category_tasks.get(key, set())) for key in ("early_completed_tasks", "missing_prediction_tasks", "missing_outcome_tasks", "censored_tasks", "ineligible_tasks")},
                                                  **{key: coverage[key] for key in ("scored_episodes", "early_completed_episodes", "missing_prediction_episodes", "missing_outcome_episodes", "censored_episodes", "ineligible_episodes")},
                                                  "class_counts": {"success": scored_success, "failure": scored_failure},
                                                  "task_class_counts": {"success_only": sum(labels == {0} for labels in task_labels.values()),
                                                                        "failure_only": sum(labels == {1} for labels in task_labels.values()),
                                                                        "mixed_rollouts": sum(labels == {0, 1} for labels in task_labels.values())},
                                                  "eligible_terminal_class_counts": {"success": sum(eligible_labels), "failure": len(eligible_labels) - sum(eligible_labels)},
                                                  "checkpoint_reached_class_counts": {"success": sum(reached_labels), "failure": len(reached_labels) - sum(reached_labels)},
                                                  "skill_assessment": {"status": "no_scored_episodes" if not scored else "single_class_evaluation" if not scored_success or not scored_failure else "mixed_class_comparison",
                                                                       "predictive_skill_claim": False, "diagnostic": diagnostic},
                                                  "baseline_population": "same scored task/rollout pairs and weights as the probe; positive improvement means lower loss or higher accuracy",
                                                  "baselines": baseline_metrics, "metrics": metrics}
    return report


def load_live_forecasts(collection_dir, plan, config=None, *, partition="test"):
    """Read forecasts only after the collector verifies committed episode files.

    Attempts and root-level status summaries are not authoritative forecast
    sources. Rehash the exact bytes parsed here as well, so a changed file
    between completion verification and parsing cannot enter the score.
    """
    if partition != "test":
        raise ValueError("Forecast evaluation is restricted to held-out TEST tasks")
    plan, tasks, _ = _plan(plan)
    from .collection import completion_records
    root = Path(collection_dir)
    records = completion_records(root, plan, config)
    outcomes, predictions = [], []
    for record in records:
        task = tasks.get(record.get("task_id"))
        if task is None or record.get("probe_split") != task["probe_split"]:
            raise ValueError("Committed forecast episode differs from the saved task assignment")
        if task["probe_split"] != partition:
            continue
        outcomes.append(record)
        rollout = record.get("rollout_k")
        if type(rollout) is not int or rollout < 0:
            raise ValueError("Invalid committed forecast rollout")
        directory = root / "episodes" / task["task_id"] / f"rollout_{rollout:03d}"
        files = record.get("files", {})
        if "forecasts.jsonl" not in files:
            if (directory / "forecasts.jsonl").exists():
                raise ValueError("Forecast file is outside its committed hash manifest")
            continue
        content = _safe_file(directory, "forecasts.jsonl").read_bytes()
        if hashlib.sha256(content).hexdigest() != files["forecasts.jsonl"]:
            raise ValueError("Committed forecast input hash mismatch")
        episode_predictions = []
        for line in content.splitlines():
            if not line.strip():
                continue
            prediction = json.loads(line)
            if (not isinstance(prediction, dict) or prediction.get("mode") != "live_pregrade"
                    or prediction.get("prediction_stage") != "before_native_verifier"
                    or any(prediction.get(key) != record.get(key) for key in ("task_id", "rollout_k", "episode_id"))):
                raise ValueError("Committed forecast must be live, pregrade, and match its owning episode")
            episode_predictions.append(prediction)
        if "events.jsonl" not in files or "native_outcome.json" not in files:
            raise ValueError("Live forecasts require committed pregrade and terminal event evidence")
        journal_bytes = _safe_file(directory, "events.jsonl").read_bytes()
        outcome_bytes = _safe_file(directory, "native_outcome.json").read_bytes()
        if (hashlib.sha256(journal_bytes).hexdigest() != files["events.jsonl"]
                or hashlib.sha256(outcome_bytes).hexdigest() != files["native_outcome.json"]):
            raise ValueError("Committed live forecast evidence hash mismatch")
        journal = [json.loads(line) for line in journal_bytes.splitlines() if line.strip()]
        if (not journal or any(not isinstance(item, dict) or type(item.get("event_index")) is not int
                               or item["event_index"] != index or type(item.get("monotonic_ns")) is not int
                               or item["monotonic_ns"] < 0 for index, item in enumerate(journal))
                or any(after["monotonic_ns"] < before["monotonic_ns"] for before, after in zip(journal, journal[1:]))):
            raise ValueError("Invalid ordered live forecast event journal")
        verification = [item for item in journal if item.get("event") == "verification_start"]
        terminal = [item for item in journal if item.get("event") == "terminal_outcome"]
        forecast_events = [item for item in journal if item.get("event") == "forecast"]
        if (len(verification) != 1 or len(terminal) != 1
                or verification[0]["event_index"] >= terminal[0]["event_index"]
                or terminal[0].get("native_outcome_sha256") != _digest(json.loads(outcome_bytes))
                or len(forecast_events) != len(episode_predictions)):
            raise ValueError("Live forecast verification/terminal ordering evidence is inconsistent")
        seen_indices = set()
        for prediction in episode_predictions:
            index = prediction.get("prediction_event_index")
            if type(index) is not int or not 0 <= index < len(journal) or index in seen_indices:
                raise ValueError("Live forecast requires its unique committed event index")
            seen_indices.add(index)
            stamp = journal[index]
            assistant = [item for item in journal if item.get("event") == "assistant_response"
                         and item.get("assistant_turn") == prediction.get("checkpoint")]
            if (stamp.get("event") != "forecast" or stamp.get("assistant_turn") != prediction.get("checkpoint")
                    or stamp.get("probe_sha256") != prediction.get("probe_sha256")
                    or stamp["monotonic_ns"] != prediction.get("prediction_monotonic_ns")
                    or index >= verification[0]["event_index"] or len(assistant) != 1
                    or assistant[0]["event_index"] >= index
                    or any(assistant[0].get(key) != prediction.get(key) for key in ("trace_id", "prefix_sha256"))):
                raise ValueError("Forecast was not recorded for this exact assistant prefix before native grading")
            statistics = prefix_statistics(journal, prediction["checkpoint"])
            if prediction.get("prefix_statistics") != statistics:
                raise ValueError("Forecast scalar statistics differ from its exact pregrade journal prefix")
        predictions.extend(episode_predictions)
    return predictions, outcomes


def retrospective_predictions(artifact_dir, collection_dir):
    """Explicitly after-the-fact prefix analysis; never represented as live forecasting."""
    predictor = FrozenPredictor(artifact_dir)
    root = Path(collection_dir)
    if _read_json(root / "selection.json") != predictor.plan:
        raise ValueError("Retrospective collection and frozen plan differ")
    config = _read_json(root / "run_config.json")
    if config.get("outcome_policy", "natural_completion_only") != predictor.outcome_policy:
        raise ValueError("Retrospective outcome policy differs from the frozen TRAIN policy")
    boundary = config.get("prefix_boundary", "response")
    if (config.get("feature_origin") != predictor.manifest.get("feature_origin")
            or boundary != predictor.manifest.get("prefix_boundary", "response")):
        raise ValueError("Retrospective feature origin or prefix boundary differs from TRAIN")
    if config.get("feature_origin") == REPLAY_FEATURE_ORIGIN:
        if config.get("partition") != "test" or config.get("probe_sha256") != predictor.probe_sha256:
            raise ValueError("vLLM TEST must be collected with this frozen probe")
        if rollout_protocol_sha256(config) != predictor.manifest.get("rollout_protocol_sha256"):
            raise ValueError("vLLM TEST collection protocol differs from the frozen TRAIN protocol")
    config_hash = _digest(config)
    predictions, outcomes = [], []
    for task in predictor.tasks.values():
        if task["probe_split"] != "test":
            continue
        for marker in sorted((root / "episodes" / task["task_id"]).glob("rollout_*/completion.json")):
            record = _verified_episode(marker.parent, task, predictor.plan_sha256, config_hash)
            outcomes.append(record)
            if _outcome(record)[0] != "eligible":
                continue
            x, rows, layers = _episode_features(marker.parent, record, task, config)
            journal = _prefix_journal(marker.parent, record)
            for checkpoint in predictor.checkpoints:
                if record["n_agent_steps"] < checkpoint:
                    continue
                indices = [index for index, row in enumerate(rows) if row["assistant_turn"] <= checkpoint]
                predictions.append(predictor.predict_prefix(x[indices], [rows[index] for index in indices], layer_ids=layers,
                                                            model_identity=record["model_identity"], extractor_identity=record["extractor_identity"],
                                                            checkpoint=checkpoint, mode="retrospective_prefix_analysis",
                                                            prefix_statistics=prefix_statistics(journal, checkpoint, boundary=boundary) if journal is not None else None))
    return predictions, outcomes


def score_replay_experiment(predictor, predictions, outcomes, *, rollouts):
    """Score primary and later comparisons on their matched TEST rollouts."""
    manifest = predictor.manifest
    primary, comparison = manifest.get("primary_checkpoint"), manifest.get("comparison_checkpoint")
    if (manifest.get("feature_origin") != REPLAY_FEATURE_ORIGIN or predictor.anchor != "pre_gen"
            or (comparison, primary) != REPLAY_PRIMARY_CHECKPOINTS or predictor.checkpoints not in REPLAY_CHECKPOINT_OPTIONS):
        raise ValueError("Paired replay scoring requires the frozen turn 5 versus turn 1 experiment")
    options = {"rollouts": rollouts, "probe_sha256": predictor.probe_sha256, "frozen_manifest": manifest}
    report = score_forecasts(predictor.plan, predictions, outcomes, checkpoints=predictor.checkpoints, **options)

    def matched_comparison(turns):
        matched = {(row["task_id"], row["rollout_k"]) for row in outcomes
                   if row["n_agent_steps"] >= turns[-1] and _outcome(row)[0] == "eligible"}
        for turn in turns:
            matched &= {(row["task_id"], row["rollout_k"]) for row in predictions if row["checkpoint"] == turn}
        subset = [row for row in predictions
                  if row["checkpoint"] in turns and (row["task_id"], row["rollout_k"]) in matched]
        paired = score_forecasts(predictor.plan, subset, outcomes, checkpoints=turns, **options)["checkpoints"]
        paired = {turn: {key: row[key] for key in ("scored_tasks", "scored_episodes", "class_counts", "metrics", "baselines")}
                  for turn, row in paired.items()}
        result = {"population": f"Eligible held-out rollouts with predictions at turns {', '.join(map(str, turns))}",
                  "scored_episodes": len(matched), "matched_task_rollouts": sorted(matched), "checkpoints": paired}
        for index, first in enumerate(turns):
            before = paired[str(first)]["metrics"]
            for last in turns[index + 1:]:
                after = paired[str(last)]["metrics"]
                result[f"turn_{last}_minus_turn_{first}"] = {
                    key: after[key] - before[key] if after[key] is not None and before[key] is not None else None
                    for key in after} if after is not None and before is not None else None
        return result

    report.update(feature_origin=REPLAY_FEATURE_ORIGIN, primary_checkpoint=primary, comparison_checkpoint=comparison,
                  prefix_boundary="request", paired_test_comparison=matched_comparison(REPLAY_PRIMARY_CHECKPOINTS))
    later = REPLAY_CHECKPOINTS[-1]
    if later in predictor.checkpoints:
        report["turn_10_comparison"] = {"status": "scored", **matched_comparison(REPLAY_CHECKPOINTS)}
        if report["turn_10_comparison"]["scored_episodes"] == 0:
            report["turn_10_comparison"]["status"] = "no_eligible_matched_test_rollouts"
    elif later in manifest.get("planned_checkpoints", ()):
        report["turn_10_comparison"] = manifest["checkpoint_train_coverage"][str(later)]
    return report
