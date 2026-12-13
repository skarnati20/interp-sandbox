"""Replay verified vLLM prompts into a separate, resumable DeepSWE feature collection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .baselines import prefix_statistics
from .collection import completion_records, output_lock, response_seed
from .common import (REPLAY_CHECKPOINT_OPTIONS, REPLAY_FEATURE_ORIGIN, REPLAY_PRIMARY_CHECKPOINTS, activation_turns,
                     atomic_json, cutoff_report, digest, file_digest, publish_episode)
from .inference import extractor_identity
from .plans import load_plan, plan_report, selected_tasks
from .vllm import validate_token_trace
from .qwen4 import REPRESENTATION, is_qwen4, profile_identity


def read_rollout_config(source):
    source = Path(source)
    config = json.loads((source / "run_config.json").read_text())
    plan = load_plan(source / "selection.json")
    model = config["model"]
    if (config.get("activation_capture") != "replay" or model.get("backend") != "vllm"
            or config.get("checkpoints") not in [list(option) for option in REPLAY_CHECKPOINT_OPTIONS]
            or plan["mode"] != "experiment"):
        raise ValueError("Replay requires committed vLLM experiment checkpoints 1 and 5, with optional turn 10")
    if config.get("outcome_policy") != "natural_completion_only":
        raise ValueError("vLLM replay requires natural_completion_only probe labels")
    return plan, config


def train_coverage(plan, config, records):
    """Count the naturally completed TRAIN rollouts eligible for paired probe fitting."""
    if config["partition"] not in ("train", "all"):
        raise ValueError("TRAIN coverage requires a rollout collection that includes TRAIN")
    checkpoint = REPLAY_PRIMARY_CHECKPOINTS[-1]
    expected = {(task["task_id"], k) for task in selected_tasks(plan)
                if task["probe_split"] == "train" for k in range(config["n_rollouts"])}
    train = [row for row in records if row["probe_split"] == "train"]
    observed = {(row["task_id"], row["rollout_k"]) for row in train}
    eligible = [row for row in train if row["outcome"]["probe_eligible"]]
    minimum = config.get("min_train_tasks_per_class", 3)

    def coverage_at(turn):
        rows = [row for row in eligible if row["n_agent_steps"] >= turn]
        by_class = {label: [row["task_id"] for row in rows if row["outcome"]["success"] == success]
                    for label, success in (("success", True), ("failure", False))}
        distinct = {label: len(set(tasks)) for label, tasks in by_class.items()}
        return {"status": "ready" if min(distinct.values()) >= minimum else "insufficient_class_coverage",
                "checkpoint": turn, "distinct_tasks_per_class": distinct,
                "class_counts": {label: len(tasks) for label, tasks in by_class.items()},
                "early_completed": len(eligible) - len(rows)}

    return {**coverage_at(checkpoint), "partition": "train", "anchor": "pre_gen",
            "planned_rollouts": len(expected), "committed_rollouts": len(observed),
            "min_train_tasks_per_class": minimum, "ineligible_rollouts": len(train) - len(eligible),
            "additional_checkpoints": {str(turn): coverage_at(turn) for turn in config["checkpoints"] if turn > checkpoint},
            "missing_rollouts": [{"task_id": task_id, "rollout_k": k} for task_id, k in sorted(expected - observed)],
            "cutoffs": cutoff_report(train)}


def validate_model(info, rollout):
    model = rollout["model"]
    required = {"model": model["model"], "model_revision": model["model_revision"],
                "tokenizer": model["model"], "tokenizer_revision": model["model_revision"],
                "resolved_model_revision": model["model_revision"], "resolved_tokenizer_revision": model["model_revision"],
                "context_limit": model["expected_context_limit"], "layer_ids": [32], "anchors": ["pre_gen"]}
    if any(info.get(key) != value for key, value in required.items()):
        raise ValueError("Replay must use the rollout's pinned model/tokenizer and context with layer 32 pre_gen")
    if is_qwen4(model):
        identity = profile_identity(model)
        expected = {key: identity[key] for key in ("quantization", "tokenizer_mode", "tokenizer_source_sha256",
                                                  "checkpoint_manifest_sha256", "profile", "fp8_kernel_sha256")}
        expected.update(representation=REPRESENTATION, hidden_size=8192, base_hidden_size=2048, residual_streams=4)
        if any(info.get(key) != value for key, value in expected.items()) or info.get("test_mode") is not False:
            raise ValueError("Qwen4 replay must preserve FP8 precision, tokenizer bytes and all residual streams")


def _receipts(folder, record, config, *, checkpoints=None):
    journal = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    if (not journal or journal[0].get("event") != "episode_start" or journal[-1].get("event") != "terminal_outcome"
            or journal[-1].get("native_outcome_sha256") != digest(json.loads((folder / "native_outcome.json").read_text()))
            or any(item.get("event_index") != i or type(item.get("monotonic_ns")) is not int
                   for i, item in enumerate(journal))
            or any(left["monotonic_ns"] > right["monotonic_ns"] for left, right in zip(journal, journal[1:]))):
        raise ValueError("Invalid committed rollout event journal")
    responses = [item for item in journal if item.get("event") == "assistant_response"]
    starts = [item for item in journal if item.get("event") == "assistant_request_started"]
    verifiers = [item for item in journal if item.get("event") == "verification_start"]
    turns = list(range(1, record["n_agent_steps"] + 1))
    if (len(verifiers) != 1 or verifiers[0].get("acting_responses") != len(responses)
            or [item.get("assistant_turn") for item in responses] != turns
            or any(item["event_index"] >= verifiers[0]["event_index"] or item.get("activation_captured") is not False
                   for item in responses)):
        raise ValueError("Committed rollout does not identify every admitted response before verification")
    requested = config["checkpoints"] if checkpoints is None else checkpoints
    if (not isinstance(requested, list) or not requested or any(type(t) is not int or t < 1 for t in requested)
            or requested != sorted(set(requested))):
        raise ValueError("Replay checkpoints must be distinct positive assistant turns")
    for turn in requested:
        if turn not in turns:
            continue
        committed = responses[turn - 1]
        previous = responses[turn - 2]["event_index"] if turn > 1 else 0
        boundaries = [item for item in starts if item.get("assistant_turn") == turn
                      and previous < item["event_index"] < committed["event_index"]]
        # A transient retry stays at the same turn. Use its first dispatch so
        # service latency or retry delays from that turn cannot enter the baseline.
        if not boundaries:
            raise ValueError("No dispatch boundary before the committed replay turn")
        prefix_statistics(journal, turn, boundary="request")
        relative = f"agent_traces/turn_{turn:05d}/manifest.json"
        content = (folder / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != record["files"].get(relative):
            raise ValueError("vLLM token receipt hash changed")
        trace = json.loads(content)
        validate_token_trace(trace, config["model"])
        seed = response_seed(config, record["task_id"], record["rollout_k"], turn)
        inputs = digest({key: trace["request"][key] for key in ("messages", "tools")})
        if (trace.get("model_info") != record["model_identity"] or trace["request"].get("seed") != seed
                or any(item.get("seed") != seed for item in [*boundaries, committed])
                or any(item.get("prompt_inputs_sha256") != inputs for item in boundaries)
                or any(trace[key] != committed.get(key) for key in
                       ("trace_id", "prompt_tokens", "completion_tokens", "prompt_token_ids_sha256"))
                or digest({key: trace[key] for key in ("request_sha256", "completion_token_ids_sha256")})
                != committed.get("prefix_sha256")):
            raise ValueError("Replay trace differs from its committed response, seed, or rollout model")
        yield turn, trace


def replay_collection(source, output, engine, *, resume=False):
    from src.store import ShardWriter

    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Replay output must be separate from its immutable input rollout directory")
    plan, raw = read_rollout_config(source)
    validate_model(engine.model_info, raw)
    records = completion_records(source, plan, raw)
    if any(row["activation_turns"] != [] or row["feature_rows"] != 0
           or row["model_identity"] != raw["model_identity"] for row in records):
        raise ValueError("Replay input must contain rollout-only episodes with the same acting model")
    config = {**raw, "activation_capture": "checkpoints", "feature_origin": REPLAY_FEATURE_ORIGIN,
              "prefix_boundary": "request", "layers": [32], "anchors": ["pre_gen"],
              "replay_source_config_sha256": digest(raw),
              "extractor_identity": {**extractor_identity(engine.model_info), "feature_origin": REPLAY_FEATURE_ORIGIN,
                                     "replay_code_sha256": file_digest(Path(__file__))}}
    tasks = {task["task_id"]: task for task in selected_tasks(plan)}
    with output_lock(output):
        if resume:
            if (json.loads((output / "selection.json").read_text()) != plan
                    or json.loads((output / "run_config.json").read_text()) != config):
                raise ValueError("Replay resume requires the same rollout config, split, and extractor")
        else:
            if any(path.name != ".collector.lock" for path in output.iterdir()):
                raise FileExistsError("Choose a fresh replay output or use --resume")
            atomic_json(output / "selection.json", plan)
            atomic_json(output / "run_config.json", config)
        existing = {(row["task_id"], row["rollout_k"]): row for row in completion_records(output, plan, config)}
        source_keys = {(row["task_id"], row["rollout_k"]) for row in records}
        if existing.keys() - source_keys:
            raise ValueError("A previously replayed episode is missing from the rollout collection")
        for record in records:
            task_id, rollout = record["task_id"], record["rollout_k"]
            relative = Path("episodes") / task_id / f"rollout_{rollout:03d}"
            folder = source / relative
            source_marker = folder / "completion.json"
            marker_hash = file_digest(source_marker)
            if json.loads(source_marker.read_text()) != record:
                raise ValueError("Rollout completion changed during replay")
            if (task_id, rollout) in existing:
                if existing[(task_id, rollout)].get("rollout_completion_sha256") != marker_hash:
                    raise ValueError("A previously replayed rollout changed")
                continue
            with tempfile.TemporaryDirectory(prefix=".replay-", dir=output) as temporary:
                work = Path(temporary) / "episode"
                work.mkdir()
                activations = activation_turns(config, record["n_agent_steps"], outcome=record["outcome"])
                if activations:
                    writer = ShardWriter(work / "features", layer_ids=config["layers"])
                    try:
                        for turn, trace in _receipts(folder, record, raw):
                            x = np.asarray(engine.extract_pre_generation(trace["prompt_token_ids"]))
                            if (x.shape != (1, 1, engine.model_info["hidden_size"]) or x.dtype != np.float16
                                    or not np.isfinite(x).all()):
                                raise ValueError("Replay extractor returned an invalid pre_gen feature")
                            metadata = {key: record[key] for key in
                                        ("task_id", "task_number", "repository", "probe_split", "rollout_k", "episode_id")}
                            writer.add_step(x[0], {**metadata, "step_idx": turn - 1, "assistant_turn": turn,
                                                   "anchor": "pre_gen", "trace_id": trace["trace_id"],
                                                   "prompt_tokens": trace["prompt_tokens"], "completion_tokens": 0,
                                                   "prefix_sha256": trace["prompt_token_ids_sha256"]})
                    finally:
                        writer.close()
                for name in ("events.jsonl", "native_outcome.json"):
                    shutil.copyfile(folder / name, work / name)
                    if file_digest(work / name) != record["files"].get(name):
                        raise ValueError("Rollout evidence changed during replay")
                if file_digest(source_marker) != marker_hash:
                    raise ValueError("Rollout completion changed during replay")
                completion = {**record, "activation_turns": activations, "feature_rows": len(activations),
                              "config_sha256": digest(config), "extractor_identity": config["extractor_identity"],
                              "rollout_completion_sha256": marker_hash}
                publish_episode(work, output / relative, completion)
        replayed = completion_records(output, plan, config)
        partition = raw["partition"]
        expected = {(task_id, index) for task_id, task in tasks.items()
                    if partition in ("all", task["probe_split"]) for index in range(raw["n_rollouts"])}
        status = {**plan_report(plan, replayed, rollouts=raw["n_rollouts"]), "partition": partition,
                  "requested_missing": sorted(expected - source_keys), "replayed_episodes": len(replayed),
                  "cutoffs": cutoff_report(replayed),
                  "status": "complete" if expected <= source_keys else "incomplete"}
        atomic_json(output / "replay_status.json", status)
    return status
