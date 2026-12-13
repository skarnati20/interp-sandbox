"""Verified reuse of immutable TRAIN traces and their existing replay features."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .common import REPLAY_FEATURE_ORIGIN, atomic_json, digest, file_digest, publish_episode, rollout_protocol_sha256
from .forecast import _episode_features, _outcome, _verified_episode
from .plans import load_plan, plan_digest, plan_report, selected_tasks


def _protocol(config):
    normalized = deepcopy(config)
    images = normalized.get("image_lock")
    if images and images.get("partition") in ("train", "test"):
        # A versioned task plan changes this hash, not the acting policy.
        images["plan_sha256"] = "versioned-training-extension"
    return rollout_protocol_sha256(normalized)


def merge_training(plan_path, sources, output, *, allow_incomplete=False):
    """Rebind copied completion wrappers, preserving features and source receipts.

    Sources verify against their original plans/configs before admission. Only
    TRAIN -> TRAIN reuse is allowed. New model, extractor or acting settings
    require new collection rather than being silently mixed with these traces.
    """
    plan = load_plan(plan_path)
    tasks = {task["task_id"]: task for task in selected_tasks(plan)}
    if plan["mode"] != "experiment":
        raise ValueError("TRAIN reuse requires an experiment plan")
    sources, output = [Path(source).resolve() for source in sources], Path(output).resolve()
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Provide distinct TRAIN replay sources")
    if output.exists():
        raise FileExistsError("Choose a fresh merged TRAIN output")
    if any(source == output or source in output.parents or output in source.parents for source in sources):
        raise ValueError("Merged TRAIN output must be separate from its input collections")
    evidence, episodes, pairs, identifiers, image_tasks = [], [], set(), set(), {}
    reference = None
    for index, source in enumerate(sources):
        selection_bytes = (source / "selection.json").read_bytes()
        config_bytes = (source / "run_config.json").read_bytes()
        original_plan = json.loads(selection_bytes)
        selected_tasks(original_plan)
        config = json.loads(config_bytes)
        if (config.get("feature_origin") != REPLAY_FEATURE_ORIGIN or config.get("partition") != "train"
                or config.get("outcome_policy") != "natural_completion_only"
                or config.get("model", {}).get("backend") != "vllm"):
            raise ValueError("Reuse requires a natural-completion TRAIN replay feature collection")
        if reference is None:
            reference = deepcopy(config)
        for key in ("model_identity", "extractor_identity", "sources", "layers", "anchors", "checkpoints", "n_rollouts"):
            if config.get(key) != reference.get(key):
                raise ValueError(f"TRAIN source {key} differs; recollection/replay is required")
        if _protocol(config) != _protocol(reference):
            raise ValueError("TRAIN source rollout protocol differs")
        evidence.append({"selection": original_plan, "run_config": config,
                         "selection_file_sha256": hashlib.sha256(selection_bytes).hexdigest(),
                         "config_file_sha256": hashlib.sha256(config_bytes).hexdigest()})
        for old_task in selected_tasks(original_plan):
            if old_task["probe_split"] != "train":
                continue  # Never open held-out episode directories or labels.
            task_id = old_task["task_id"]
            if task_id not in tasks or tasks[task_id] != old_task:
                raise ValueError("Every source TRAIN task must retain its TRAIN identity in the new plan")
            for marker in sorted((source / "episodes" / task_id).glob("rollout_*/completion.json")):
                record = _verified_episode(marker.parent, old_task, plan_digest(original_plan), digest(config))
                if (record.get("model_identity") != config["model_identity"]
                        or record.get("extractor_identity") != config["extractor_identity"]
                        or type(record["rollout_k"]) is not int or not 0 <= record["rollout_k"] < config["n_rollouts"]):
                    raise ValueError("Reused completion model/extractor/rollout differs from its source config")
                _outcome(record)
                if record["outcome"].get("policy", "natural_completion_only") != config["outcome_policy"]:
                    raise ValueError("Reused outcome policy differs from its source config")
                _episode_features(marker.parent, record, old_task, config)
                native = json.loads((marker.parent / "native_outcome.json").read_text())
                # The collector adds cutoff/policy fields to its normalized
                # outcome; the native receipt intentionally retains raw fields.
                if record["outcome"]["probe_eligible"] and (
                        native.get("success") is not record["outcome"]["success"]
                        or native.get("termination") != record["outcome"].get("termination")
                        or native.get("probe_eligible") is not True):
                    raise ValueError("Reused native outcome label differs from its completion")
                pair = (task_id, record["rollout_k"])
                if pair in pairs or record["episode_id"] in identifiers:
                    raise ValueError("Duplicate TRAIN task/rollout or episode across reuse sources")
                pairs.add(pair)
                image = config.get("image_lock", {}).get("tasks", {}).get(task_id)
                if image is not None:
                    if task_id in image_tasks and image_tasks[task_id] != image:
                        raise ValueError("TRAIN source task image identities differ")
                    image_tasks[task_id] = image
                identifiers.add(record["episode_id"])
                marker_bytes = marker.read_bytes()
                if json.loads(marker_bytes) != record:
                    raise ValueError("TRAIN source completion changed during validation")
                episodes.append((index, marker, hashlib.sha256(marker_bytes).hexdigest(), record))
    if not episodes:
        raise ValueError("No committed TRAIN replay episodes to reuse")
    expected = {(task["task_id"], k) for task in tasks.values() if task["probe_split"] == "train"
                for k in range(reference["n_rollouts"])}
    if expected - pairs and not allow_incomplete:
        raise ValueError(f"Missing {len(expected - pairs)} assigned TRAIN episodes; collect/resume them without replacements")
    config = deepcopy(reference)
    for key in ("new_train_only", "collection_task_ids"):
        config.pop(key, None)
    if config.get("image_lock"):
        config["image_lock"]["plan_sha256"] = plan_digest(plan)
        config["image_lock"]["tasks"] = {key: value for key, value in image_tasks.items()
                                          if key in tasks and tasks[key]["probe_split"] == "train"}
    provenance = {"schema_version": 1, "sources": evidence, "plan_sha256": plan_digest(plan),
                  "policy": "verified TRAIN-only copies; feature and journal bytes preserved"}
    config["training_sources_sha256"] = digest(provenance)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".merge-train-", dir=output.parent) as temporary:
        staging = Path(temporary) / "collection"
        staging.mkdir()
        atomic_json(staging / "selection.json", plan)
        atomic_json(staging / "run_config.json", config)
        atomic_json(staging / "training_sources.json", provenance)
        merged = []
        for index, marker, marker_hash, record in episodes:
            work = Path(temporary) / "episode"
            work.mkdir()
            for relative, checksum in record["files"].items():
                if relative == "source_completion.json":
                    raise ValueError("Provide the original replay sources rather than a previously merged collection")
                destination = work / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(marker.parent / relative, destination)
                if file_digest(destination) != checksum:
                    raise ValueError("TRAIN source bytes changed while copying")
            shutil.copyfile(marker, work / "source_completion.json")
            if file_digest(work / "source_completion.json") != marker_hash or file_digest(marker) != marker_hash:
                raise ValueError("TRAIN source completion changed while copying")
            updated = {**record, "plan_sha256": plan_digest(plan), "config_sha256": digest(config),
                       "training_source_index": index, "source_completion_sha256": marker_hash}
            publish_episode(work, staging / "episodes" / record["task_id"] / f"rollout_{record['rollout_k']:03d}", updated)
            merged.append(updated)
        for source, item in zip(sources, evidence):
            if (file_digest(source / "selection.json") != item["selection_file_sha256"]
                    or file_digest(source / "run_config.json") != item["config_file_sha256"]):
                raise ValueError("TRAIN source selection/config changed during merge")
        report = {**plan_report(plan, merged, rollouts=config["n_rollouts"]), "partition": "train",
                  "reused_episodes": len(episodes), "requested_missing": sorted(expected - pairs),
                  "status": "incomplete" if expected - pairs else "complete"}
        atomic_json(staging / "training_merge_status.json", report)
        staging.rename(output)
    return report
