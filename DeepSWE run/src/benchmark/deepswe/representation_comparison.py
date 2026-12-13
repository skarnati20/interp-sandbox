"""TRAIN-only, exact-prefix layer/pooling development experiment.

The portable request package is prepared on CPU before any model is loaded.
It preserves the frozen experiment's task labels and folds. Comparison outputs
have their own schema and cannot replace the original frozen forecast artifact.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

from src.probe.probes.linear_probe import LinearProbe
from src.store import ActivationDataset
from .baselines import prefix_statistics
from .collection import completion_records, output_lock
from .common import atomic_json, digest, file_digest, publish_episode, verify_files
from .cross_validation import _metrics
from .forecast import FrozenPredictor, _episode_features, _selected_vector, _vector_hash, _verified_episode
from .plans import plan_digest, selected_tasks
from .qwen4 import is_qwen4
from .token_replay import _receipts, read_rollout_config, validate_model

PURPOSE = "train-layer-pooling-comparison-v1"


def validate_spec(spec):
    fields = {"schema_version", "layers", "poolings", "checkpoints", "primary_checkpoint", "c_grid",
              "inner_folds", "inner_seed", "reference_rtol", "reference_atol"}
    later = isinstance(spec, dict) and spec.get("schema_version") == 2
    if later:
        fields |= {"reference_checkpoints", "selection_policy", "classifier_dtype", "qsa_score_query_chunk_size", "clear_cuda_cache"}
    if not isinstance(spec, dict) or set(spec) != fields or spec["schema_version"] not in (1, 2):
        raise ValueError("Unsupported layer/pooling comparison specification")
    layers, pools, grid = spec["layers"], spec["poolings"], spec["c_grid"]
    if (not isinstance(layers, list) or not layers or any(type(k) is not int or not 0 <= k < 40 for k in layers)
            or layers != sorted(set(layers)) or 32 not in layers
            or not isinstance(pools, list) or not pools or len(set(pools)) != len(pools)
            or "last_token" not in pools or any(k not in ("last_token", "last_32_mean") for k in pools)
            or spec["checkpoints"] != ([10, 15, 20] if later else [1, 5, 10])
            or spec["primary_checkpoint"] != (20 if later else 5)
            or not isinstance(grid, list) or not grid
            or any(type(c) not in (int, float) or not math.isfinite(c) or c <= 0 for c in grid)
            or grid != sorted(set(grid)) or type(spec["inner_folds"]) is not int or spec["inner_folds"] < 2
            or type(spec["inner_seed"]) is not int or not 0 <= spec["inner_seed"] < 2**32 - 100
            or any(type(spec[k]) not in (int, float) or not math.isfinite(spec[k]) or not 0 <= spec[k] <= .01
                   for k in ("reference_rtol", "reference_atol"))):
        raise ValueError("Invalid comparison layers, poolings, checkpoints or selection settings")
    if later and (spec["reference_checkpoints"] != [10] or spec["selection_policy"] != "per_checkpoint"
                  or spec["classifier_dtype"] != "float64" or spec["qsa_score_query_chunk_size"] not in (0, 128)
                  or spec["clear_cuda_cache"] is not True):
        raise ValueError("Later checkpoints require the declared control, precision and memory policy")
    return spec


def reference_turns(spec):
    return spec.get("reference_checkpoints", spec["checkpoints"])


def _folds(folds, tasks):
    ids = {row["task_id"] for row in tasks}
    seen, mapping = set(), {}
    if len(ids) != len(tasks) or len(folds) < 2:
        raise ValueError("Comparison needs distinct TRAIN tasks and saved task folds")
    for index, fold in enumerate(folds):
        training, evaluation = set(fold["train_task_ids"]), set(fold["validation_task_ids"])
        if (fold["fold"] != index or not evaluation or training & evaluation or training | evaluation != ids
                or seen & evaluation or len(evaluation) != len(fold["validation_task_ids"])
                or len(training) != len(fold["train_task_ids"])):
            raise ValueError("Invalid or overlapping frozen task folds")
        seen.update(evaluation)
        mapping.update({task: index for task in evaluation})
    if seen != ids or any(row["fold"] != mapping[row["task_id"]] for row in tasks):
        raise ValueError("Comparison task assignments differ from frozen folds")


def prepare_comparison(frozen_probe, reference_features, sources, spec, output):
    """Verify native TRAIN receipts and package checkpoint prompt IDs, without inference."""
    spec = validate_spec(spec)
    predictor = FrozenPredictor(frozen_probe)
    frozen, plan = predictor.manifest, predictor.plan
    reference_features, output = Path(reference_features).resolve(), Path(output).resolve()
    sources = sorted(Path(p).resolve() for p in sources)
    inputs = [Path(frozen_probe).resolve(), reference_features, *sources]
    if output.exists():
        raise FileExistsError("Choose a fresh comparison request directory")
    if not sources or len(set(sources)) != len(sources) or any(
            output == p or output in p.parents or p in output.parents for p in inputs):
        raise ValueError("Distinct input collections and a separate comparison output are required")
    references = reference_turns(spec)
    if not set(references) <= set(frozen["checkpoints"]) or frozen["layer"] != 32 or frozen["anchor"] != "pre_gen":
        raise ValueError("Reference must contain the frozen layer32 pre_gen checkpoints1,5,10")
    reference_config = json.loads((reference_features / "run_config.json").read_text())
    if digest(reference_config) != frozen["training_config_sha256"] or not is_qwen4(reference_config["model"]):
        raise ValueError("Reference collection differs from the frozen Qwen4 TRAIN fit")
    for name, expected in frozen["training_inputs"].items():
        if file_digest(reference_features / name) != expected:
            raise ValueError(f"Frozen TRAIN input changed: {name}")
    train = sorted((t for t in selected_tasks(plan) if t["probe_split"] == "train"), key=lambda t: t["task_id"])
    task_map = {t["task_id"]: t for t in train}
    folded = {task: f["fold"] for f in frozen["cross_validation"]["folds"] for task in f["validation_task_ids"]}
    examples = {turn: {r["task_id"]: r for r in frozen["checkpoint_models"][str(turn)]["source_samples"]}
                for turn in references}
    if any(set(rows) != set(task_map) for rows in examples.values()):
        raise ValueError("Comparison requires one frozen eligible rollout per TRAIN task at every checkpoint")
    tasks, reference = [], []
    for task in train:
        folder = reference_features / "episodes" / task["task_id"] / "rollout_000"
        record = _verified_episode(folder, task, plan_digest(plan), digest(reference_config))
        if record["rollout_k"] != 0 or not record["outcome"]["probe_eligible"]:
            raise ValueError("Comparison requires the original naturally completed TRAIN rollout")
        x, rows, layers = _episode_features(folder, record, task, reference_config)
        vectors = []
        for turn in references:
            vector, row = _selected_vector(x, rows, layers, layer=32, anchor="pre_gen", checkpoint=turn)
            sample = examples[turn][task["task_id"]]
            if (_vector_hash(vector) != sample["feature_sha256"] or row["prefix_sha256"] != sample["prefix_sha256"]
                    or sample["rollout_k"] != 0 or sample["episode_id"] != record["episode_id"]):
                raise ValueError("Reference feature/prefix identity differs from the frozen probe")
            vectors.append(vector.astype(np.float16))
        reference.append(vectors)
        tasks.append({**task, "rollout_k": 0, "episode_id": record["episode_id"],
                      "success": record["outcome"]["success"], "fold": folded[task["task_id"]], "requests": []})
    _folds(frozen["cross_validation"]["folds"], tasks)
    lookup = {t["task_id"]: t for t in tasks}
    claimed, source_evidence = set(), []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".comparison-", dir=output.parent) as temporary:
        work = Path(temporary) / "requests"
        work.mkdir()
        for source in sources:
            old_plan, config = read_rollout_config(source)
            if (config["partition"] not in ("train", "all")
                    or digest(config["model_identity"]) != frozen["model_identity_sha256"]):
                raise ValueError("Raw sources must contain the original TRAIN rollout model")
            admitted = {t["task_id"] for t in selected_tasks(old_plan)
                        if t["probe_split"] == "train" and t["task_id"] in task_map}
            if any(t != task_map[t["task_id"]] for t in selected_tasks(old_plan) if t["task_id"] in admitted):
                raise ValueError("Raw source changed a TRAIN task identity or partition")
            source_id = digest({"selection": file_digest(source / "selection.json"),
                                "config": file_digest(source / "run_config.json")})
            source_evidence.append(source_id)
            # Filter paths before reading markers: held-out episode contents are never opened.
            for record in completion_records(source, old_plan, config, task_ids=admitted):
                task_id = record["task_id"]
                if task_id in claimed or record["rollout_k"] != 0:
                    raise ValueError("Duplicate TRAIN task/rollout source")
                claimed.add(task_id)
                item = lookup[task_id]
                folder = source / "episodes" / task_id / "rollout_000"
                native = json.loads((folder / "native_outcome.json").read_text())
                if (record["episode_id"] != item["episode_id"] or not record["outcome"]["probe_eligible"]
                        or digest(record["model_identity"]) != frozen["model_identity_sha256"]
                        or record["outcome"]["success"] is not item["success"] or native.get("success") is not item["success"]):
                    raise ValueError("Raw TRAIN trace or native outcome differs from the frozen fit")
                journal = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
                for turn, trace in _receipts(folder, record, config, checkpoints=spec["checkpoints"]):
                    if turn in examples and trace["prompt_token_ids_sha256"] != examples[turn][task_id]["prefix_sha256"]:
                        raise ValueError("Raw prompt differs from the frozen checkpoint")
                    statistics = prefix_statistics(journal, turn, boundary="request")
                    if turn in examples and statistics != examples[turn][task_id]["prefix_statistics"]:
                        raise ValueError("Raw prefix baseline statistics changed")
                    relative = f"prompts/{task_id}/{turn:05d}.json"
                    atomic_json(work / relative, {"prompt_token_ids": trace["prompt_token_ids"]})
                    item["requests"].append({"checkpoint": turn, "file": relative,
                        "prompt_sha256": trace["prompt_token_ids_sha256"], "prompt_tokens": trace["prompt_tokens"],
                        "prefix_statistics": statistics,
                        "source_receipt_sha256": record["files"][f"agent_traces/turn_{turn:05d}/manifest.json"]})
                item["source_sha256"] = source_id
                item["source_completion_sha256"] = file_digest(folder / "completion.json")
        missing = [t["task_id"] for t in tasks if [r["checkpoint"] for r in t["requests"]] != spec["checkpoints"]]
        np.savez_compressed(work / "reference.npz", X=np.asarray(reference, dtype=np.float16))
        files = {p.relative_to(work).as_posix(): file_digest(p) for p in work.rglob("*") if p.is_file()}
        manifest = {"schema_version": 1, "purpose": PURPOSE, "spec": spec, "tasks": tasks,
                    "folds": frozen["cross_validation"]["folds"], "hidden_size": predictor.hidden_size,
                    "frozen_probe_sha256": predictor.probe_sha256, "source_sha256": sorted(source_evidence),
                    "rollout_model": reference_config["model"], "files": files,
                    "status": "ready" if not missing else "incomplete", "missing_tasks": missing,
                    "official_test_tasks_used": 0, "prepare_code_sha256": file_digest(Path(__file__))}
        atomic_json(work / "manifest.json", manifest)
        work.rename(output)
    return manifest


def load_requests(package, *, require_complete=True):
    package = Path(package)
    manifest = json.loads((package / "manifest.json").read_text())
    if manifest.get("purpose") != PURPOSE or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported TRAIN comparison package")
    validate_spec(manifest["spec"])
    _folds(manifest["folds"], manifest["tasks"])
    if any(t["probe_split"] != "train" or type(t["success"]) is not bool or t["rollout_k"] != 0
           for t in manifest["tasks"]):
        raise ValueError("Comparison packages admit only the frozen TRAIN rollout")
    if manifest["official_test_tasks_used"] != 0 or manifest["status"] not in ("ready", "incomplete"):
        raise ValueError("Invalid TRAIN-only comparison status")
    verify_files(package, manifest["files"], marker="manifest.json")
    missing = [t["task_id"] for t in manifest["tasks"]
               if [r["checkpoint"] for r in t["requests"]] != manifest["spec"]["checkpoints"]]
    if manifest["missing_tasks"] != missing or (not missing) != (manifest["status"] == "ready"):
        raise ValueError("Comparison coverage differs from the saved request manifest")
    if require_complete and missing:
        raise ValueError(f"Missing TRAIN checkpoint prompts; assignments retained: {missing}")
    with np.load(package / "reference.npz", allow_pickle=False) as archive:
        reference = archive["X"].copy()
    if reference.shape != (len(manifest["tasks"]), len(reference_turns(manifest["spec"])), manifest["hidden_size"]) or not np.isfinite(reference).all():
        raise ValueError("Invalid original TRAIN reference vectors")
    for task in manifest["tasks"]:
        for request in task["requests"]:
            if (request["file"] != f"prompts/{task['task_id']}/{request['checkpoint']:05d}.json"
                    or request["file"] not in manifest["files"]):
                raise ValueError("Prompt path differs from the committed TRAIN request")
            ids = json.loads((package / request["file"]).read_text())["prompt_token_ids"]
            if (not ids or len(ids) != request["prompt_tokens"] or digest(ids) != request["prompt_sha256"]
                    or len(ids) > manifest["rollout_model"]["expected_context_limit"]
                    or any(type(t) is not int or not 0 <= t < 248320 for t in ids)):
                raise ValueError("Saved exact checkpoint prompt IDs changed")
    return manifest, reference


def _completed(output, config, manifest):
    expected = {t["task_id"]: t for t in manifest["tasks"]}
    completed = set()
    for folder in (Path(output) / "episodes").glob("*/rollout_*"):
        task = expected.get(folder.parent.name)
        if task is None or folder.name != "rollout_000" or folder.is_symlink():
            raise ValueError("Unexpected comparison episode; held-out data is forbidden")
        marker = json.loads((folder / "completion.json").read_text())
        verify_files(folder, marker["files"])
        if (marker.get("task_id") != task["task_id"] or marker.get("episode_id") != task["episode_id"]
                or marker.get("config_sha256") != digest(config) or marker.get("request_sha256") != digest(task)):
            raise ValueError("Completed comparison task or extraction settings changed")
        completed.add(task["task_id"])
    return completed


def check_replay_destination(package, output, manifest, *, resume=False):
    """Check destination/receipts on CPU before allocating any model weights."""
    package, output = Path(package).resolve(), Path(output).resolve()
    if output == package or output in package.parents or package in output.parents:
        raise ValueError("Comparison replay output must be separate from its request package")
    path = output / "run_config.json"
    if path.exists():
        config = json.loads(path.read_text())
        if (not resume or config.get("purpose") != PURPOSE
                or config.get("package_sha256") != file_digest(package / "manifest.json")
                or config.get("spec") != manifest["spec"]
                or config.get("comparison_code_sha256") != file_digest(Path(__file__))):
            raise ValueError("Use --resume with the identical request package and extractor")
        _completed(output, config, manifest)
    elif output.exists() and any(p.name != ".collector.lock" for p in output.iterdir()):
        raise FileExistsError("Choose an empty comparison output")


def extract_request(engine, ids, spec):
    if spec.get("clear_cuda_cache"):
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.asarray(engine.extract_pre_generation_pooled(ids, layer_ids=spec["layers"], poolings=spec["poolings"]))


def _cuda_memory(*, reset=False):
    import torch
    if not torch.cuda.is_available():
        raise ValueError("Capacity validation requires a real CUDA GPU")
    torch.cuda.synchronize()
    if reset:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    return {"free_bytes": free, "total_bytes": total,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def capacity_comparison(package, output, engine):
    """Check the longest exact prompt at each checkpoint before admitting a batch."""
    manifest, reference = load_requests(package)
    spec = manifest["spec"]
    if spec["schema_version"] != 2:
        raise ValueError("Use the later-checkpoint capacity specification")
    validate_model(engine.model_info, {"model": manifest["rollout_model"]})
    if engine.model_info.get("qsa_score_query_chunk_size", 0) != spec["qsa_score_query_chunk_size"]:
        raise ValueError("Capacity extractor differs from the declared memory policy")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh capacity report directory")
    output.mkdir(parents=True)
    report = {"status": "running", "package_sha256": file_digest(Path(package) / "manifest.json"),
              "engine_sha256": digest(engine.model_info), "spec": spec, "trials": [],
              "maximum_allocated_fraction": .95, "official_test_tasks_used": 0}
    for turn in spec["checkpoints"]:
        choices = [(i, t, r) for i, t in enumerate(manifest["tasks"]) for r in t["requests"] if r["checkpoint"] == turn]
        index, task, request = max(choices, key=lambda row: (row[2]["prompt_tokens"], row[1]["task_id"]))
        trial = {"checkpoint": turn, "task_id": task["task_id"], "prompt_sha256": request["prompt_sha256"],
                 "prompt_tokens": request["prompt_tokens"]}
        started = time.monotonic()
        try:
            _cuda_memory(reset=True)
            ids = json.loads((Path(package) / request["file"]).read_text())["prompt_token_ids"]
            x = extract_request(engine, ids, spec)
            if x.shape != (len(spec["poolings"]), len(spec["layers"]), manifest["hidden_size"]) or not np.isfinite(x).all():
                raise ValueError("Capacity extraction returned invalid vectors")
            memory = _cuda_memory()
            trial.update(memory)
            if memory["peak_allocated_bytes"] > .95 * memory["total_bytes"]:
                raise ValueError("Capacity trial has less than five percent allocated-memory headroom")
            if turn in reference_turns(spec):
                old = reference[index, reference_turns(spec).index(turn)].astype(np.float32)
                control = x[spec["poolings"].index("last_token"), spec["layers"].index(32)].astype(np.float32)
                trial["reference_max_abs_error"] = float(np.max(np.abs(control - old)))
                trial["reference_mismatched_coordinates"] = int(np.count_nonzero(
                    ~np.isclose(control, old, rtol=spec["reference_rtol"], atol=spec["reference_atol"])))
                if not np.allclose(control, old, rtol=spec["reference_rtol"], atol=spec["reference_atol"]):
                    raise ValueError("Capacity control differs from the frozen activation")
            trial["status"] = "passed"
        except Exception as exc:
            trial.update(status="failed", error_class=type(exc).__name__, message=str(exc))
            report["status"] = "failed"
        trial["duration_seconds"] = time.monotonic() - started
        report["trials"].append(trial)
        atomic_json(output / "capacity.json", report)
        if trial["status"] != "passed":
            return report
    report["status"] = "passed"
    atomic_json(output / "capacity.json", report)
    return report


def verify_capacity(package, manifest, engine, path):
    if path is None:
        raise ValueError("Later checkpoint replay requires a successful capacity report")
    report = json.loads(Path(path).read_text())
    if (report.get("status") != "passed" or report.get("package_sha256") != file_digest(Path(package) / "manifest.json")
            or report.get("spec") != manifest["spec"] or report.get("official_test_tasks_used") != 0
            or [t["checkpoint"] for t in report.get("trials", [])] != manifest["spec"]["checkpoints"]
            or engine is not None and report.get("engine_sha256") != digest(engine.model_info)):
        raise ValueError("Capacity report is missing, failed, or differs from the prepared replay")
    for trial in report["trials"]:
        requests = [r for t in manifest["tasks"] for r in t["requests"] if r["checkpoint"] == trial["checkpoint"]]
        if (trial.get("status") != "passed" or trial["prompt_tokens"] != max(r["prompt_tokens"] for r in requests)
                or not any(r["prompt_sha256"] == trial["prompt_sha256"] for r in requests)
                or trial["peak_allocated_bytes"] > .95 * trial["total_bytes"]):
            raise ValueError("Capacity report did not validate the longest TRAIN prompt")


def replay_comparison(package, output, engine, *, resume=False, capacity_report=None):
    """One prefill per checkpoint captures every candidate; no generation or tools."""
    package, output = Path(package).resolve(), Path(output).resolve()
    manifest, reference = load_requests(package)
    check_replay_destination(package, output, manifest, resume=resume)
    validate_model(engine.model_info, {"model": manifest["rollout_model"]})
    spec = manifest["spec"]
    if spec["schema_version"] == 2:
        verify_capacity(package, manifest, engine, capacity_report)
    if engine.model_info.get("num_hidden_layers") != 40 or engine.model_info["hidden_size"] != manifest["hidden_size"]:
        raise ValueError("Comparison requires the saved forty-block Qwen4 architecture")
    config = {"purpose": PURPOSE, "package_sha256": file_digest(package / "manifest.json"), "spec": spec,
              "base_engine_info": engine.model_info, "comparison_code_sha256": file_digest(Path(__file__))}
    with output_lock(output):
        path = output / "run_config.json"
        if path.exists():
            if not resume or json.loads(path.read_text()) != config:
                raise ValueError("Use --resume with the identical request package and extractor")
        else:
            if any(p.name != ".collector.lock" for p in output.iterdir()):
                raise FileExistsError("Choose an empty comparison output")
            atomic_json(path, config)
        done = _completed(output, config, manifest)
        forward_passes = 0
        for index, task in enumerate(manifest["tasks"]):
            if task["task_id"] in done:
                continue
            features, errors = [], []
            for position, request in enumerate(task["requests"]):
                ids = json.loads((package / request["file"]).read_text())["prompt_token_ids"]
                x = extract_request(engine, ids, spec)
                forward_passes += 1
                if (x.shape != (len(spec["poolings"]), len(spec["layers"]), manifest["hidden_size"])
                        or x.dtype != np.float16 or not np.isfinite(x).all()):
                    raise ValueError("Invalid pooled pre-generation activation shape or values")
                control = x[spec["poolings"].index("last_token"), spec["layers"].index(32)].astype(np.float32)
                if request["checkpoint"] in reference_turns(spec):
                    old = reference[index, reference_turns(spec).index(request["checkpoint"])].astype(np.float32)
                    if not np.allclose(control, old, rtol=spec["reference_rtol"], atol=spec["reference_atol"]):
                        raise ValueError(f"Original layer32/last_token activation mismatch: {task['task_id']} turn{request['checkpoint']}")
                    errors.append(float(np.max(np.abs(control - old))))
                else:
                    errors.append(None)
                features.append(x.astype(np.float16))
            with tempfile.TemporaryDirectory(prefix=".comparison-", dir=output) as temporary:
                work = Path(temporary) / "episode"
                work.mkdir()
                np.savez_compressed(work / "features.npz", X=np.stack(features))
                publish_episode(work, output / "episodes" / task["task_id"] / "rollout_000",
                                {"task_id": task["task_id"], "episode_id": task["episode_id"],
                                 "config_sha256": digest(config), "request_sha256": digest(task),
                                 "reference_max_abs_errors": errors})
            done.add(task["task_id"])
        report = {"status": "complete", "completed_tasks": len(done), "official_test_tasks_used": 0,
                  "forward_passes_executed": forward_passes,
                  "forward_passes_if_fresh": sum(len(t["requests"]) for t in manifest["tasks"])}
        atomic_json(output / "status.json", report)
    return report


def fit_comparison(package, output, *, features=None, baseline_only=False):
    """Nested task CV selects (layer, pooling, C) on turn5; TEST is never accepted."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits

    manifest, reference = load_requests(package)
    spec = manifest["spec"]
    count = len(spec["checkpoints"])
    dtype = np.float64 if spec.get("classifier_dtype") == "float64" else np.float32
    order = sorted(range(len(manifest["tasks"])), key=lambda i: manifest["tasks"][i]["task_id"])
    tasks = [manifest["tasks"][i] for i in order]
    reference = reference[order]
    output = Path(output).resolve()
    inputs = [Path(package).resolve(), *([Path(features).resolve()] if features is not None else [])]
    if any(output == p or output in p.parents or p in output.parents for p in inputs):
        raise ValueError("Comparison fit output must be separate from inputs")
    if output.exists():
        raise FileExistsError("Choose a fresh comparison fit output")
    if baseline_only == (features is not None):
        raise ValueError("Choose either existing reference vectors or a complete comparison feature collection")
    y = np.array([int(t["success"]) for t in tasks])
    folds = np.array([t["fold"] for t in tasks])
    candidates = {}
    feature_config = None
    if baseline_only:
        if reference_turns(spec) != spec["checkpoints"]:
            raise ValueError("Later checkpoint fitting requires replay features; reference vectors are controls only")
        candidates["layer32/last_token"] = reference.astype(dtype)
    else:
        features = Path(features)
        feature_config = json.loads((features / "run_config.json").read_text())
        if (feature_config.get("purpose") != PURPOSE or feature_config.get("package_sha256") != file_digest(Path(package) / "manifest.json")
                or feature_config.get("spec") != spec):
            raise ValueError("Comparison features differ from the prepared TRAIN requests")
        done = _completed(features, feature_config, manifest)
        missing = [t["task_id"] for t in tasks if t["task_id"] not in done]
        if missing:
            raise ValueError(f"Incomplete comparison; original tasks/folds retained: {missing}")
        values = []
        for task in tasks:
            with np.load(features / "episodes" / task["task_id"] / "rollout_000/features.npz", allow_pickle=False) as archive:
                x = archive["X"].astype(dtype)
            if x.shape != (count, len(spec["poolings"]), len(spec["layers"]), manifest["hidden_size"]) or not np.isfinite(x).all():
                raise ValueError("Invalid comparison feature matrix")
            values.append(x)
        values = np.stack(values)
        positions = [spec["checkpoints"].index(turn) for turn in reference_turns(spec)]
        control = values[:, positions, spec["poolings"].index("last_token"), spec["layers"].index(32), :]
        if not np.allclose(control, reference, rtol=spec["reference_rtol"], atol=spec["reference_atol"]):
            raise ValueError("Comparison reference activations changed before probe fitting")
        for p, pool in enumerate(spec["poolings"]):
            for k, layer in enumerate(spec["layers"]):
                candidates[f"layer{layer}/{pool}"] = values[:, :, p, k, :]
    activation_names = list(candidates)
    statistics = np.array([[[r["prefix_statistics"][key] for key in ("generated_tokens", "elapsed_seconds")]
                            for r in task["requests"]] for task in tasks])
    candidates.update({key: statistics[:, :, i:i+1] for i, key in enumerate(("generated_tokens", "elapsed_seconds"))})
    predicted = {name: np.full((len(y), count), np.nan) for name in [*candidates, "inner_selected", "constant_prior"]}
    choices = []

    def probabilities(x, train, evaluation, checkpoint, c):
        probe = LinearProbe(c_reg=c, max_iter=1000)
        probe.fit(ActivationDataset(x[train, checkpoint], y[train], [0], pd.DataFrame()))
        return probe.predict(x[evaluation, checkpoint], return_proba=True)

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        selection_positions = range(count) if spec.get("selection_policy") == "per_checkpoint" else [spec["checkpoints"].index(spec["primary_checkpoint"])]
        for selection in selection_positions:
            for fold in sorted(set(folds)):
                train, evaluation = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                if (set(y[train]) != {0, 1} or min(Counter(y[train]).values()) < spec["inner_folds"]
                        or set(y[evaluation]) != {0, 1}):
                    raise ValueError("Insufficient outcome coverage for nested task folds")
                inner = list(StratifiedKFold(spec["inner_folds"], shuffle=True, random_state=spec["inner_seed"] + int(fold)).split(train, y[train]))
                best = {}
                positions = [selection] if spec.get("selection_policy") == "per_checkpoint" else range(count)
                for name, x in candidates.items():
                    scores = []
                    for c in spec["c_grid"]:
                        p = np.full(len(train), np.nan)
                        for a, b in inner:
                            p[b] = probabilities(x, train[a], train[b], selection, c)
                        scores.append({"c": c, "inner_log_loss": _metrics(y[train], p, np.ones(len(train)))["log_loss"]})
                    best[name] = min(scores, key=lambda r: r["inner_log_loss"])
                    for checkpoint in positions:
                        predicted[name][evaluation, checkpoint] = probabilities(x, train, evaluation, checkpoint, best[name]["c"])
                selected = min(activation_names, key=lambda name: best[name]["inner_log_loss"])
                for checkpoint in positions:
                    predicted["inner_selected"][evaluation, checkpoint] = predicted[selected][evaluation, checkpoint]
                    predicted["constant_prior"][evaluation, checkpoint] = y[train].mean()
                choices.append({"outer_fold": int(fold), "selection_checkpoint": spec["checkpoints"][selection],
                                "selected_candidate": selected, "selected_c": best[selected]["c"], "best_by_candidate": best,
                                "training_task_ids": [tasks[i]["task_id"] for i in train],
                                "evaluation_task_ids": [tasks[i]["task_id"] for i in evaluation]})
    scores = []
    for name, ps in predicted.items():
        if not np.isfinite(ps).all():
            raise ValueError("Incomplete out-of-fold predictions")
        for i, turn in enumerate(spec["checkpoints"]):
            scores.append({"candidate": name, "checkpoint": turn, **_metrics(y, ps[:, i], np.ones(len(y))),
                           "mean_fold_auc": float(np.mean([_metrics(y[folds == k], ps[folds == k, i], np.ones(sum(folds == k)))["failure_roc_auc"] for k in sorted(set(folds))]))})
    report = {"purpose": PURPOSE, "status": "complete", "mode": "existing_baseline_only" if baseline_only else "layer_pooling_comparison",
              "package_sha256": file_digest(Path(package) / "manifest.json"), "spec": spec, "tasks": len(tasks),
              "class_counts": {"success": int(y.sum()), "failure": int(len(y) - y.sum())},
              "folds": manifest["folds"], "outer_choices": choices, "scores": scores,
              "fit_code_sha256": file_digest(Path(__file__)), "feature_config_sha256": digest(feature_config),
              "interpretation": "Exploratory TRAIN development. Inner folds select layer/pooling/C using the declared checkpoint policy. Outer folds estimate that procedure. No final probe or TEST result is produced.",
              "official_test_tasks_used": 0}
    output.mkdir(parents=True)
    np.savez_compressed(output / "oof.npz", **predicted)
    atomic_json(output / "report.json", report)
    return report
