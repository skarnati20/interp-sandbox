"""Immutable DeepSWE task selections, calibration exclusions, and probe holdouts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

import pandas as pd

from src.probe.manifest import create_split_manifest, save_split_manifest

DEFAULT_CATALOG = Path(__file__).with_name("catalog.json")
DEFAULT_RELEASE = Path(__file__).with_name("release.json")
UPSTREAM_REVISION = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
PIER_REVISION = "b26211ed2bbee6d145f6b8c5b80e39f18b296f08"
MINI_SWE_REVISION = "04d809ceab9df28f9adaed044884180159172930"
LABEL_TARGET = "verifier_success"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_release() -> dict:
    release = json.loads(DEFAULT_RELEASE.read_text())
    expected = {"benchmark": UPSTREAM_REVISION, "pier": PIER_REVISION, "mini_swe_agent": MINI_SWE_REVISION}
    if release.get("benchmark") != "deepswe" or release.get("task_count") != 113:
        raise ValueError("Unsupported DeepSWE release")
    for name, revision in expected.items():
        source = release["sources"][name]
        if source["revision"] != revision or digest(source["files"]) != source["tree_sha256"]:
            raise ValueError(f"Invalid frozen DeepSWE source manifest: {name}")
    return release


def catalog_digest(catalog: dict) -> str:
    return digest({**catalog, "tasks": sorted(catalog["tasks"], key=lambda task: task["task_number"])})


def load_catalog(path: str | Path = DEFAULT_CATALOG) -> dict:
    catalog = json.loads(Path(path).read_text())
    if not isinstance(catalog, dict):
        raise ValueError("DeepSWE catalog must be an object")
    tasks = catalog.get("tasks", [])
    if (catalog.get("benchmark") != "deepswe" or len(tasks) != 113
            or any(type(task.get("task_number")) is not int for task in tasks)
            or sorted(task["task_number"] for task in tasks) != list(range(1, 114))):
        raise ValueError("DeepSWE catalog must contain the 113 frozen native tasks")
    ordered = sorted(tasks, key=lambda task: task["task_number"])
    ids = [task.get("task_id") for task in ordered]
    if (any(not isinstance(task_id, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", task_id) for task_id in ids)
            or ids != sorted(set(ids)) or catalog_digest(catalog) != load_release()["catalog_sha256"]):
        raise ValueError("DeepSWE catalog identity or content hash differs from the frozen release")
    return catalog


def _seed(value, name):
    if type(value) is not int or not 0 <= value < 2 ** 32:
        raise ValueError(f"{name} must be an integer in [0, 2**32)")
    return value


def _identities(values, name, catalog, *, numbers=False):
    expected = int if numbers else str
    if (not isinstance(values, list) or not values or any(type(value) is not expected for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{name} must contain distinct {'integer numbers' if numbers else 'native task IDs'}")
    mapping = {task["task_number" if numbers else "task_id"]: task for task in catalog["tasks"]}
    unknown = set(values) - mapping.keys()
    if unknown:
        raise ValueError(f"Unknown {name}: {sorted(unknown)}")
    return sorted((dict(mapping[value]) for value in values), key=lambda task: task["task_number"])


def _repository_partition(tasks: list[dict], train_count: int, seed: int) -> dict:
    groups = {}
    for task in tasks:
        groups.setdefault(task["repository"], []).append(task["task_id"])
    repositories = sorted(groups)
    random.Random(seed).shuffle(repositories)
    reachable = {0: ()}
    for repository in repositories:
        for count, chosen in list(reachable.items()):
            total = count + len(groups[repository])
            if total <= train_count and total not in reachable:
                reachable[total] = (*chosen, repository)
    if train_count not in reachable:
        raise ValueError(f"Repository holdout cannot assign exactly {train_count} training tasks from these selected groups")
    train_repositories = set(reachable[train_count])
    return {"group_by": ["task_id"],
            "train": [[task["task_id"]] for task in tasks if task["repository"] in train_repositories],
            "test": [[task["task_id"]] for task in tasks if task["repository"] not in train_repositories]}


def create_plan(*, num_tasks=None, task_numbers=None, task_ids=None, selection_seed=42, split_seed=42,
                train_tasks=None, eval_tasks=None, train_numbers=None, eval_numbers=None,
                train_ids=None, eval_ids=None, split_by="task_id", mode="experiment", calibration_plan=None,
                catalog=None) -> dict:
    catalog = load_catalog() if catalog is None else catalog
    if catalog_digest(catalog) != catalog_digest(load_catalog()):
        raise ValueError("Use the frozen DeepSWE catalog")
    _seed(selection_seed, "selection_seed")
    _seed(split_seed, "split_seed")
    if (type(mode) is not str or type(split_by) is not str
            or mode not in {"experiment", "calibration", "pilot"} or split_by not in {"task_id", "repository"}):
        raise ValueError("Choose an explicit DeepSWE mode and task_id/repository holdout")
    if sum(value is not None for value in (num_tasks, task_numbers, task_ids)) > 1:
        raise ValueError("Choose num_tasks, task_numbers, or task_ids")
    exclusion = None
    if calibration_plan is not None:
        if mode == "calibration":
            raise ValueError("A calibration plan cannot recursively exclude another calibration plan")
        calibration = load_plan(calibration_plan) if isinstance(calibration_plan, (str, Path)) else calibration_plan
        excluded = selected_tasks(calibration)
        if calibration["mode"] != "calibration":
            raise ValueError("Calibration exclusion requires a saved calibration-mode plan")
        exclusion = {"plan_sha256": plan_digest(calibration), "task_ids": sorted(task["task_id"] for task in excluded),
                     "plan": calibration}
    excluded_ids = set(exclusion["task_ids"]) if exclusion else set()
    available = [dict(task) for task in sorted(catalog["tasks"], key=lambda task: task["task_number"])
                 if task["task_id"] not in excluded_ids]
    numeric = train_numbers is not None or eval_numbers is not None
    named = train_ids is not None or eval_ids is not None
    explicit = numeric or named
    if numeric and named:
        raise ValueError("Choose numbered or native-ID partition memberships, not both")
    if mode != "experiment" and any(value is not None for value in (train_tasks, eval_tasks, train_numbers, eval_numbers, train_ids, eval_ids)):
        raise ValueError("Calibration and pilot plans have no probe partition assignments")
    if explicit:
        left, right = (train_numbers, eval_numbers) if numeric else (train_ids, eval_ids)
        if left is None or right is None:
            raise ValueError("Provide both training and evaluation identity lists")
        if num_tasks is not None or train_tasks is not None or eval_tasks is not None:
            raise ValueError("Explicit memberships cannot be combined with sampling or partition counts")
        train = _identities(left, "training tasks", catalog, numbers=numeric)
        test = _identities(right, "evaluation tasks", catalog, numbers=numeric)
        if {task["task_id"] for task in train} & {task["task_id"] for task in test}:
            raise ValueError("Training and evaluation tasks must be disjoint")
        tasks = sorted(train + test, key=lambda task: task["task_number"])
        if task_numbers is not None or task_ids is not None:
            selected = _identities(task_numbers if task_numbers is not None else task_ids, "selected tasks", catalog,
                                   numbers=task_numbers is not None)
            if selected != tasks:
                raise ValueError("Explicit partitions must cover exactly the selected task membership")
    elif task_numbers is not None or task_ids is not None:
        tasks = _identities(task_numbers if task_numbers is not None else task_ids, "selected tasks", catalog,
                            numbers=task_numbers is not None)
    elif num_tasks is not None:
        if type(num_tasks) is not int or not 1 <= num_tasks <= len(available):
            raise ValueError(f"num_tasks must be between 1 and {len(available)} after calibration exclusion")
        tasks = sorted(random.Random(selection_seed).sample(available, num_tasks), key=lambda task: task["task_number"])
    else:
        if mode != "experiment":
            raise ValueError("Calibration and pilot modes require an explicit selection")
        tasks = available
    if {task["task_id"] for task in tasks} & excluded_ids:
        raise ValueError("Selected tasks overlap the excluded calibration plan")
    plan = {**{key: value for key, value in catalog.items() if key != "tasks"},
            "catalog_sha256": catalog_digest(catalog), "mode": mode, "label_target": LABEL_TARGET,
            "selection_seed": selection_seed, "split_seed": split_seed, "split_by": split_by,
            "calibration_exclusion": exclusion, "tasks": tasks}
    if mode == "experiment":
        if explicit:
            plan.update(group_by=["task_id"], train=[[task["task_id"]] for task in train],
                        test=[[task["task_id"]] for task in test])
        else:
            if (type(train_tasks) is not int or type(eval_tasks) is not int or train_tasks < 1 or eval_tasks < 1
                    or train_tasks + eval_tasks != len(tasks)):
                raise ValueError("Positive exact train_tasks/eval_tasks must cover all selected tasks")
            split = (_repository_partition(tasks, train_tasks, split_seed) if split_by == "repository"
                     else create_split_manifest(pd.DataFrame(tasks), eval_size=eval_tasks, seed=split_seed))
            plan.update(split)
        plan["partition_counts"] = {"train": len(plan["train"]), "test": len(plan["test"])}
    selected_tasks(plan)
    return plan


def selected_tasks(plan: dict) -> list[dict]:
    if not isinstance(plan, dict):
        raise ValueError("A saved DeepSWE plan must be an object")
    catalog = load_catalog()
    if (plan.get("catalog_sha256") != catalog_digest(catalog)
            or any(plan.get(key) != value for key, value in catalog.items() if key != "tasks")):
        raise ValueError("Plan differs from the frozen DeepSWE catalog/source versions")
    if plan.get("label_target") != LABEL_TARGET:
        raise ValueError("DeepSWE probe target must remain verifier_success")
    _seed(plan.get("selection_seed"), "selection_seed")
    _seed(plan.get("split_seed"), "split_seed")
    mode, split_by = plan.get("mode"), plan.get("split_by")
    if (type(mode) is not str or type(split_by) is not str
            or mode not in {"experiment", "calibration", "pilot"} or split_by not in {"task_id", "repository"}):
        raise ValueError("Invalid saved DeepSWE plan mode or holdout policy")
    by_id = {task["task_id"]: task for task in catalog["tasks"]}
    saved = plan.get("tasks")
    if (not isinstance(saved, list) or not saved
            or any(not isinstance(task, dict) or type(task.get("task_id")) is not str or task != by_id.get(task.get("task_id"))
                   or type(task.get("task_number")) is not int for task in saved)
            or len({task["task_id"] for task in saved}) != len(saved)):
        raise ValueError("Saved task identities/numbers/content do not match the catalog")
    tasks = sorted(saved, key=lambda task: task["task_number"])
    if "calibration_exclusion" not in plan:
        raise ValueError("Saved plans must explicitly record calibration exclusion or null")
    exclusion = plan["calibration_exclusion"]
    if exclusion is not None:
        if mode == "calibration" or not isinstance(exclusion, dict):
            raise ValueError("Invalid recursive calibration exclusion")
        calibration = exclusion.get("plan", {})
        if not isinstance(calibration, dict) or calibration.get("mode") != "calibration":
            raise ValueError("Excluded plan must be a calibration plan")
        excluded = selected_tasks(calibration)
        if (exclusion.get("plan_sha256") != plan_digest(calibration)
                or exclusion.get("task_ids") != sorted(task["task_id"] for task in excluded)
                or set(exclusion["task_ids"]) & {task["task_id"] for task in tasks}):
            raise ValueError("Calibration exclusion hash/membership is invalid or overlaps the experiment")
    if mode != "experiment":
        if any(key in plan for key in ("group_by", "train", "test", "partition_counts")):
            raise ValueError("Calibration and pilot plans cannot fabricate probe splits")
        return [{**task, "probe_split": None} for task in tasks]
    if plan.get("group_by") != ["task_id"]:
        raise ValueError("Probe manifests must group by native task_id")
    assignments = {}
    for partition in ("train", "test"):
        groups = plan.get(partition)
        if not isinstance(groups, list) or not groups:
            raise ValueError("Both probe partitions must be nonempty")
        for group in groups:
            if not isinstance(group, list) or len(group) != 1 or not isinstance(group[0], str) or group[0] in assignments:
                raise ValueError("Duplicate, conflicting, or invalid probe task assignment")
            assignments[group[0]] = partition
    if set(assignments) != {task["task_id"] for task in tasks}:
        raise ValueError("Probe partitions must cover exactly the selected tasks")
    if plan.get("partition_counts") != {"train": len(plan["train"]), "test": len(plan["test"])}:
        raise ValueError("Saved exact partition counts differ from task memberships")
    if split_by == "repository":
        repositories = {partition: {task["repository"] for task in tasks if assignments[task["task_id"]] == partition}
                        for partition in ("train", "test")}
        if repositories["train"] & repositories["test"]:
            raise ValueError("Repository holdout leaks a repository across probe partitions")
    return [{**task, "probe_split": assignments[task["task_id"]]} for task in tasks]


def plan_digest(plan: dict) -> str:
    selected_tasks(plan)
    return digest(plan)


def save_plan(plan: dict, path: str | Path) -> None:
    selected_tasks(plan)
    path = Path(path)
    if plan["mode"] == "experiment":
        save_split_manifest(plan, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")


def load_plan(path: str | Path) -> dict:
    plan = json.loads(Path(path).read_text())
    selected_tasks(plan)
    return plan


def extend_training_plan(parent, *, train_tasks=40, eval_tasks=20, selection_seed=42, split_seed=42):
    """Version a larger experiment, retaining every parent TRAIN task in TRAIN.

    Keep the original selected tasks, add only the required catalog identities,
    and repartition the previously held-out/uncollected pool without labels.
    The parent manifest is never modified.
    """
    parent = load_plan(parent) if isinstance(parent, (str, Path)) else parent
    previous = selected_tasks(parent)
    if parent["mode"] != "experiment" or parent["split_by"] != "task_id":
        raise ValueError("Training extension requires a task-disjoint experiment parent")
    _seed(selection_seed, "selection_seed")
    _seed(split_seed, "split_seed")
    retained = sorted(task["task_id"] for task in previous if task["probe_split"] == "train")
    if (type(train_tasks) is not int or type(eval_tasks) is not int or train_tasks < len(retained)
            or eval_tasks < 1 or train_tasks + eval_tasks < len(previous)):
        raise ValueError("Extension counts must retain the selected tasks and every parent TRAIN task")
    catalog = load_catalog()
    selected = {task["task_id"] for task in previous}
    exclusion = parent["calibration_exclusion"]
    excluded = set(exclusion["task_ids"]) if exclusion else set()
    available = sorted(task["task_id"] for task in catalog["tasks"] if task["task_id"] not in selected | excluded)
    count = train_tasks + eval_tasks - len(previous)
    if count > len(available):
        raise ValueError("Not enough unused catalog tasks for the requested extension")
    added = random.Random(selection_seed).sample(available, count)
    pool = sorted((selected | set(added)) - set(retained))
    test = sorted(random.Random(split_seed).sample(pool, eval_tasks))
    plan = create_plan(train_ids=sorted((set(pool) - set(test)) | set(retained)), eval_ids=test,
                       selection_seed=selection_seed, split_seed=split_seed,
                       calibration_plan=exclusion["plan"] if exclusion else None)
    plan["training_extension"] = {"parent_plan_sha256": plan_digest(parent),
                                  "retained_train_task_ids": retained, "added_task_ids": sorted(added),
                                  "policy": "retain parent TRAIN; repartition uncollected pool without outcomes"}
    plan["cross_validation"] = {"folds": 4, "seed": 42, "c_grid": [0.01, 0.1, 1.0, 10.0],
                                "primary_checkpoint": 5, "selection_metric": "task_weighted_log_loss"}
    selected_tasks(plan)
    return plan


def plan_report(plan: dict, records: list[dict], rollouts: int = 1) -> dict:
    tasks = selected_tasks(plan)
    if type(rollouts) is not int or rollouts < 1:
        raise ValueError("rollouts must be a positive integer")
    by_id = {task["task_id"]: task for task in tasks}
    completed = set()
    for record in records:
        task_id, rollout = record.get("task_id"), record.get("rollout_k")
        if task_id not in by_id or type(rollout) is not int or not 0 <= rollout < rollouts:
            raise ValueError("Collected task/rollout is outside the saved plan")
        if (task_id, rollout) in completed:
            raise ValueError("Duplicate collected task/rollout")
        for key in ("task_number", "repository", "probe_split"):
            if key in record and (record[key] != by_id[task_id][key]
                                  or key == "task_number" and type(record[key]) is not int):
                raise ValueError(f"Collected {key} conflicts with the saved plan")
        completed.add((task_id, rollout))
    missing, partitions = [], {}
    for task in tasks:
        counts = partitions.setdefault(task["probe_split"] or plan["mode"],
                                       {"planned_tasks": 0, "completed_tasks": 0, "missing_tasks": 0})
        counts["planned_tasks"] += 1
        absent = [index for index in range(rollouts) if (task["task_id"], index) not in completed]
        if absent:
            missing.append({**{key: task[key] for key in ("task_number", "task_id", "repository", "probe_split")},
                            "missing_rollouts": absent})
            counts["missing_tasks"] += 1
        else:
            counts["completed_tasks"] += 1
    return {"mode": plan["mode"], "planned_tasks": len(tasks), "planned_episodes": len(tasks) * rollouts,
            "completed_tasks": len(tasks) - len(missing), "completed_episodes": len(completed),
            "missing_tasks": missing, "partitions": partitions}
