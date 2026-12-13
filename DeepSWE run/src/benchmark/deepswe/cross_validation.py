"""TRAIN-only task folds and regularization selection for checkpoint probes."""
from __future__ import annotations

from collections import Counter
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.probe.probes.linear_probe import LinearProbe
from src.store import ActivationDataset
from .baselines import FEATURES
from .common import digest


def validate_settings(settings):
    if not isinstance(settings, dict) or set(settings) != {"folds", "seed", "c_grid", "primary_checkpoint", "selection_metric"}:
        raise ValueError("CV requires explicit folds, seed, C grid, primary checkpoint and selection metric")
    folds, seed, grid = settings["folds"], settings["seed"], settings["c_grid"]
    if (type(folds) is not int or folds < 2 or type(seed) is not int or not 0 <= seed < 2**32
            or not isinstance(grid, (list, tuple)) or not grid
            or any(type(c) not in (int, float) or not math.isfinite(c) or c <= 0 for c in grid)
            or len(set(grid)) != len(grid) or type(settings["primary_checkpoint"]) is not int
            or settings["primary_checkpoint"] < 1 or settings["selection_metric"] != "task_weighted_log_loss"):
        raise ValueError("Invalid task cross-validation settings")
    return {**settings, "c_grid": sorted(float(c) for c in grid)}


def _key(row):
    return row["task_id"], row["rollout_k"], row["episode_id"]


def _metrics(y, probabilities, weights):
    failure = 1 - probabilities
    return {"log_loss": float(log_loss(y, probabilities, sample_weight=weights, labels=[0, 1])),
            "failure_brier": float(np.average((failure - (1 - y))**2, weights=weights)),
            "failure_roc_auc": float(roc_auc_score(1 - y, failure, sample_weight=weights)),
            "accuracy": float(np.average((failure >= 0.5) == (y == 0), weights=weights)),
            "false_failure_rate": float(np.average(failure[y == 1] >= 0.5, weights=weights[y == 1])),
            "failure_recall": float(np.average(failure[y == 0] >= 0.5, weights=weights[y == 0]))}


def select_regularization(samples, settings, *, max_iter=1000):
    """Reuse task folds at every checkpoint; select C using turn 5 only.

    Multiple rollouts stay together, and each task has total scoring weight one.
    Mixed-outcome tasks form their own stratum; insufficient strata fail loudly.
    Normalization and the classifier are fitted afresh inside each training fold.
    """
    settings = validate_settings(settings)
    primary = settings["primary_checkpoint"]
    if primary not in samples:
        raise ValueError("The primary CV checkpoint has no eligible TRAIN samples")
    ordered = {turn: sorted(rows, key=lambda item: _key(item[2])) for turn, rows in samples.items()}
    source = [item[2] for item in ordered[primary]]
    labels = {_key(row): int(y) for _, y, row in ordered[primary]}
    if len(labels) != len(source) or any(y not in (0, 1) for y in labels.values()):
        raise ValueError("CV requires distinct binary labeled TRAIN episodes")
    for examples in ordered.values():
        if [(_key(row), int(y)) for _, y, row in examples] != sorted(labels.items()):
            raise ValueError("CV checkpoint comparisons require the same TRAIN episodes and labels")
    task_labels = {}
    for key, label in labels.items():
        task_labels.setdefault(key[0], set()).add(label)
    tasks = sorted(task_labels)
    strata = ["mixed" if len(task_labels[task]) > 1 else str(next(iter(task_labels[task]))) for task in tasks]
    counts = Counter(strata)
    if min(counts.values(), default=0) < settings["folds"]:
        raise ValueError(f"CV needs at least {settings['folds']} tasks in each outcome stratum; found {dict(counts)}")
    splitter = StratifiedKFold(n_splits=settings["folds"], shuffle=True, random_state=settings["seed"])
    fold_records, row_folds = [], np.full(len(source), -1, dtype=int)
    for fold, (train, validation) in enumerate(splitter.split(tasks, strata)):
        train_ids, validation_ids = [tasks[i] for i in train], [tasks[i] for i in validation]
        indexes = np.asarray([i for i, row in enumerate(source) if row["task_id"] in validation_ids])
        row_folds[indexes] = fold
        fold_records.append({"fold": fold, "train_task_ids": train_ids, "validation_task_ids": validation_ids})
    y = np.asarray(list(labels.values()), dtype=np.int64)
    task_counts = Counter(row["task_id"] for row in source)
    weights = np.asarray([1 / task_counts[row["task_id"]] for row in source])
    candidates = []
    for c in settings["c_grid"]:
        checkpoint_reports = {}
        for turn, examples in ordered.items():
            matrices = {"activation": np.stack([vector for vector, _, _ in examples])}
            missing = any(row.get("prefix_statistics") is None for _, _, row in examples)
            if not missing:
                matrices.update({name: np.asarray([[row["prefix_statistics"][feature]] for _, _, row in examples])
                                 for name, feature in FEATURES.items()})
            reports = {}
            for name, x in matrices.items():
                oof, fold_metrics = np.empty(len(y)), []
                for fold in range(settings["folds"]):
                    train, validation = np.flatnonzero(row_folds != fold), np.flatnonzero(row_folds == fold)
                    if set(y[train]) != {0, 1} or set(y[validation]) != {0, 1}:
                        raise ValueError("Every CV training and validation fold needs both outcome classes")
                    probe = LinearProbe(c_reg=c, max_iter=max_iter)
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", ConvergenceWarning)
                        probe.fit(ActivationDataset(x[train], y[train], [0], pd.DataFrame()))
                    oof[validation] = probe.predict(x[validation], return_proba=True)
                    fold_metrics.append({"fold": fold, **_metrics(y[validation], oof[validation], weights[validation])})
                reports[name] = {"metrics": _metrics(y, oof, weights), "fold_metrics": fold_metrics,
                                 "out_of_fold": [{**{key: row[key] for key in ("task_id", "rollout_k", "episode_id")},
                                                  "fold": int(row_folds[i]), "success": int(y[i]),
                                                  "p_success": float(oof[i]), "p_failure": float(1 - oof[i])}
                                                 for i, row in enumerate(source)]}
            checkpoint_reports[str(turn)] = {"models": reports, "prefix_baselines_status":
                                             "unavailable_missing_prefix_statistics" if missing else "available"}
        candidates.append({"c_reg": c, "checkpoints": checkpoint_reports})
    # Grid order breaks ties toward stronger regularization; checkpoints/baselines
    # do not participate in choosing the primary activation probe's C.
    best = min(candidates, key=lambda item: item["checkpoints"][str(primary)]["models"]["activation"]["metrics"]["log_loss"])
    report = {"settings": settings, "folds": fold_records, "folds_sha256": digest(fold_records),
              "tasks": len(tasks), "episodes": len(source), "selected_c_reg": best["c_reg"],
              "normalization": "fit on training fold only", "scoring_weighting": "equal total weight per task",
              "threshold": 0.5, "candidates": candidates,
              "interpretation": "TRAIN development scores used for selection; final performance requires untouched TEST"}
    return best["c_reg"], report
