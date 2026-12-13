"""TRAIN-only scalar baselines from the observed assistant prefix."""
import hashlib
import json
import math

import numpy as np

FEATURES = {"token_count": "generated_tokens", "elapsed_time": "elapsed_seconds"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_statistics(value):
    if (not isinstance(value, dict) or set(value) != {"generated_tokens", "elapsed_seconds"}
            or type(value["generated_tokens"]) is not int or value["generated_tokens"] < 0
            or type(value["elapsed_seconds"]) not in (int, float)
            or not math.isfinite(value["elapsed_seconds"]) or value["elapsed_seconds"] < 0):
        raise ValueError("Invalid outcome-free prefix statistics")
    return value


def prefix_statistics(events, checkpoint, *, boundary="response"):
    """Read through this response only; never use terminal time or later tokens.

    Old journals without token receipts return None rather than inventing data.
    """
    if boundary not in ("request", "response"):
        raise ValueError("Unknown prefix statistics boundary")
    event_kind = "assistant_request_started" if boundary == "request" else "assistant_response"
    prefix = []
    for event in events:
        if event.get("event") in ("verification_start", "terminal_outcome"):
            break
        prefix.append(event)
        if event.get("event") == event_kind and event.get("assistant_turn") == checkpoint:
            break
    responses = [event for event in prefix if event.get("event") == "assistant_response"]
    starts = [event for event in prefix if event.get("event") == "episode_start"]
    admitted = checkpoint - int(boundary == "request")
    if (not prefix or prefix[-1].get("event") != event_kind or prefix[-1].get("assistant_turn") != checkpoint
            or [event.get("assistant_turn") for event in responses] != list(range(1, admitted + 1))):
        raise ValueError("Prefix journal does not cover the exact checkpoint")
    if boundary == "response" and all("completion_tokens" not in event for event in responses):
        return None
    if (len(starts) != 1 or prefix[0] is not starts[0]
            or any(type(event.get("monotonic_ns")) is not int or event["monotonic_ns"] < 0 for event in prefix)
            or any(b["monotonic_ns"] < a["monotonic_ns"] for a, b in zip(prefix, prefix[1:]))
            or any(type(event.get("completion_tokens")) is not int or event["completion_tokens"] < 0 for event in responses)):
        raise ValueError("Invalid checkpoint token/time journal receipts")
    return validate_statistics({"generated_tokens": sum(event["completion_tokens"] for event in responses),
                                "elapsed_seconds": (prefix[-1]["monotonic_ns"] - starts[0]["monotonic_ns"]) / 1e9})


def _evidence(episodes):
    missing = [{key: item[key] for key in ("task_id", "rollout_k", "episode_id")}
               for item in episodes if item.get("prefix_statistics") is None]
    for item in episodes:
        if item.get("prefix_statistics") is not None:
            validate_statistics(item["prefix_statistics"])
    return missing, _digest(episodes)


def fit_baselines(episodes, *, c_reg, max_iter):
    """Use the same LinearProbe estimator/hyperparameters as the activation fit."""
    from src.probe.probes.linear_probe import LinearProbe
    from src.store import ActivationDataset
    import pandas as pd

    missing, source_hash = _evidence(episodes)
    info = {"status": "unavailable_missing_prefix_statistics" if missing else "frozen_train_only",
            "source_episodes_sha256": source_hash, "missing_train_episodes": missing,
            "training_weighting": "equal episode weight, matching the activation probe", "models": {}}
    if not missing:
        y = np.asarray([item["success"] for item in episodes])
        for name, feature in FEATURES.items():
            x = np.asarray([[item["prefix_statistics"][feature]] for item in episodes], dtype=np.float64)
            probe = LinearProbe(c_reg=c_reg, max_iter=max_iter)
            probe.fit(ActivationDataset(x, y, [0], pd.DataFrame()))
            info["models"][name] = {"feature": feature, "mean": float(probe.scaler.mean_[0]),
                                    "scale": float(probe.scaler.scale_[0]), "coef": float(probe.classifier.coef_[0, 0]),
                                    "intercept": float(probe.classifier.intercept_[0])}
    return {**info, "baseline_sha256": _digest(info)}


def validate_baselines(info, episodes):
    missing, source_hash = _evidence(episodes)
    status = "unavailable_missing_prefix_statistics" if missing else "frozen_train_only"
    if (not isinstance(info, dict) or info.get("status") != status
            or info.get("source_episodes_sha256") != source_hash or info.get("missing_train_episodes") != missing
            or info.get("baseline_sha256") != _digest({key: value for key, value in info.items() if key != "baseline_sha256"})
            or not isinstance(info.get("models"), dict) or set(info["models"]) != (set() if missing else set(FEATURES))):
        raise ValueError("Frozen prefix baseline evidence is inconsistent")
    for name, model in info["models"].items():
        if (not isinstance(model, dict) or set(model) != {"feature", "mean", "scale", "coef", "intercept"}
                or model["feature"] != FEATURES[name]
                or any(type(model[key]) not in (int, float) or not math.isfinite(model[key])
                       for key in ("mean", "scale", "coef", "intercept")) or model["scale"] <= 0):
            raise ValueError("Invalid frozen scalar baseline parameters")
    return info


def predict_baselines(info, statistics):
    if info.get("status") != "frozen_train_only":
        return {}
    statistics = validate_statistics(statistics)
    predictions = {}
    for name, model in info["models"].items():
        logit = (statistics[model["feature"]] - model["mean"]) / model["scale"] * model["coef"] + model["intercept"]
        p_success = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
        predictions[name] = {"p_success": p_success, "p_failure": 1 - p_success}
    return predictions
