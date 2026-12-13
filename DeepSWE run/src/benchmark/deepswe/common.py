"""Small, shared provenance and publication helpers for DeepSWE."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

REPLAY_PRIMARY_CHECKPOINTS = (1, 5)
REPLAY_CHECKPOINTS = (*REPLAY_PRIMARY_CHECKPOINTS, 10)
REPLAY_CHECKPOINT_OPTIONS = (REPLAY_PRIMARY_CHECKPOINTS, REPLAY_CHECKPOINTS)
REPLAY_FEATURE_ORIGIN = "vllm_exact_token_replay"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def rollout_protocol_sha256(config):
    """Bind vLLM TRAIN and TEST to the same outcome and acting protocol."""
    fields = ("n_rollouts", "workers", "seed", "seed_schedule", "max_agent_turns", "agent_timeout_seconds",
              "verifier_timeout_seconds", "command_timeout_seconds", "wall_clock_seconds", "checkpoints",
              "outcome_policy", "min_train_tasks_per_class")
    model = {key: value for key, value in config["model"].items() if key not in ("base_url", "api_key_env")}
    images = config.get("image_lock")
    if images and images.get("partition") in ("train", "test"):
        # Each partition freezes its own images. The shared protocol binds the
        # complete plan/catalog, while exact resume still binds the entire lock.
        images = {"scope": "partition-v1", **{key: images[key] for key in
                  ("schema_version", "benchmark", "plan_sha256", "catalog_sha256", "source", "platform")}}
    return digest({"model": model, "image_lock": images, **{key: config.get(key) for key in fields}})


def activation_turns(config, n_steps, *, outcome=None):
    capture = config.get("activation_capture", "all")
    if capture == "replay" or (config.get("feature_origin") == REPLAY_FEATURE_ORIGIN
                               and outcome is not None and not outcome["probe_eligible"]):
        return []
    if capture == "checkpoints":
        return [turn for turn in config["checkpoints"] if turn <= n_steps]
    return list(range(1, n_steps + 1))


def verify_natural_replay_label(outcome):
    if (outcome["probe_eligible"] and (outcome.get("termination") != "Submitted"
                                      or outcome.get("cutoff_reasons") or outcome.get("budget_exhausted"))):
        raise ValueError("vLLM probe labels require a natural submission without cutoffs")


def cutoff_report(records):
    """Summarize published rollouts with cutoffs independently of verifier labels."""
    details = []
    for row in records:
        outcome = row["outcome"]
        reasons = outcome.get("cutoff_reasons")
        if reasons is None:
            reasons = [outcome["classification"]] if outcome["censored"] else []
        if reasons:
            details.append({"task_id": row["task_id"], "rollout_k": row["rollout_k"], "reasons": reasons,
                            "output_limit_turns": outcome.get("output_limit_turns", [])})
    counts = Counter(reason for item in details for reason in item["reasons"])
    return {"rollout_count": len(details), "by_reason": dict(sorted(counts.items())), "rollouts": details}


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_source(root: Path, name: str) -> dict:
    release = json.loads(Path(__file__).with_name("release.json").read_text())["sources"][name]
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != release["revision"]:
        raise ValueError(f"{name} must use pinned source revision {release['revision']}")
    subprocess.run(["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--"],
                   check=True, capture_output=True)
    paths = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"], text=True).split("\0")
    observed = {path: file_digest(root / path) for path in paths if path}
    if observed != release["files"]:
        raise ValueError(f"{name} tracked source contents differ from the frozen release")
    return {"revision": revision, "tree_sha256": release["tree_sha256"]}


def verify_files(directory: Path, files: dict, *, marker: str = "completion.json") -> None:
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing committed artifact inventory")
    actual = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Committed artifact contains a symlink: {path}")
        if path.is_file() and path != directory / marker:
            actual.add(path.relative_to(directory).as_posix())
    if set(files) != actual:
        raise ValueError(f"Incomplete or unexpected committed artifact inventory: {directory}")
    for relative, expected in files.items():
        path = directory / relative
        if (Path(relative).is_absolute() or ".." in Path(relative).parts
                or not path.resolve().is_relative_to(directory.resolve())
                or file_digest(path) != expected):
            raise ValueError(f"Committed artifact hash mismatch: {relative}")


def publish_episode(folder: Path, destination: Path, completion: dict) -> None:
    files = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Episode publication does not accept symlinks")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = file_digest(path)
    if destination.exists() or (folder / "completion.json").exists():
        raise FileExistsError("Refusing to replace a published episode or completion marker")
    atomic_json(folder / "completion.json", {**completion, "files": files})
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(destination)


def storage_preflight(output: Path) -> None:
    """Check the real writer and transaction rename on owned output scratch only."""
    import numpy as np
    from src.store import ShardWriter

    output.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".deepswe-storage-", dir=output) as temporary:
            root = Path(temporary)
            attempt = root / "attempts" / "attempt"
            writer = ShardWriter(attempt / "features", layer_ids=[0])
            writer.add_step(np.ones((1, 4), dtype=np.float16), {"preflight": True})
            writer.close()
            atomic_json(attempt / "state.json", {"ready": False})
            atomic_json(attempt / "state.json", {"ready": True})
            destination = root / "episodes" / "task" / "rollout_000"
            publish_episode(attempt, destination, {"preflight": True})
            marker = json.loads((destination / "completion.json").read_text())
            verify_files(destination, marker["files"])
            with np.load(next((destination / "features").glob("feat.*.npz")), allow_pickle=False) as archive:
                if archive["X"].shape != (1, 1, 4) or not np.isfinite(archive["X"]).all():
                    raise ValueError("Storage feature round trip failed")
    except Exception as exc:
        raise ValueError(f"DeepSWE storage preflight failed before inference: {exc}") from exc
