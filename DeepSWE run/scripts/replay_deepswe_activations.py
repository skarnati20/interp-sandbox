"""Extract layer-32 pre_gen features from committed vLLM rollout token IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark.deepswe.collection import completion_records
from src.benchmark.deepswe.common import atomic_json
from src.benchmark.deepswe.token_replay import read_rollout_config, replay_collection, train_coverage
from src.benchmark.deepswe.qwen4 import is_qwen4, load_replay_engine, validate_replay_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--check_train_coverage", action="store_true",
                        help="Report turn 5 TRAIN label coverage on CPU and exit")
    parser.add_argument("--service_config", type=Path,
                        help="Pinned Transformers model config for the replay GPU environment")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not args.check_train_coverage and (args.service_config is None or args.output_dir is None):
        parser.error("Replay requires --service_config and --output_dir")

    plan, raw = read_rollout_config(args.rollouts)
    records = completion_records(args.rollouts, plan, raw)
    if args.check_train_coverage and raw["partition"] == "test":
        parser.error("--check_train_coverage requires a collection with TRAIN rollouts")
    if raw["partition"] in ("train", "all"):
        coverage = train_coverage(plan, raw, records)
        ready = coverage["status"] == "ready"
        if args.check_train_coverage or not ready:
            print(json.dumps(coverage, indent=2))
            return 0 if ready else 1

    config = json.loads(args.service_config.read_text())
    model = raw["model"]
    if (config.get("model") != model["model"] or config.get("model_revision") != model["model_revision"]
            or config.get("tokenizer", config["model"]) != model["model"]
            or config.get("tokenizer_revision", config["model_revision"]) != model["model_revision"]
            or config.get("context_limit") != model["expected_context_limit"]):
        raise ValueError("Replay config does not match the rollout's checkpoint and context budget")
    config.update(layer_ids=[32], anchors=["pre_gen"])
    if is_qwen4(model):
        validate_replay_config(config, model)
    elif is_qwen4(config):
        raise ValueError("Qwen4 replay cannot be used for a different rollout model")

    with TemporaryDirectory(prefix="deepswe-replay-engine-") as temporary:
        engine = load_replay_engine(config, temporary)
        status = replay_collection(args.rollouts, args.output_dir, engine, resume=args.resume)
    if "collection_task_ids" in raw:
        # Scope progress to the explicit new-TRAIN batch; full plan coverage
        # (including the reused traces) remains in the report's partitions.
        requested = set(raw["collection_task_ids"])
        status["requested_missing"] = [pair for pair in status["requested_missing"] if pair[0] in requested]
        status["status"] = "incomplete" if status["requested_missing"] else "complete"
        atomic_json(args.output_dir / "replay_status.json", status)
    print(json.dumps(status, indent=2))
    return 0 if status["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
