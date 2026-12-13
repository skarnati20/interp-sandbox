"""Prepare TRAIN-only layer/pooling prompts, replay them, or compare probes locally."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.qwen4 import load_replay_engine, validate_replay_config
from src.benchmark.deepswe.representation_comparison import (
    capacity_comparison, check_replay_destination, fit_comparison, load_requests, prepare_comparison,
    replay_comparison, verify_capacity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Verify TRAIN receipts and save exact checkpoint prompts on CPU")
    prepare.add_argument("--frozen_probe", type=Path, required=True)
    prepare.add_argument("--reference_features", type=Path, required=True)
    prepare.add_argument("--sources", type=Path, nargs="+", required=True)
    prepare.add_argument("--spec", type=Path, default=Path("configs/deepswe/comparison.qwen4_fp8.json"))
    prepare.add_argument("--output_dir", type=Path, required=True)
    replay = commands.add_parser("replay", help="Explicit GPU-only extraction; never starts a pod")
    replay.add_argument("--requests", type=Path, required=True)
    replay.add_argument("--service_config", type=Path, required=True)
    replay.add_argument("--output_dir", type=Path, required=True)
    replay.add_argument("--resume", action="store_true")
    replay.add_argument("--capacity_report", type=Path)
    capacity = commands.add_parser("capacity", help="Test longest TRAIN prompts on a separately authorized GPU")
    capacity.add_argument("--requests", type=Path, required=True)
    capacity.add_argument("--service_config", type=Path, required=True)
    capacity.add_argument("--output_dir", type=Path, required=True)
    fit = commands.add_parser("fit", help="CPU nested task CV; never reads official TEST data")
    fit.add_argument("--requests", type=Path, required=True)
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path)
    source.add_argument("--baseline_only", action="store_true", help="Use only the already saved block32/last-token activations")
    fit.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_comparison(args.frozen_probe, args.reference_features, args.sources,
                                    json.loads(args.spec.read_text()), args.output_dir)
        summary = {"status": result["status"], "train_tasks": len(result["tasks"]),
                   "checkpoint_prompts": sum(len(t["requests"]) for t in result["tasks"]),
                   "missing_tasks": result["missing_tasks"], "official_test_tasks_used": 0}
    elif args.command in ("replay", "capacity"):
        manifest, _ = load_requests(args.requests)  # Fail missing/changed inputs before model loading.
        if args.command == "replay":
            check_replay_destination(args.requests, args.output_dir, manifest, resume=args.resume)
            if manifest["spec"]["schema_version"] == 2:
                verify_capacity(args.requests, manifest, None, args.capacity_report)
        config = json.loads(args.service_config.read_text())
        validate_replay_config(config, manifest["rollout_model"])
        if manifest["spec"]["schema_version"] == 2:
            config["qsa_score_query_chunk_size"] = manifest["spec"]["qsa_score_query_chunk_size"]
        with TemporaryDirectory(prefix="deepswe-comparison-engine-") as temporary:
            engine = load_replay_engine(config, temporary)
            if args.command == "capacity":
                summary = capacity_comparison(args.requests, args.output_dir, engine)
            else:
                summary = replay_comparison(args.requests, args.output_dir, engine, resume=args.resume,
                                            capacity_report=args.capacity_report)
    else:
        result = fit_comparison(args.requests, args.output_dir, features=args.features, baseline_only=args.baseline_only)
        summary = {"status": result["status"], "mode": result["mode"], "train_tasks": result["tasks"],
                   "scores": [r for r in result["scores"] if r["candidate"] in ("inner_selected", "constant_prior")],
                   "official_test_tasks_used": 0}
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] in ("ready", "complete", "passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
