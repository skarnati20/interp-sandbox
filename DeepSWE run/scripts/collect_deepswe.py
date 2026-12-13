"""Collect a frozen DeepSWE plan with native mini/Pier and optional live forecasts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.collection import collect
from src.benchmark.deepswe.plans import load_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--deepswe_dir", type=Path, default=Path("external/deepswe/deep-swe"))
    parser.add_argument("--pier_dir", type=Path, default=Path("external/deepswe/pier"))
    parser.add_argument("--mini_dir", type=Path, default=Path("external/deepswe/mini-swe-agent"))
    parser.add_argument("--partition", choices=["all", "train", "test"], default="all")
    parser.add_argument("--probe_dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--new_train_only", action="store_true", help="Collect only added TRAIN tasks; reuse parent TRAIN features separately")
    parser.add_argument("--max_infrastructure_retries", type=int, default=2,
                        help="Extra attempts per missing task after a recoverable error; 0 disables automatic recovery")
    parser.add_argument("--retry_backoff_seconds", type=float, default=30)
    parser.add_argument("--recovery_timeout_seconds", type=float, default=120,
                        help="How long to wait for the same model service to become available")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.new_train_only:
        config["new_train_only"] = True
    status = collect(args.output_dir, load_plan(args.plan), config,
                     deepswe_dir=args.deepswe_dir, pier_dir=args.pier_dir, mini_dir=args.mini_dir,
                     image_lock=json.loads(args.images.read_text()), partition=args.partition,
                     resume=args.resume, probe_dir=args.probe_dir,
                     max_infrastructure_retries=args.max_infrastructure_retries,
                     retry_backoff_seconds=args.retry_backoff_seconds, recovery_timeout_seconds=args.recovery_timeout_seconds)
    print(json.dumps(status, indent=2))
    return 0 if status["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
