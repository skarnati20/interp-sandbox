"""Combine verified TRAIN replay features under a new plan without replaying tokens."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.training import merge_training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True, help="Replay feature collections, not raw vLLM rollouts")
    parser.add_argument("--output_dir", type=Path, required=True, help="Fresh output; source bytes remain unchanged")
    parser.add_argument("--allow_incomplete", action="store_true", help="Prepare a preview reporting missing TRAIN episodes; cannot freeze a CV probe")
    args = parser.parse_args(argv)
    report = merge_training(args.plan, args.sources, args.output_dir, allow_incomplete=args.allow_incomplete)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
