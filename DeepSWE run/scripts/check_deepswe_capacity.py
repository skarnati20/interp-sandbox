"""Check synthetic one-token context capacity on an already authorized GPU service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.capacity import CapacityCheckError, STAGES, check_capacity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="DeepSWE collection JSON containing model endpoint settings")
    parser.add_argument("--output_dir", type=Path, required=True, help="New capacity_only directory; never a benchmark collection")
    parser.add_argument("--stages", type=int, nargs="+", default=STAGES)
    parser.add_argument("--stage_timeout_seconds", type=float, default=3600)
    parser.add_argument("--wall_clock_seconds", type=float, default=14400)
    parser.add_argument("--artifact_timeout_seconds", type=float, default=180)
    parser.add_argument("--cache_dir", type=Path, help="Already populated immutable tokenizer cache; no automatic download")
    args = parser.parse_args(argv)
    try:
        report = check_capacity(json.loads(args.config.read_text()), args.output_dir, stages=args.stages,
                                stage_timeout_seconds=args.stage_timeout_seconds, wall_clock_seconds=args.wall_clock_seconds,
                                artifact_timeout_seconds=args.artifact_timeout_seconds, cache_dir=args.cache_dir)
    except CapacityCheckError as error:
        # The report is redacted; an arbitrary chained provider exception may not be.
        print(json.dumps(error.report, indent=2, allow_nan=False))
        raise SystemExit(1) from None
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
