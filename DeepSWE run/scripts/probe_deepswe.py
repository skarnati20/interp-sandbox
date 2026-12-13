"""Train and freeze checkpoint LinearProbes using completed DeepSWE TRAIN tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.forecast import DEFAULT_CHECKPOINTS, freeze_probe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True, help="New directory for immutable numeric weights and training manifest")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--anchor", default="post_gen")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--c_reg", type=float, default=1.0)
    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--cv_folds", type=int, help="Optional TRAIN-only CV for legacy plans; new plans save CV settings")
    parser.add_argument("--cv_seed", type=int, default=42)
    parser.add_argument("--c_grid", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--primary_checkpoint", type=int, default=5)
    args = parser.parse_args(argv)
    cv = None if args.cv_folds is None else {"folds": args.cv_folds, "seed": args.cv_seed, "c_grid": args.c_grid,
                                            "primary_checkpoint": args.primary_checkpoint,
                                            "selection_metric": "task_weighted_log_loss"}
    manifest = freeze_probe(args.plan, args.data_dir, args.output_dir, layer=args.layer, anchor=args.anchor,
                            checkpoints=args.checkpoints, c_reg=args.c_reg, max_iter=args.max_iter, cross_validation=cv)
    summary = {key: manifest[key] for key in ("probe_sha256", "plan_sha256", "checkpoints", "polarity")}
    if "cross_validation" in manifest:
        summary["cross_validation"] = {"folds": len(manifest["cross_validation"]["folds"]),
                                       "selected_c_reg": manifest["cross_validation"]["selected_c_reg"]}
    print(json.dumps(summary, indent=2))
    return manifest


if __name__ == "__main__":
    main()
