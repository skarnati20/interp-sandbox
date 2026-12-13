"""Freeze a DeepSWE task selection, calibration exclusion, and exact probe holdout."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.plans import create_plan, extend_training_plan, save_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["experiment", "calibration", "pilot"], default="experiment")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num_tasks", type=int)
    selection.add_argument("--task_numbers", type=int, nargs="+")
    selection.add_argument("--task_ids", nargs="+")
    parser.add_argument("--selection_seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--train_tasks", type=int)
    parser.add_argument("--eval_tasks", type=int)
    parser.add_argument("--train_numbers", type=int, nargs="+")
    parser.add_argument("--eval_numbers", type=int, nargs="+")
    parser.add_argument("--train_ids", nargs="+")
    parser.add_argument("--eval_ids", nargs="+")
    parser.add_argument("--split_by", choices=["task_id", "repository"], default="task_id")
    parser.add_argument("--exclude_calibration", type=Path, help="Saved calibration-mode plan whose IDs must be excluded")
    parser.add_argument("--extend_train_plan", type=Path, help="Version a larger experiment retaining every existing TRAIN task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    options = vars(args).copy()
    path = options.pop("output")
    options["calibration_plan"] = options.pop("exclude_calibration")
    parent = options.pop("extend_train_plan")
    try:
        if parent is not None:
            forbidden = ("num_tasks", "task_numbers", "task_ids", "train_numbers", "eval_numbers", "train_ids", "eval_ids", "calibration_plan")
            if any(options[key] is not None for key in forbidden) or args.mode != "experiment" or args.split_by != "task_id":
                raise ValueError("Training extension uses its parent's selection/exclusion and task holdout")
            plan = extend_training_plan(parent, train_tasks=40 if args.train_tasks is None else args.train_tasks,
                                        eval_tasks=20 if args.eval_tasks is None else args.eval_tasks,
                                        selection_seed=args.selection_seed, split_seed=args.split_seed)
        else:
            plan = create_plan(**options)
        save_plan(plan, path)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(plan['tasks'])} DeepSWE tasks ({plan['mode']}) to {path}")
    if plan["mode"] == "experiment":
        print(f"Probe training: {len(plan['train'])}; evaluation: {len(plan['test'])}; holdout: {plan['split_by']}")
    print("Saved identities and partitions remain fixed across models, failures, and resumed collection.")
    return plan


if __name__ == "__main__":
    main()
