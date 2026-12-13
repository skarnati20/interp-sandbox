"""Check fixed DeepSWE reference/empty cases with an existing CPU Docker daemon."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Saved calibration-mode plan containing only tasks1,2,3")
    parser.add_argument("--image_lock", type=Path, required=True, help="Immutable cached image lock for that exact plan")
    parser.add_argument("--output", type=Path, required=True, help="New directory for retained native evidence")
    parser.add_argument("--task_numbers", type=int, nargs="+", help="Optional nonempty subset of the saved calibration task numbers")
    parser.add_argument("--deepswe_dir", type=Path, default=Path("external/deepswe/deep-swe"))
    parser.add_argument("--pier_dir", type=Path, default=Path("external/deepswe/pier"))
    parser.add_argument("--mini_dir", type=Path, default=Path("external/deepswe/mini-swe-agent"))
    args = parser.parse_args(argv)
    from src.benchmark.deepswe.images import load_image_lock
    from src.benchmark.deepswe.plans import load_plan
    from src.benchmark.deepswe.preflight import run_preflight
    plan = load_plan(args.plan)
    report = run_preflight(args.deepswe_dir, args.pier_dir, args.mini_dir, plan, load_image_lock(args.image_lock, plan),
                           args.output, task_numbers=args.task_numbers)
    print(f"DeepSWE CPU preflight: {report['status']}; report {args.output.resolve() / 'preflight.json'}")
    print("Reference solutions must pass; empty submissions must fail. No model endpoint was used.")
    if report["status"] != "passed" or not report["ready"]:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
