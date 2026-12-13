"""Lock selected DeepSWE acting/verifier images before collection (Docker required)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.images import lock_images
from src.benchmark.deepswe.plans import load_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--deepswe_dir", type=Path, default=Path("external/deep-swe"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pull", action="store_true", help="Explicitly fetch selected mutable tags before resolving immutable digests")
    parser.add_argument("--partition", choices=["all", "train", "test"], default="all")
    args = parser.parse_args(argv)
    lock = lock_images(load_plan(args.plan), args.deepswe_dir, args.output, pull=args.pull, partition=args.partition)
    print(f"Locked {len(lock['tasks'])} linux/amd64 acting/verifier image pairs to {args.output}")
    print("Cached image IDs are retained; no unrelated containers or images are removed.")
    return lock


if __name__ == "__main__":
    main()
