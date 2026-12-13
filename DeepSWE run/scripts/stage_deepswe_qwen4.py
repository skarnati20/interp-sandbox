"""Stage verified Qwen4 metadata by default; full weights require --with_weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.qwen4 import release, verify_kernel_snapshot, verify_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--with_weights", action="store_true", help="Also download the 60 GB FP8 checkpoint")
    parser.add_argument("--offline", action="store_true", help="Use cached files only")
    args = parser.parse_args(argv)
    from huggingface_hub import snapshot_download
    pinned = release()
    names = list(pinned["files"])
    if args.with_weights:
        names += list(pinned["weights"])
    snapshot = snapshot_download(pinned["model"], revision=pinned["revision"], cache_dir=args.cache_dir,
                                 allow_patterns=names, local_files_only=args.offline)
    verify_snapshot(snapshot, weights=args.with_weights)
    kernel = pinned["fp8_kernel"]
    kernel_snapshot = snapshot_download(kernel["repo_id"], revision=kernel["revision"], cache_dir=args.cache_dir,
                                       allow_patterns=list(kernel["files"]), local_files_only=args.offline)
    verify_kernel_snapshot(kernel_snapshot)
    print(json.dumps({"snapshot": snapshot, "weights_staged": args.with_weights,
                      "kernel_snapshot": kernel_snapshot, "revision": pinned["revision"], "status": "verified"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
