"""
DeepSWE Trajectory Replay & Activation Extraction Script.
Replays Jacob's DeepSWE agent trajectories (from jd06/DeepSWE-Qwen4-35B-A3B-Replays)
through an open-weight LLM without sequence truncation, extracts residual-stream
activations at specified anchors, and persists sharded features ('feat.shard*.npz'
and 'meta.shard*.jsonl') for interpretability and probing experiments.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Optional

# Ensure repository root is in Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi, login

from src.activations import ActivationExtractor
from src.replay.replay_runner import ReplayRunner
from src.traces.deepswe import DeepSWETraces


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect activations for Jacob's DeepSWE traces (no sequence truncation)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen4-35B-A3B-FP8",
        help="Hugging Face model ID (default: Qwen/Qwen4-35B-A3B-FP8)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="jd06/DeepSWE-Qwen4-35B-A3B-Replays",
        help="Hugging Face dataset ID (default: jd06/DeepSWE-Qwen4-35B-A3B-Replays)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="/tmp/deepswe_trajectories",
        help="Local directory to cache downloaded rollout files (default: /tmp/deepswe_trajectories)",
    )
    parser.add_argument(
        "--max_trajectories",
        type=int,
        default=None,
        help="Maximum number of trajectories to replay (default: None = replay all)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum turns per trajectory before stopping (default: None = replay all turns)",
    )
    parser.add_argument(
        "--step_stride",
        type=int,
        default=1,
        help="Extract activations every N turns (default: 1 = every turn; e.g. 5 for turns 0, 5, 10, ...)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[8, 16, 20, 24, 28, 32, 36, 38],
        help="Transformer layer indices to extract (default: 8 16 20 24 28 32 36 38)",
    )
    parser.add_argument(
        "--anchors",
        type=str,
        nargs="+",
        default=["post_gen", "pre_gen"],
        choices=["post_gen", "pre_gen", "first_gen", "mean_gen", "mean_prompt", "mean_all", "thought_end"],
        help="Anchor tokens to extract (default: post_gen pre_gen)",
    )
    parser.add_argument(
        "--shard_size",
        type=int,
        default=200,
        help="Maximum number of step samples per shard file (default: 200)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/runs/deepswe_replay",
        help="Directory to persist feature shards and run summary (default: data/runs/deepswe_replay)",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="If specified, the HF token to use to upload the activations (falls back to HF_TOKEN when --hf_repo_name is set)",
    )
    parser.add_argument(
        "--hf_repo_name",
        type=str,
        default=None,
        help="If specified, the target Hugging Face dataset repo ID (e.g. username/deepswe-activations)",
    )
    parser.add_argument(
        "--hf_path_in_repo",
        type=str,
        default=None,
        help="Optional subfolder inside the HF dataset repository",
    )
    parser.add_argument(
        "--hf_public",
        action="store_true",
        help="Make the uploaded HF dataset repository public (default: private)",
    )
    return parser.parse_args()


def prepare_hf_upload(
    hf_token: Optional[str],
    hf_repo_name: Optional[str],
) -> Optional[HfApi]:
    """Validate HF upload arguments and authenticate upfront before running replay."""
    if hf_token and not hf_repo_name:
        raise ValueError("Must specify --hf_repo_name when --hf_token is provided.")

    if not hf_repo_name:
        return None

    resolved_token = hf_token or os.environ.get("HF_TOKEN")
    if not resolved_token:
        raise ValueError(
            "Must specify --hf_token (or set HF_TOKEN env var) when --hf_repo_name is provided."
        )

    login(token=resolved_token, add_to_git_credential=False)
    api = HfApi(token=resolved_token)
    user_info = api.whoami()
    username = user_info.get("name", "Authenticated User")
    print(f"Authenticated with Hugging Face as: {username}")
    return api


def upload_to_huggingface(
    api: HfApi,
    output_path: Path,
    repo_id: str,
    path_in_repo: Optional[str],
    public: bool,
    model_name: str,
) -> None:
    is_private = not public
    print(
        f"\nUploading activations to https://huggingface.co/datasets/{repo_id} "
        f"(private={is_private})..."
    )
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=is_private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(output_path.resolve()),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload DeepSWE replay activations for {model_name}",
    )
    dest = f"{repo_id}/{path_in_repo}" if path_in_repo else repo_id
    print(f"Upload complete: https://huggingface.co/datasets/{dest}")


def main():
    args = parse_args()
    if args.step_stride < 1:
        raise ValueError(f"--step_stride must be >= 1, got {args.step_stride}")

    output_path = Path(args.output_dir)
    max_trajectories = (
        None
        if (args.max_trajectories is None or args.max_trajectories <= 0)
        else args.max_trajectories
    )

    # Validate HF credentials upfront so auth issues fail fast before replay
    hf_api = prepare_hf_upload(args.hf_token, args.hf_repo_name)

    print("=" * 65)
    print("DeepSWE Trajectory Replay & Feature Harvesting")
    print("=" * 65)
    print(f"Model:               {args.model}")
    print(f"Dataset / Path:      {args.dataset}")
    print(f"Cache Directory:     {args.cache_dir}")
    print(f"Max Trajectories:    {max_trajectories or 'All'}")
    print(f"Max Steps / Traj:    {args.max_steps or 'All'}")
    print(f"Step Stride:         {args.step_stride}")
    print("Max Seq Length:      Unlimited (no truncation)")
    print(f"Target Layers:       {args.layers or 'All Layers'}")
    print(f"Anchors:             {args.anchors}")
    print(f"Shard Size:          {args.shard_size}")
    print(f"Output Directory:    {output_path.resolve()}")
    if args.hf_repo_name:
        print(f"HF Upload Target:    {args.hf_repo_name}" + (f"/{args.hf_path_in_repo}" if args.hf_path_in_repo else ""))
    print("=" * 65)

    # 1. Initialize DeepSWE Trace Adapter
    print("\n[1/3] Initializing DeepSWE trace adapter...")
    trace_adapter = DeepSWETraces(
        dataset_path=args.dataset,
        cache_dir=args.cache_dir,
    )

    # 2. Initialize Activation Extractor (No sequence truncation)
    print("\n[2/3] Loading model engine into memory...")
    extractor = ActivationExtractor(
        model=args.model,
        max_seq_len=None,
    )

    # 3. Initialize and Run ReplayRunner
    print("\n[3/3] Starting trace replay and activation harvesting...")
    runner = ReplayRunner(
        extractor=extractor,
        trace_adapter=trace_adapter,
        output_dir=output_path,
        layer_ids=args.layers,
        anchors=args.anchors,
        shard_size=args.shard_size,
        verbose=True,
    )

    results = runner.run_replay(
        max_trajectories=max_trajectories,
        max_steps=args.max_steps,
        step_stride=args.step_stride,
    )

    total_episodes = len(results)
    successes = sum(1 for r in results if r["is_success"])
    rate = (successes / total_episodes) * 100 if total_episodes > 0 else 0.0

    print("\n" + "=" * 65)
    print(f"Replay Complete! Success Rate: {rate:.1f}% ({successes}/{total_episodes})")
    print(f"Saved feature shards to {output_path / 'features'}")
    print(f"Saved run summary to {output_path / 'run_summary.parquet'}")
    print("=" * 65)

    if hf_api is not None and args.hf_repo_name:
        upload_to_huggingface(
            api=hf_api,
            output_path=output_path,
            repo_id=args.hf_repo_name,
            path_in_repo=args.hf_path_in_repo,
            public=args.hf_public,
            model_name=args.model,
        )


if __name__ == "__main__":
    main()
