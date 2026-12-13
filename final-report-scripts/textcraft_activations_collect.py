from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import HfApi, login

from src.activations import ActivationExtractor
from src.benchmark.textcraft import CraftingTree, TextCraftBenchmark
from src.runner import Runner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TextCraft Agent Data Collection & Sharded Feature Extraction"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-Coder-7B-Instruct",
        help="Hugging Face model ID (e.g. Qwen/Qwen2.5-Coder-7B-Instruct, Qwen/Qwen3.8-27B)",
    )
    parser.add_argument(
        "--num_tasks",
        type=int,
        default=None,
        help="Number of TextCraft tasks to generate and run (default: None; run all 544 unique tasks)",
    )
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=1,
        help="Number of rollouts per task (default: 1)",
    )
    parser.add_argument(
        "--min_depth",
        type=int,
        default=1,
        help="Minimum recipe depth for goal selection (default: 1)",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="Maximum recipe depth for goal selection (optional)",
    )
    parser.add_argument(
        "--max_distractors",
        type=int,
        default=10,
        help="Maximum distractor recipes shown in prompt (default: 10; use 0-2 for easy mode)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=35,
        help="Hard ceiling / fallback step cap per episode (default: 35)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Max tokens generated per turn (default: 512; use 2048+ for thinking models)",
    )
    parser.add_argument(
        "--no_think",
        action="store_true",
        help="Pass enable_thinking=False to chat template when supported (e.g. Qwen3 / Qwen3.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic task generation (default: 42)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Specific layer indices to extract (default: None = all layers; e.g. --layers 20)",
    )
    parser.add_argument(
        "--anchors",
        type=str,
        nargs="+",
        default=["post_gen", "pre_gen"],
        choices=["post_gen", "pre_gen"],
        help="Anchors to extract (default: post_gen pre_gen)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature (0.0 = greedy, >0.0 for sampling across rollouts)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/runs/textcraft_qwen7b",
        help="Directory to persist feature shards and parquet summaries",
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
        help="If specified, the target Hugging Face dataset repo ID (e.g. username/textcraft-activations)",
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


def resolve_num_tasks(
    num_tasks: Optional[int],
    min_depth: int,
    max_depth: Optional[int],
) -> int:
    """Resolve `num_tasks=None` to the total number of unique craftable goals in range."""
    if num_tasks is not None:
        return num_tasks

    recipes_path = REPO_ROOT / "src" / "benchmark" / "textcraft" / "recipes.json"
    tree = CraftingTree(recipes_path)
    items = [
        item
        for item, depth in tree.item_recipes_min_depth(min_depth)
        if max_depth is None or depth <= max_depth
    ]
    return len(items)


def prepare_hf_upload(
    hf_token: Optional[str],
    hf_repo_name: Optional[str],
) -> Optional[HfApi]:
    """Validate HF upload arguments and authenticate upfront before running collection."""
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
        commit_message=f"Upload TextCraft activations for {model_name}",
    )
    dest = f"{repo_id}/{path_in_repo}" if path_in_repo else repo_id
    print(f"Upload complete: https://huggingface.co/datasets/{dest}")


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_dir)

    # Validate HF credentials upfront so auth issues fail fast before rollouts
    hf_api = prepare_hf_upload(args.hf_token, args.hf_repo_name)

    resolved_num_tasks = resolve_num_tasks(
        num_tasks=args.num_tasks,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    print("=" * 60)
    print("TextCraft Activation Collection")
    print("=" * 60)
    print(f"Model:            {args.model}")
    print(f"Num Tasks:        {resolved_num_tasks}" + (" (all)" if args.num_tasks is None else ""))
    print(f"Rollouts / Task:  {args.n_rollouts}")
    print(f"Depth Range:      {args.min_depth}..{args.max_depth or 'max'}")
    print(f"Max Distractors:  {args.max_distractors}")
    print(f"Max Steps Cap:    {args.max_steps} (dynamic per-task)")
    print(f"Max New Tokens:   {args.max_new_tokens}")
    print(f"Thinking Mode:    {'Disabled (--no_think)' if args.no_think else 'Model Default'}")
    print(f"Temperature:      {args.temperature}")
    print(f"Target Layers:    {args.layers or 'All Layers'}")
    print(f"Anchors:          {args.anchors}")
    print(f"Output Directory: {output_path.resolve()}")
    if args.hf_repo_name:
        print(f"HF Upload Target: {args.hf_repo_name}" + (f"/{args.hf_path_in_repo}" if args.hf_path_in_repo else ""))
    print("=" * 60)

    print("\n[1/3] Loading model engine...")
    extractor = ActivationExtractor(
        model=args.model,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=False if args.no_think else None,
    )

    print("\n[2/3] Initializing TextCraft crafting environment...")
    benchmark = TextCraftBenchmark(
        num_tasks=resolved_num_tasks,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        max_distractors=args.max_distractors,
        max_steps=args.max_steps,
        seed=args.seed,
        balanced=True,
    )
    total_tasks = len(benchmark.list_tasks())
    print(f"  -> Initialized {total_tasks} TextCraft tasks.")

    print("\n[3/3] Starting episode rollouts and activation harvesting...")
    runner = Runner(
        extractor=extractor,
        benchmark=benchmark,
        output_dir=output_path,
        layer_ids=args.layers,
        anchors=args.anchors,
    )

    results = runner.run_benchmark(
        max_tasks=total_tasks,
        max_steps=args.max_steps,
        dynamic_steps=True,
        n_rollouts=args.n_rollouts,
        temperature=args.temperature,
    )

    total_episodes = len(results)
    successes = sum(1 for r in results if r["is_success"])
    rate = (successes / total_episodes) * 100 if total_episodes > 0 else 0.0

    print("\n" + "=" * 60)
    print(f"Collection Complete! Success Rate: {rate:.1f}% ({successes}/{total_episodes})")
    print(f"Feature shards: {output_path / 'features'}")
    print(f"Run summary:    {output_path / 'run_summary.parquet'}")
    print("=" * 60)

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
