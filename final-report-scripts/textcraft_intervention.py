from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import HfApi, login
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

from src.activations import ActivationExtractor, ExtractionResult
from src.benchmark.textcraft import TextCraftBenchmark
from src.hf import download_activations
from src.probe.probes.linear_probe import LinearProbe
from src.probe.split import rebalance_dataset
from src.steering.steerers.centroid import CentroidSteerer
from src.store import ShardReader, ShardWriter, save_run_summary


SEED = 42
C_REG = 0.1
MAX_STEPS = 35


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run 5-fold Cross-Validation Steering on Textcraft Activations"
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        default="skarnati20/textcraft-final-qwen7b-activations",
        help="Hugging Face dataset repo containing TextCraft activations (default: skarnati20/textcraft-full-qwen7b-activations)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Hugging Face API token (not needed for public datasets)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-Coder-7B-Instruct",
        help="Model identifier or local checkpoint path (default: Qwen/Qwen2.5-Coder-7B-Instruct)",
    )
    parser.add_argument(
        "--layer_id",
        type=int,
        default=20,
        help="Transformer layer index for steering and activation extraction (default: 20)",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        default="post_gen",
        choices=["post_gen", "pre_gen"],
        help="Anchor token position to evaluate & steer ('post_gen' or 'pre_gen'; default: post_gen)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Failure detection probability threshold for steering intervention (default: 0.5)",
    )
    parser.add_argument(
        "--add-steering-vector",
        action="store_true",
        help="Add a centroid steering vector when linear probe shows likelihood of failure.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Centroid steering direction scaling multiplier for vector/hybrid steering (default: 1.0)",
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Run resampling mode. The trace with the best score in the end is pursued.",
    )
    parser.add_argument(
        "--resample-width",
        type=int,
        default=5,
        help="Number of parallel traces are kicked off on first failure",
    )
    parser.add_argument(
        "--resample-height",
        type=int,
        default=3,
        help="How many turns each parallel trace will go until till one is picked up to proceed",
    )
    parser.add_argument(
        "--resample_temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for regeneration when using resample/hybrid (default: 0.7)",
    )
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=1,
        help="Number of rollouts per task for each method (default: 1; use 5 for multi-rollout testing)",
    )
    parser.add_argument(
        "--hf_repo_name",
        type=str,
        default=None,
        help="If specified, the target Hugging Face dataset repo ID to upload intervention results",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="If specified, the HF token to use to upload intervention results",
    )
    return parser.parse_args()


def get_mode_label(args: argparse.Namespace) -> str:
    if args.add_steering_vector and args.resample:
        return "steered_resample"
    if args.resample:
        return "resample"
    if args.add_steering_vector:
        return "vector"
    return "baseline"


def prepare_hf_upload(
    hf_token: Optional[str],
    hf_repo_name: Optional[str],
) -> Optional[HfApi]:
    """Validate HF upload arguments and authenticate upfront before running rollouts."""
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
    print(f"Authenticated with Hugging Face as: {user_info.get('name', 'Authenticated User')}")
    return api


def upload_results(
    api: HfApi,
    output_dir: Path,
    repo_id: str,
    mode_label: str,
    model_name: str,
) -> None:
    print(f"\nUploading intervention results to https://huggingface.co/datasets/{repo_id} ...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(output_dir.resolve()),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload TextCraft {mode_label} intervention results for {model_name}",
    )
    print(f"Upload complete: https://huggingface.co/datasets/{repo_id}")


class TextCraftInterventionRunner:
    """
    Runs multi-turn TextCraft rollouts with probe-gated interventions:
      1. Steering (`--add-steering-vector`): adds the centroid steering vector at `layer_id`
         to any failed trace (whenever probe P(success) < threshold).
      2. Bounded Resampling (`--resample`): on first failure (P(success) < threshold),
         kicks off `resample_width` parallel traces from the pre-failure state, rolls each
         trace forward for up to `resample_height` turns (applying steering to failed turns
         within each branch when `--add-steering-vector` is also enabled), selects the trace
         with the highest score at the end, commits its turns, and pursues that trace for
         the remainder of the episode.
    """

    def __init__(
        self,
        extractor: ActivationExtractor,
        probe: LinearProbe,
        steerer: CentroidSteerer,
        benchmark: TextCraftBenchmark,
        output_dir: Path,
        layer_id: int,
        anchor: str,
        threshold: float,
        add_steering_vector: bool,
        resample: bool,
        resample_width: int,
        resample_height: int,
        resample_temperature: float,
    ):
        self.extractor = extractor
        self.probe = probe
        self.steerer = steerer
        self.benchmark = benchmark
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.layer_id = layer_id
        self.anchor = anchor
        self.threshold = threshold
        self.add_steering_vector = add_steering_vector
        self.resample = resample
        self.resample_width = max(1, resample_width)
        self.resample_height = max(1, resample_height)
        self.resample_temperature = resample_temperature

        self.shard_writer = ShardWriter(
            output_dir=self.output_dir / "features",
            shard_size=2000,
            layer_ids=[self.layer_id],
        )

    def get_target_layer_module(self) -> torch.nn.Module:
        for path in (("model", "layers"), ("model", "language_model", "layers"), ("transformer", "h")):
            obj = self.extractor.model
            for attr in path:
                obj = getattr(obj, attr, None)
            if isinstance(obj, torch.nn.ModuleList) and self.layer_id < len(obj):
                return obj[self.layer_id]
        raise RuntimeError(f"Could not locate transformer layer {self.layer_id} on {type(self.extractor.model).__name__}.")

    def score_result(self, result: ExtractionResult) -> float:
        feat = result.get_anchor_state(anchor=self.anchor, layer_ids=[self.layer_id])
        act_np = feat.detach().cpu().to(torch.float32).numpy().reshape(1, -1)
        return float(self.probe.predict(act_np, return_proba=True)[0])

    def score_pre_gen_prompt(self, messages: list[dict]) -> float:
        prompt_text = self.extractor._format_prompt(messages)
        input_ids = self.extractor.tokenizer(prompt_text, return_tensors="pt").input_ids.to(self.extractor.device)
        with torch.inference_mode():
            out = self.extractor.model(input_ids=input_ids, output_hidden_states=True)
        num_layers = len(out.hidden_states) - 1
        idx = min(max(0, self.layer_id + 1), num_layers)
        vec = out.hidden_states[idx][0, -1, :].detach().cpu().to(torch.float32).numpy().reshape(1, -1)
        del out
        return float(self.probe.predict(vec, return_proba=True)[0])

    def steered_step_forward(self, messages: list[dict], temperature: float) -> ExtractionResult:
        delta = self.steerer.get_layer_deltas()[self.layer_id]
        delta_tensor = torch.from_numpy(delta).reshape(1, 1, -1)
        layer_mod = self.get_target_layer_module()

        def hook_fn(_module, _inp, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            hidden = hidden + delta_tensor.to(device=hidden.device, dtype=hidden.dtype)
            return (hidden,) + output[1:] if is_tuple else hidden

        handle = layer_mod.register_forward_hook(hook_fn)
        try:
            return self.extractor.step_forward(messages, temperature=temperature)
        finally:
            handle.remove()

    def run_single_turn(
        self,
        messages: list[dict],
        temperature: float,
    ) -> tuple[ExtractionResult, float, bool]:
        """
        Generates one turn and scores it with the probe at `self.anchor`.
        When `self.add_steering_vector` is enabled and `score < self.threshold`,
        adds the centroid steering vector.
        """
        if self.anchor == "pre_gen":
            score = self.score_pre_gen_prompt(messages)
            if self.add_steering_vector and score < self.threshold:
                result = self.steered_step_forward(messages, temperature=temperature)
                return result, score, True
            result = self.extractor.step_forward(messages, temperature=temperature)
            return result, score, False

        # post_gen anchor
        result = self.extractor.step_forward(messages, temperature=temperature)
        score = self.score_result(result)
        if self.add_steering_vector and score < self.threshold:
            steered_result = self.steered_step_forward(messages, temperature=temperature)
            steered_score = self.score_result(steered_result)
            return steered_result, steered_score, True
        return result, score, False

    def run_parallel_resample(
        self,
        messages: list[dict],
        remaining_steps: int,
    ) -> dict:
        """
        Kicks off `resample_width` parallel traces from the current benchmark state,
        each running for up to `min(resample_height, remaining_steps)` turns.
        If `add_steering_vector` is enabled, steering is applied whenever a turn fails
        the probe (`score < threshold`).
        Returns the winning branch (highest score at the end of the trace).
        """
        saved_inv = Counter(self.benchmark.inventory)
        saved_done = bool(self.benchmark.is_completed)
        branch_horizon = min(self.resample_height, remaining_steps)
        branch_temp = max(self.resample_temperature, 0.1)

        branches = []
        for b_idx in range(self.resample_width):
            self.benchmark.inventory = Counter(saved_inv)
            self.benchmark.is_completed = saved_done

            branch_messages = [dict(m) for m in messages]
            branch_steps = []
            branch_scores = []
            branch_reward = 0.0
            branch_done = False

            for h in range(branch_horizon):
                result, score, steered = self.run_single_turn(
                    messages=branch_messages,
                    temperature=branch_temp,
                )
                action_text = result.completion_text.strip()
                obs = self.benchmark.step(action_text)
                branch_reward += obs.step_reward

                # End-of-turn effective score for ranking branches
                obs_lower = obs.observation_text.lower()
                if self.benchmark.is_completed:
                    eff_score = 1.0
                elif obs_lower.startswith("could not") or "invalid" in obs_lower:
                    eff_score = 0.0
                else:
                    eff_score = score

                branch_scores.append(eff_score)
                branch_steps.append((result, action_text, obs, score, steered))

                branch_messages.append({"role": "assistant", "content": action_text})
                branch_messages.append({"role": "user", "content": f"Observation:\n{obs.observation_text}"})

                if obs.is_done:
                    branch_done = True
                    break

            branches.append(
                {
                    "branch_idx": b_idx,
                    "steps": branch_steps,
                    "messages": branch_messages,
                    "inventory": Counter(self.benchmark.inventory),
                    "is_completed": bool(self.benchmark.is_completed),
                    "is_done": branch_done,
                    "reward": branch_reward,
                    "end_score": branch_scores[-1] if branch_scores else 0.0,
                    "mean_score": float(np.mean(branch_scores)) if branch_scores else 0.0,
                }
            )

        # Pick the trace with the best score at the end (completed goal always wins)
        best_branch = max(
            branches,
            key=lambda b: (b["is_completed"], b["end_score"], b["mean_score"], -len(b["steps"])),
        )

        # Restore benchmark to the winning trace's final state
        self.benchmark.inventory = Counter(best_branch["inventory"])
        self.benchmark.is_completed = best_branch["is_completed"]

        print(
            f"    [RESAMPLE W={self.resample_width}xH={branch_horizon}] "
            f"Selected branch {best_branch['branch_idx'] + 1}/{self.resample_width} "
            f"(end_score={best_branch['end_score']:.3f}, completed={best_branch['is_completed']}, "
            f"turns={len(best_branch['steps'])})"
        )
        return best_branch

    def run_task(self, task, rollout_k: int = 0, temperature: float = 0.0) -> dict:
        effective_max_steps = task.info.get("max_steps", MAX_STEPS)

        try:
            obs = self.benchmark.reset(task)
            messages = [
                {"role": "system", "content": task.system_prompt},
                {
                    "role": "user",
                    "content": f"Task: {task.instruction}\n\nObservation:\n{obs.observation_text}",
                },
            ]

            episode_steps: list[tuple[ExtractionResult, dict]] = []
            turn_scores: list[float] = []
            turn_steered: list[bool] = []
            actions: list[str] = []
            total_reward = 0.0
            has_resampled = False
            step_idx = 0

            while step_idx < effective_max_steps:
                # 1. Check whether this turn fails the probe
                if self.resample and not has_resampled:
                    # Probe without steering first to detect first failure
                    if self.anchor == "pre_gen":
                        probe_score = self.score_pre_gen_prompt(messages)
                        initial_result = None
                    else:
                        initial_result = self.extractor.step_forward(messages, temperature=temperature)
                        probe_score = self.score_result(initial_result)

                    if probe_score < self.threshold:
                        # First failure detected: kick off W x H bounded parallel resample
                        has_resampled = True
                        best_branch = self.run_parallel_resample(
                            messages=messages,
                            remaining_steps=effective_max_steps - step_idx,
                        )
                        messages = best_branch["messages"]
                        total_reward += best_branch["reward"]

                        for res, action_text, step_obs, sc, st in best_branch["steps"]:
                            turn_scores.append(sc)
                            turn_steered.append(st)
                            actions.append(action_text)
                            first_line = action_text.split("\n")[0] if "\n" in action_text else action_text
                            tag = "RESAMPLE+STEER" if st else "RESAMPLE"
                            print(
                                f"    [Turn {step_idx + 1}/{effective_max_steps}] P(success)={sc:.3f} [{tag}] "
                                f"Action: '{first_line[:60]}' -> Obs: '{step_obs.observation_text[:60]}'"
                            )
                            episode_steps.append(
                                (
                                    res,
                                    {
                                        "task_id": task.task_id,
                                        "round": step_idx,
                                        "step_idx": step_idx,
                                        "action": action_text,
                                        "reward": step_obs.step_reward,
                                        "is_done": step_obs.is_done,
                                        "prompt_tokens": res.prompt_tokens,
                                        "completion_tokens": res.completion_tokens,
                                        "probe_score": sc,
                                        "steered": st,
                                        "resampled": True,
                                    },
                                )
                            )
                            step_idx += 1

                        if best_branch["is_done"]:
                            break
                        continue

                    # Passed probe on this turn — reuse result if post_gen already generated it
                    result = (
                        initial_result
                        if initial_result is not None
                        else self.extractor.step_forward(messages, temperature=temperature)
                    )
                    score = probe_score
                    steered = False
                else:
                    # Either --resample is off, or the W x H resample already ran on first failure.
                    # If --add-steering-vector is enabled, continue steering any failed turn.
                    result, score, steered = self.run_single_turn(
                        messages=messages,
                        temperature=temperature,
                    )

                action_text = result.completion_text.strip()
                obs = self.benchmark.step(action_text)
                total_reward += obs.step_reward
                turn_scores.append(score)
                turn_steered.append(steered)
                actions.append(action_text)

                first_line = action_text.split("\n")[0] if "\n" in action_text else action_text
                steer_tag = " [STEERED]" if steered else ""
                print(
                    f"    [Turn {step_idx + 1}/{effective_max_steps}] P(success)={score:.3f}{steer_tag} "
                    f"Action: '{first_line[:60]}' -> Obs: '{obs.observation_text[:60]}'"
                )

                episode_steps.append(
                    (
                        result,
                        {
                            "task_id": task.task_id,
                            "round": step_idx,
                            "step_idx": step_idx,
                            "action": action_text,
                            "reward": obs.step_reward,
                            "is_done": obs.is_done,
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                            "probe_score": score,
                            "steered": steered,
                            "resampled": False,
                        },
                    )
                )
                step_idx += 1

                if obs.is_done:
                    break

                messages.append({"role": "assistant", "content": action_text})
                messages.append({"role": "user", "content": f"Observation:\n{obs.observation_text}"})

            is_success = self.benchmark.evaluate(task)
            num_steered = sum(turn_steered)
            status = "SUCCESS" if is_success else "FAILED"
            print(
                f"  -> Result: {status} in {step_idx}/{effective_max_steps} turns | "
                f"Reward: {total_reward:.1f} | Steered: {num_steered}/{step_idx} | Resampled: {has_resampled}"
            )

            success_int = 1 if is_success else 0
            for res, meta in episode_steps:
                meta["success"] = success_int
                meta["n_rounds"] = len(episode_steps)
                meta["hit_max_rounds"] = len(episode_steps) >= effective_max_steps and not is_success
                meta["anchor"] = self.anchor
                feat_vec = res.get_anchor_state(anchor=self.anchor, layer_ids=[self.layer_id])
                self.shard_writer.add_step(feat_vec, meta)

            return {
                "task_id": task.task_id,
                "is_success": bool(is_success),
                "num_steps": step_idx,
                "max_steps": effective_max_steps,
                "hit_max_rounds": step_idx >= effective_max_steps and not is_success,
                "total_reward": total_reward,
                "steered_steps": num_steered,
                "resampled": has_resampled,
                "avg_probe_score": float(np.mean(turn_scores)) if turn_scores else 0.0,
                "actions": actions,
                "rollout_k": rollout_k,
            }
        finally:
            self.benchmark.close()

    def run_benchmark(self, tasks: list, n_rollouts: int = 1) -> list[dict]:
        results = []
        total_episodes = len(tasks) * max(1, n_rollouts)
        ep_count = 0

        for i, task in enumerate(tasks):
            for k in range(max(1, n_rollouts)):
                ep_count += 1
                effective_temp = 0.0 if n_rollouts == 1 else self.resample_temperature
                print(
                    f"[{ep_count}/{total_episodes}] Evaluating Task {i + 1}/{len(tasks)}: "
                    f"{task.task_id} (Rollout k={k}, temp={effective_temp})"
                )
                results.append(self.run_task(task=task, rollout_k=k, temperature=effective_temp))

        self.shard_writer.close()
        save_run_summary(self.output_dir / "run_summary.parquet", results)
        return results


def main():
    args = parse_args()
    hf_api = prepare_hf_upload(args.hf_token, args.hf_repo_name)

    mode_label = get_mode_label(args)
    run_parts = [f"textcraft_intervention_{mode_label}", f"l{args.layer_id}", args.anchor]
    if args.add_steering_vector:
        run_parts.append(f"a{args.alpha}")
    if args.resample:
        run_parts.append(f"w{args.resample_width}_h{args.resample_height}")
    output_dir = Path("data/runs") / "_".join(run_parts)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("5-Fold Cross-Validation Intervention on TextCraft")
    print("=" * 65)
    print(f"Dataset Repo:       {args.repo_id}")
    print(f"Model:              {args.model}")
    print(f"Layer:              {args.layer_id}")
    print(f"Anchor:             {args.anchor}")
    print(f"Mode:               {mode_label.upper()}")
    print(f"Threshold:          {args.threshold}")
    print(f"Steering Vector:    {args.add_steering_vector}" + (f" (alpha={args.alpha})" if args.add_steering_vector else ""))
    print(
        f"Resample:           {args.resample}"
        + (
            f" (width={args.resample_width}, height={args.resample_height}, temp={args.resample_temperature})"
            if args.resample
            else ""
        )
    )
    print(f"Rollouts / Task:    {args.n_rollouts}")
    print(f"Output Directory:   {output_dir.resolve()}")
    if args.hf_repo_name:
        print(f"HF Upload Target:   {args.hf_repo_name}")
    print("=" * 65)

    # 1. Download & load activations
    print(f"\n[1/4] Downloading TextCraft activations (layer={args.layer_id}, anchor={args.anchor})...")
    data_path = download_activations(
        repo_id=args.repo_id,
        token=args.token,
    )
    reader = ShardReader(data_path)
    dataset = reader.read_all(anchor=args.anchor, layer=args.layer_id)
    print(f"  -> Loaded {dataset.num_samples} samples across {dataset.metadata['task_id'].nunique()} tasks.")
    print(f"  -> Label distribution: 0={np.sum(dataset.y == 0)}, 1={np.sum(dataset.y == 1)}")

    # 2. Initialize full TextCraft task specifications
    print("\n[2/4] Loading TextCraft benchmark tasks...")
    bench = TextCraftBenchmark(num_tasks=544)
    all_tasks = bench.list_tasks()
    task_map = {t.task_id: t for t in all_tasks}
    print(f"  -> Initialized {len(all_tasks)} TextCraft tasks.")

    # 3. Initialize model & ActivationExtractor
    print("\n[3/4] Loading model & ActivationExtractor...")
    extractor = ActivationExtractor(model=args.model, enable_thinking=False)

    # 4. 5-Fold Stratified Group Cross-Validation
    print("\n[4/4] Running 5-Fold Cross-Validation...")
    groups = dataset.metadata["task_id"].values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(dataset.X, dataset.y, groups))

    all_steering_results = []
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        fold_num = fold_idx + 1
        print(f"\n{'=' * 28} Fold {fold_num} / 5 {'=' * 28}")

        train_set = dataset.slice(train_idx)
        val_set = dataset.slice(val_idx)

        train_bal = rebalance_dataset(train_set, ratio=0.5, seed=SEED + fold_idx)
        print(
            f"  Train samples (rebalanced): {train_bal.num_samples} "
            f"(pos={np.sum(train_bal.y == 1)}, neg={np.sum(train_bal.y == 0)})"
        )

        val_task_ids = list(val_set.metadata["task_id"].unique())
        val_tasks = [task_map[tid] for tid in val_task_ids if tid in task_map]
        print(f"  Validation tasks: {len(val_tasks)} unique tasks")

        probe = LinearProbe(c_reg=C_REG)
        steerer = CentroidSteerer(alpha=args.alpha, normalize=False)

        probe.fit(train_bal)
        steerer.fit(train_bal)
        probe_eval = probe.evaluate(val_set)
        print(
            f"  Fold {fold_num} Probe Check: "
            f"ROC-AUC = {probe_eval.get('roc_auc', 0.0):.4f}, "
            f"Acc = {probe_eval.get('accuracy', 0.0):.4f}"
        )

        runner = TextCraftInterventionRunner(
            extractor=extractor,
            probe=probe,
            steerer=steerer,
            benchmark=bench,
            output_dir=output_dir / f"fold_{fold_num}",
            layer_id=args.layer_id,
            anchor=args.anchor,
            threshold=args.threshold,
            add_steering_vector=args.add_steering_vector,
            resample=args.resample,
            resample_width=args.resample_width,
            resample_height=args.resample_height,
            resample_temperature=args.resample_temperature,
        )

        fold_results = runner.run_benchmark(tasks=val_tasks, n_rollouts=args.n_rollouts)

        for r in fold_results:
            r["fold"] = fold_num
            r["mode"] = mode_label
        all_steering_results.extend(fold_results)

        fold_turns = sum(r["num_steps"] for r in fold_results)
        fold_steered = sum(r["steered_steps"] for r in fold_results)
        fold_resampled = sum(1 for r in fold_results if r["resampled"])
        pct_steered = (fold_steered / max(1, fold_turns)) * 100
        fold_successes = sum(1 for r in fold_results if r.get("is_success", False))
        fold_success_rate = (fold_successes / max(1, len(fold_results))) * 100

        fold_metrics.append(
            {
                "fold": fold_num,
                "mode": mode_label,
                "val_episodes": len(fold_results),
                "successes": fold_successes,
                "success_rate": fold_success_rate,
                "probe_roc_auc": probe_eval.get("roc_auc", 0.0),
                "probe_accuracy": probe_eval.get("accuracy", 0.0),
                "total_turns": fold_turns,
                "steered_turns": fold_steered,
                "pct_turns_steered": pct_steered,
                "resampled_episodes": fold_resampled,
            }
        )
        print(
            f"  Fold {fold_num} Complete ({mode_label.upper()}): "
            f"Success Rate: {fold_success_rate:.1f}% ({fold_successes}/{len(fold_results)}) | "
            f"Turns: {fold_turns} ({fold_steered} steered, {pct_steered:.1f}%) | "
            f"Resampled Episodes: {fold_resampled}/{len(fold_results)}"
        )

    # 5. Save consolidated results across all 5 folds
    print("\n" + "=" * 65)
    print("Consolidated 5-Fold Intervention Results")
    print("=" * 65)

    summary_parquet_path = output_dir / "all_folds_steering_results.parquet"
    save_run_summary(summary_parquet_path, all_steering_results)

    metrics_json_path = output_dir / "kfold_steering_summary.json"
    with open(metrics_json_path, "w") as fp:
        json.dump(fold_metrics, fp, indent=2)

    total_all_turns = sum(r["num_steps"] for r in all_steering_results)
    total_all_steered = sum(r["steered_steps"] for r in all_steering_results)
    total_resampled = sum(1 for r in all_steering_results if r["resampled"])
    overall_pct_steered = (total_all_steered / max(1, total_all_turns)) * 100
    total_successes = sum(1 for r in all_steering_results if r.get("is_success", False))
    overall_success_rate = (total_successes / max(1, len(all_steering_results))) * 100

    print(f"Total Episodes Evaluated: {len(all_steering_results)}")
    print(f"Overall Success Rate:     {overall_success_rate:.1f}% ({total_successes}/{len(all_steering_results)})")
    print(f"Total Turns Run:          {total_all_turns}")
    print(f"Total Turns Steered:      {total_all_steered} ({overall_pct_steered:.1f}%)")
    print(f"Resampled Episodes:       {total_resampled}/{len(all_steering_results)}")
    print(f"Saved Full Telemetry:     {summary_parquet_path.resolve()}")
    print(f"Saved Fold Metrics:       {metrics_json_path.resolve()}")
    print("=" * 65)

    if hf_api is not None and args.hf_repo_name:
        upload_results(
            api=hf_api,
            output_dir=output_dir,
            repo_id=args.hf_repo_name,
            mode_label=mode_label,
            model_name=args.model,
        )


if __name__ == "__main__":
    main()
