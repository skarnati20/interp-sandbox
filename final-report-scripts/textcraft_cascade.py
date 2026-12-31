from __future__ import annotations

import argparse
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.activations import ActivationExtractor, ExtractionResult
from src.benchmark.textcraft import TextCraftBenchmark
from src.hf import download_activations
from src.probe.probes.linear_probe import LinearProbe
from src.probe.split import rebalance_dataset
from src.store import ShardReader, save_run_summary


SEED = 42
C_REG = 0.1
MAX_STEPS = 35


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run model cascading experiment. When a probe finds one model cannot complete a task, it uses another model."
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        default="skarnati20/textcraft-final-qwen7b-activations",
        help="Hugging Face dataset repo containing TextCraft activations (default: skarnati20/textcraft-final-qwen7b-activations)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Hugging Face API token (not needed for public datasets)",
    )
    parser.add_argument(
        "--model-a",
        type=str,
        default="Qwen/Qwen2.5-Coder-7B-Instruct",
        help="First attempt model",
    )
    parser.add_argument(
        "--model-b",
        type=str,
        default="Qwen/Qwen3.8-27B",
        help="Second attempt model",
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
        "--eval-turn",
        type=int,
        default=1,
        help="Consider substitution at this turn (1-indexed)",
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
    model_a: str,
    model_b: str,
) -> None:
    print(f"\nUploading cascade results to https://huggingface.co/datasets/{repo_id} ...")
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
        commit_message=f"Upload TextCraft cascade results ({model_a} -> {model_b})",
    )
    print(f"Upload complete: https://huggingface.co/datasets/{repo_id}")


class FallbackModelGenerator:
    """
    Lightweight generation-only wrapper for Model B (no hidden-state extraction),
    minimizing GPU VRAM so Model A (e.g. 7B) and Model B (e.g. 27B) can coexist on an H100.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 16384,
        max_new_tokens: int = 512,
    ):
        self.model_name = model_name
        self.device = device
        self.max_seq_len = max_seq_len
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs = {
            "device_map": "auto" if device == "cuda" else None,
            "torch_dtype": torch_dtype,
        }
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                attn_implementation="sdpa",
                **model_kwargs,
            )
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_kwargs,
            )

        if device != "cuda":
            self.model.to(self.device)
        self.model.eval()

    def get_input_device(self) -> torch.device | str:
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return self.device

    def format_prompt(self, messages: list[dict]) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            if messages and messages[0].get("role") == "system":
                sys_text = messages[0]["content"]
                merged = [dict(m) for m in messages[1:]]
                if merged and merged[0].get("role") == "user":
                    merged[0]["content"] = f"{sys_text}\n\n{merged[0]['content']}"
                else:
                    merged.insert(0, {"role": "user", "content": sys_text})
                kwargs.pop("enable_thinking", None)
                return self.tokenizer.apply_chat_template(merged, **kwargs)
            raise

    @torch.inference_mode()
    def generate_action(self, messages: list[dict], temperature: float = 0.0) -> tuple[str, int, int]:
        prompt_text = self.format_prompt(messages)
        input_ids = self.tokenizer(prompt_text, return_tensors="pt").input_ids

        max_prompt = max(1, self.max_seq_len - self.max_new_tokens)
        if input_ids.shape[1] > max_prompt:
            input_ids = input_ids[:, -max_prompt:]

        prompt_len = int(input_ids.shape[1])
        dev = self.get_input_device()
        input_ids = input_ids.to(dev)
        attention_mask = torch.ones_like(input_ids, device=dev)

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        sequences = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
        completion_ids = sequences[0, prompt_len:]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        return completion_text, prompt_len, int(completion_ids.shape[0])


class TextCraftCascadeRunner:
    """
    Runs TextCraft episodes with probe-gated model cascading:
      - Model A runs turns 1 .. eval_turn - 1.
      - At turn `eval_turn` (1-indexed), the probe evaluates Model A's activation
        at `anchor` and `layer_id`.
      - If P(success) < threshold, execution swaps to Model B for turn `eval_turn`
        and all remaining turns in the episode.
      - Otherwise, Model A continues for the remainder of the episode.
    """

    def __init__(
        self,
        extractor_a: ActivationExtractor,
        generator_b: FallbackModelGenerator,
        probe: LinearProbe,
        benchmark: TextCraftBenchmark,
        output_dir: Path,
        layer_id: int,
        anchor: str,
        threshold: float,
        eval_turn: int,
    ):
        self.extractor_a = extractor_a
        self.generator_b = generator_b
        self.probe = probe
        self.benchmark = benchmark
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.layer_id = layer_id
        self.anchor = anchor
        self.threshold = threshold
        self.eval_turn = max(1, eval_turn)

    def score_result(self, result: ExtractionResult) -> float:
        feat = result.get_anchor_state(anchor=self.anchor, layer_ids=[self.layer_id])
        act_np = feat.detach().cpu().to(torch.float32).numpy().reshape(1, -1)
        return float(self.probe.predict(act_np, return_proba=True)[0])

    def score_pre_gen_prompt(self, messages: list[dict]) -> float:
        prompt_text = self.extractor_a._format_prompt(messages)
        input_ids = self.extractor_a.tokenizer(prompt_text, return_tensors="pt").input_ids.to(self.extractor_a.device)
        with torch.inference_mode():
            out = self.extractor_a.model(input_ids=input_ids, output_hidden_states=True)
        num_layers = len(out.hidden_states) - 1
        idx = min(max(0, self.layer_id + 1), num_layers)
        vec = out.hidden_states[idx][0, -1, :].detach().cpu().to(torch.float32).numpy().reshape(1, -1)
        del out
        return float(self.probe.predict(vec, return_proba=True)[0])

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

            using_model_b = False
            cascaded = False
            eval_turn_score: Optional[float] = None
            model_a_turns = 0
            model_b_turns = 0
            model_a_tokens = 0
            model_b_tokens = 0
            total_reward = 0.0
            actions: list[str] = []
            turn_count = 0

            for step_idx in range(effective_max_steps):
                turn_num = step_idx + 1
                turn_count += 1
                turn_score: Optional[float] = None

                if not using_model_b and turn_num == self.eval_turn:
                    if self.anchor == "pre_gen":
                        turn_score = self.score_pre_gen_prompt(messages)
                        eval_turn_score = turn_score
                        if turn_score < self.threshold:
                            using_model_b = True
                            cascaded = True
                            print(
                                f"    [Turn {turn_num}/{effective_max_steps}] Probe P(success)={turn_score:.3f} "
                                f"< {self.threshold} -> CASCADING to Model B"
                            )
                            action_text, _, comp_toks = self.generator_b.generate_action(
                                messages, temperature=temperature
                            )
                            model_b_turns += 1
                            model_b_tokens += comp_toks
                        else:
                            res = self.extractor_a.step_forward(messages, temperature=temperature)
                            action_text = res.completion_text.strip()
                            model_a_turns += 1
                            model_a_tokens += res.completion_tokens
                    else:
                        # post_gen anchor: generate Model A turn, probe it, swap to Model B if failed
                        res = self.extractor_a.step_forward(messages, temperature=temperature)
                        turn_score = self.score_result(res)
                        eval_turn_score = turn_score
                        model_a_tokens += res.completion_tokens

                        if turn_score < self.threshold:
                            using_model_b = True
                            cascaded = True
                            print(
                                f"    [Turn {turn_num}/{effective_max_steps}] Probe P(success)={turn_score:.3f} "
                                f"< {self.threshold} -> CASCADING to Model B"
                            )
                            action_text, _, comp_toks = self.generator_b.generate_action(
                                messages, temperature=temperature
                            )
                            model_b_turns += 1
                            model_b_tokens += comp_toks
                        else:
                            action_text = res.completion_text.strip()
                            model_a_turns += 1
                elif using_model_b:
                    action_text, _, comp_toks = self.generator_b.generate_action(
                        messages, temperature=temperature
                    )
                    model_b_turns += 1
                    model_b_tokens += comp_toks
                else:
                    res = self.extractor_a.step_forward(messages, temperature=temperature)
                    action_text = res.completion_text.strip()
                    model_a_turns += 1
                    model_a_tokens += res.completion_tokens

                obs = self.benchmark.step(action_text)
                total_reward += obs.step_reward
                actions.append(action_text)

                first_line = action_text.split("\n")[0] if "\n" in action_text else action_text
                model_tag = "MODEL_B" if using_model_b else "MODEL_A"
                score_str = f" P(success)={turn_score:.3f}" if turn_score is not None else ""
                print(
                    f"    [Turn {turn_num}/{effective_max_steps}] [{model_tag}]{score_str} "
                    f"Action: '{first_line[:60]}' -> Obs: '{obs.observation_text[:60]}'"
                )

                if obs.is_done:
                    break

                messages.append({"role": "assistant", "content": action_text})
                messages.append({"role": "user", "content": f"Observation:\n{obs.observation_text}"})

            is_success = self.benchmark.evaluate(task)
            status = "SUCCESS" if is_success else "FAILED"
            print(
                f"  -> Result: {status} in {turn_count}/{effective_max_steps} turns | "
                f"Cascaded: {cascaded} (A_turns={model_a_turns}, B_turns={model_b_turns})"
            )

            return {
                "task_id": task.task_id,
                "is_success": bool(is_success),
                "cascaded": cascaded,
                "eval_turn": self.eval_turn,
                "eval_turn_score": eval_turn_score,
                "num_steps": turn_count,
                "max_steps": effective_max_steps,
                "hit_max_rounds": turn_count >= effective_max_steps and not is_success,
                "model_a_turns": model_a_turns,
                "model_b_turns": model_b_turns,
                "model_a_tokens": model_a_tokens,
                "model_b_tokens": model_b_tokens,
                "total_reward": total_reward,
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
                effective_temp = 0.0 if n_rollouts == 1 else 0.7
                print(
                    f"[{ep_count}/{total_episodes}] Evaluating Task {i + 1}/{len(tasks)}: "
                    f"{task.task_id} (Rollout k={k}, temp={effective_temp})"
                )
                results.append(self.run_task(task=task, rollout_k=k, temperature=effective_temp))

        save_run_summary(self.output_dir / "run_summary.parquet", results)
        return results


def main():
    args = parse_args()
    hf_api = prepare_hf_upload(args.hf_token, args.hf_repo_name)

    output_dir = Path(
        f"data/runs/textcraft_cascade_t{args.eval_turn}_l{args.layer_id}_{args.anchor}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("5-Fold Cross-Validation Model Cascading on TextCraft")
    print("=" * 65)
    print(f"Dataset Repo:       {args.repo_id}")
    print(f"Model A (Primary):  {args.model_a}")
    print(f"Model B (Fallback): {args.model_b}")
    print(f"Layer / Anchor:     layer {args.layer_id} / {args.anchor}")
    print(f"Eval Turn:          turn {args.eval_turn}")
    print(f"Threshold:          {args.threshold}")
    print(f"Rollouts / Task:    {args.n_rollouts}")
    print(f"Output Directory:   {output_dir.resolve()}")
    if args.hf_repo_name:
        print(f"HF Upload Target:   {args.hf_repo_name}")
    print("=" * 65)

    # 1. Download & load Model A activations
    print(f"\n[1/5] Downloading TextCraft activations (layer={args.layer_id}, anchor={args.anchor})...")
    data_path = download_activations(
        repo_id=args.repo_id,
        token=args.token,
    )
    reader = ShardReader(data_path)
    dataset = reader.read_all(anchor=args.anchor, layer=args.layer_id)
    print(f"  -> Loaded {dataset.num_samples} samples across {dataset.metadata['task_id'].nunique()} tasks.")
    print(f"  -> Label distribution: 0={np.sum(dataset.y == 0)}, 1={np.sum(dataset.y == 1)}")

    # 2. Initialize full TextCraft tasks
    print("\n[2/5] Loading TextCraft benchmark tasks...")
    bench = TextCraftBenchmark(num_tasks=544)
    all_tasks = bench.list_tasks()
    task_map = {t.task_id: t for t in all_tasks}
    print(f"  -> Initialized {len(all_tasks)} TextCraft tasks.")

    # 3. Load Model A (with activation extraction)
    print(f"\n[3/5] Loading Model A ({args.model_a})...")
    extractor_a = ActivationExtractor(model=args.model_a)

    # 4. Load Model B (lightweight generation-only fallback)
    print(f"\n[4/5] Loading Model B ({args.model_b})...")
    generator_b = FallbackModelGenerator(model_name=args.model_b)

    # 5. 5-Fold Stratified Group Cross-Validation
    print("\n[5/5] Running 5-Fold Cross-Validation Cascade...")
    groups = dataset.metadata["task_id"].values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(dataset.X, dataset.y, groups))

    all_results = []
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
        probe.fit(train_bal)
        probe_eval = probe.evaluate(val_set)
        print(
            f"  Fold {fold_num} Probe Check: "
            f"ROC-AUC = {probe_eval.get('roc_auc', 0.0):.4f}, "
            f"Acc = {probe_eval.get('accuracy', 0.0):.4f}"
        )

        runner = TextCraftCascadeRunner(
            extractor_a=extractor_a,
            generator_b=generator_b,
            probe=probe,
            benchmark=bench,
            output_dir=output_dir / f"fold_{fold_num}",
            layer_id=args.layer_id,
            anchor=args.anchor,
            threshold=args.threshold,
            eval_turn=args.eval_turn,
        )

        fold_results = runner.run_benchmark(tasks=val_tasks, n_rollouts=args.n_rollouts)
        for r in fold_results:
            r["fold"] = fold_num
            r["model_a"] = args.model_a
            r["model_b"] = args.model_b
        all_results.extend(fold_results)

        n_ep = len(fold_results)
        n_succ = sum(1 for r in fold_results if r["is_success"])
        n_casc = sum(1 for r in fold_results if r["cascaded"])
        casc_succ = sum(1 for r in fold_results if r["cascaded"] and r["is_success"])
        keep_succ = sum(1 for r in fold_results if (not r["cascaded"]) and r["is_success"])
        n_keep = n_ep - n_casc

        fold_metrics.append(
            {
                "fold": fold_num,
                "val_episodes": n_ep,
                "successes": n_succ,
                "success_rate": (n_succ / max(1, n_ep)) * 100,
                "cascaded_episodes": n_casc,
                "cascade_rate": (n_casc / max(1, n_ep)) * 100,
                "model_a_only_success_rate": (keep_succ / max(1, n_keep)) * 100 if n_keep > 0 else 0.0,
                "cascaded_model_b_success_rate": (casc_succ / max(1, n_casc)) * 100 if n_casc > 0 else 0.0,
                "probe_roc_auc": probe_eval.get("roc_auc", 0.0),
                "probe_accuracy": probe_eval.get("accuracy", 0.0),
                "model_a_turns": sum(r["model_a_turns"] for r in fold_results),
                "model_b_turns": sum(r["model_b_turns"] for r in fold_results),
                "model_a_tokens": sum(r["model_a_tokens"] for r in fold_results),
                "model_b_tokens": sum(r["model_b_tokens"] for r in fold_results),
            }
        )
        print(
            f"  Fold {fold_num} Complete: Success = {(n_succ / max(1, n_ep)) * 100:.1f}% ({n_succ}/{n_ep}) | "
            f"Cascaded = {(n_casc / max(1, n_ep)) * 100:.1f}% ({n_casc}/{n_ep})"
        )

    # Save consolidated 5-fold results
    print("\n" + "=" * 65)
    print("Consolidated 5-Fold Cascade Results")
    print("=" * 65)

    summary_parquet_path = output_dir / "all_folds_cascade_results.parquet"
    save_run_summary(summary_parquet_path, all_results)

    metrics_json_path = output_dir / "kfold_cascade_summary.json"
    with open(metrics_json_path, "w") as fp:
        json.dump(fold_metrics, fp, indent=2)

    total_ep = len(all_results)
    total_succ = sum(1 for r in all_results if r["is_success"])
    total_casc = sum(1 for r in all_results if r["cascaded"])
    total_keep = total_ep - total_casc
    keep_succ = sum(1 for r in all_results if (not r["cascaded"]) and r["is_success"])
    casc_succ = sum(1 for r in all_results if r["cascaded"] and r["is_success"])

    print(f"Total Episodes:         {total_ep}")
    print(f"Overall Success Rate:   {(total_succ / max(1, total_ep)) * 100:.1f}% ({total_succ}/{total_ep})")
    print(f"Cascade Rate (Model B): {(total_casc / max(1, total_ep)) * 100:.1f}% ({total_casc}/{total_ep})")
    if total_keep > 0:
        print(f"Model A Only Success:   {(keep_succ / total_keep) * 100:.1f}% ({keep_succ}/{total_keep})")
    if total_casc > 0:
        print(f"Model B Cascade Success:{(casc_succ / total_casc) * 100:.1f}% ({casc_succ}/{total_casc})")
    print(f"Total Turns:            Model A = {sum(r['model_a_turns'] for r in all_results)}, Model B = {sum(r['model_b_turns'] for r in all_results)}")
    print(f"Total Tokens:           Model A = {sum(r['model_a_tokens'] for r in all_results)}, Model B = {sum(r['model_b_tokens'] for r in all_results)}")
    print(f"Saved Full Telemetry:   {summary_parquet_path.resolve()}")
    print(f"Saved Fold Metrics:     {metrics_json_path.resolve()}")
    print("=" * 65)

    if hf_api is not None and args.hf_repo_name:
        upload_results(
            api=hf_api,
            output_dir=output_dir,
            repo_id=args.hf_repo_name,
            model_a=args.model_a,
            model_b=args.model_b,
        )


if __name__ == "__main__":
    main()
