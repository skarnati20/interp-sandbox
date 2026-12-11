#!/usr/bin/env python3
"""
Quick 3-task TextCraft smoke test for evaluating 27B-30B+ models on RunPod.

Minimal dependencies: only requires PyTorch, Transformers, and the local
TextCraftBenchmark (no pandas/pyarrow/sklearn needed). Prints environment
and dependency diagnostics up front so missing RunPod packages are obvious.

Examples:
  # Check installed RunPod packages & GPUs without loading a model
  python scripts/test_textcraft_model.py --check_env

  # Run 3 balanced TextCraft tasks in bf16 with device_map=auto
  python scripts/test_textcraft_model.py --model Qwen/Qwen2.5-32B-Instruct

  # Run 4-bit quantized (requires bitsandbytes)
  python scripts/test_textcraft_model.py --model google/gemma-2-27b-it --quant 4bit

  # Run a thinking model (e.g. Qwen3-30B-A3B) with more generation budget or thinking disabled
  python scripts/test_textcraft_model.py --model Qwen/Qwen3-30B-A3B --max_new_tokens 1024
  python scripts/test_textcraft_model.py --model Qwen/Qwen3-30B-A3B --no_think

  # Also verify a single hidden-state extraction pass (for probing/patching compatibility)
  python scripts/test_textcraft_model.py --model Qwen/Qwen2.5-32B-Instruct --check_hidden
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import time
from typing import Optional

# Ensure repository root is on PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark.textcraft import TextCraftBenchmark


ENV_PACKAGES = [
    "torch",
    "transformers",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "bitsandbytes",
    "sentencepiece",
    "protobuf",
    "tiktoken",
    "einops",
    "flash_attn",
    "triton",
    "timm",
    "hf_transfer",
    "kernels",
]


def get_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "MISSING"


def print_env_diagnostics() -> None:
    print("=" * 70)
    print("Environment Diagnostics")
    print("=" * 70)
    print(f"Python:   {platform.python_version()} ({sys.executable})")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"PyTorch:  {torch.__version__} | CUDA compiled: {torch.version.cuda} | CUDA available: {cuda_ok}")
        if cuda_ok:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                free_gb, total_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(idx)]
                print(
                    f"  GPU {idx}: {props.name} | {free_gb:.1f} / {total_gb:.1f} GB free "
                    f"(cc {props.major}.{props.minor})"
                )
    except ImportError:
        print("PyTorch:  MISSING")

    print("\nKey packages:")
    for pkg in ENV_PACKAGES:
        print(f"  {pkg:<18} {get_pkg_version(pkg)}")
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quick 3-task TextCraft smoke test for 27-30B models"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-32B-Instruct",
        help="Hugging Face model ID or local path (default: Qwen/Qwen2.5-32B-Instruct)",
    )
    parser.add_argument(
        "--num_tasks",
        type=int,
        default=3,
        help="Number of TextCraft tasks to run (default: 3)",
    )
    parser.add_argument(
        "--min_depth",
        type=int,
        default=1,
        help="Minimum recipe depth (default: 1; balanced=True gives depths 1, 2, 3)",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="Maximum recipe depth (optional)",
    )
    parser.add_argument(
        "--max_distractors",
        type=int,
        default=10,
        help="Maximum distractor recipes in prompt (default: 10)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=25,
        help="Step cap per episode (default: 25)",
    )
    parser.add_argument(
        "--no_dynamic_steps",
        action="store_false",
        dest="dynamic_steps",
        default=True,
        help="Use fixed --max_steps instead of per-task recipe DAG budget",
    )
    parser.add_argument(
        "--unbalanced",
        action="store_true",
        help="Disable balanced depth sampling (defaults to deepest tasks first)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Task generation seed (default: 42)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Max tokens generated per turn (default: 512; bump to 1024+ for thinking models)",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=16384,
        help="Left-truncation prompt ceiling (default: 16384)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature (0.0 = greedy)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "auto"],
        help="Model compute/weight dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="none",
        choices=["none", "4bit", "8bit"],
        help="Optional bitsandbytes quantization (default: none)",
    )
    parser.add_argument(
        "--attn",
        type=str,
        default="auto",
        choices=["auto", "sdpa", "flash_attention_2", "eager"],
        help="Attention implementation (default: auto -> tries sdpa then default)",
    )
    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="Hugging Face device_map (default: auto)",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Pass trust_remote_code=True to AutoTokenizer/AutoModelForCausalLM",
    )
    parser.add_argument(
        "--no_think",
        action="store_true",
        help="Pass enable_thinking=False to apply_chat_template when supported (e.g. Qwen3)",
    )
    parser.add_argument(
        "--check_hidden",
        action="store_true",
        help="Run one extra prefill forward pass with output_hidden_states=True to verify activation extraction",
    )
    parser.add_argument(
        "--check_env",
        action="store_true",
        help="Print GPU & package diagnostics and exit without loading a model",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Skip model loading and print the 3 selected TextCraft tasks",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default=None,
        help="Optional path to save run results and transcripts as JSON",
    )
    return parser.parse_args()


def resolve_dtype(dtype_name: str):
    import torch

    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return "auto"


def load_model_and_tokenizer(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = resolve_dtype(args.dtype)
    print(f"\nLoading tokenizer & model: {args.model}")
    print(f"  dtype={args.dtype} | quant={args.quant} | attn={args.attn} | device_map={args.device_map}")

    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            trust_remote_code=args.trust_remote_code,
        )
    except Exception as e:
        print(f"\n[ERROR] Failed to load tokenizer for '{args.model}': {e}")
        print("Hints:")
        print("  - Gated model (e.g. Gemma/Llama)? Run `hf auth login` or set HF_TOKEN.")
        print("  - Missing tokenizer dep? Try `pip install -U transformers sentencepiece protobuf tiktoken`.")
        raise

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": args.trust_remote_code,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = args.device_map
    else:
        print("  [WARN] CUDA not available; loading on CPU.")

    if args.quant in ("4bit", "8bit"):
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as e:
            raise ImportError(
                "Quantization requested, but BitsAndBytesConfig/bitsandbytes is unavailable. "
                "Install with: pip install -U bitsandbytes accelerate"
            ) from e
        if args.quant == "4bit":
            compute_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    try:
        if args.attn == "auto":
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    args.model,
                    attn_implementation="sdpa",
                    **model_kwargs,
                )
            except Exception as sdpa_err:
                print(f"  [WARN] sdpa load failed ({type(sdpa_err).__name__}: {sdpa_err}); retrying with default attention...")
                model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                attn_implementation=args.attn,
                **model_kwargs,
            )
    except Exception as e:
        print(f"\n[ERROR] Failed to load model '{args.model}': {e}")
        print("Hints for 27-30B models on RunPod:")
        print("  - Unrecognized model_type / config error -> `pip install -U transformers accelerate safetensors`")
        print("  - Missing accelerate for device_map='auto' -> `pip install -U accelerate`")
        print("  - Quantization / bitsandbytes error -> `pip install -U bitsandbytes`")
        print("  - Gemma-3 / multimodal / MoE models -> often require latest `transformers` (+ `timm`, `einops`, `kernels`)")
        raise

    model.eval()
    elapsed = time.perf_counter() - t0

    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = getattr(text_cfg, "num_hidden_layers", "?")
    hidden_size = getattr(text_cfg, "hidden_size", "?")
    print(f"Loaded {type(model).__name__} in {elapsed:.1f}s (layers={num_layers}, hidden_size={hidden_size})")

    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            alloc = torch.cuda.memory_allocated(idx) / (1024**3)
            reserved = torch.cuda.memory_reserved(idx) / (1024**3)
            print(f"  GPU {idx} memory after load: {alloc:.2f} GB allocated / {reserved:.2f} GB reserved")

    return model, tokenizer


def get_input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def format_chat_prompt(tokenizer, messages: list[dict], no_think: bool = False) -> str:
    def _apply(msgs: list[dict]) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if no_think:
            kwargs["enable_thinking"] = False
        try:
            return tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            # Tokenizer template doesn't accept enable_thinking
            kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(msgs, **kwargs)

    try:
        return _apply(messages)
    except Exception as err:
        # Gemma-2 / some models reject a separate "system" role
        if messages and messages[0].get("role") == "system":
            sys_text = messages[0]["content"]
            merged = [dict(m) for m in messages[1:]]
            if merged and merged[0].get("role") == "user":
                merged[0]["content"] = f"{sys_text}\n\n{merged[0]['content']}"
            else:
                merged.insert(0, {"role": "user", "content": sys_text})
            return _apply(merged)
        raise err


def generate_turn(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int,
    temperature: float,
    max_seq_len: int,
    no_think: bool,
) -> tuple[str, int, int, float]:
    import torch

    prompt_text = format_chat_prompt(tokenizer, messages, no_think=no_think)
    inputs = tokenizer(prompt_text, return_tensors="pt")
    input_ids = inputs.input_ids

    max_prompt = max(1, max_seq_len - max_new_tokens)
    if input_ids.shape[1] > max_prompt:
        input_ids = input_ids[:, -max_prompt:]

    prompt_len = int(input_ids.shape[1])
    input_device = get_input_device(model)
    input_ids = input_ids.to(input_device)
    attention_mask = torch.ones_like(input_ids, device=input_device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    t0 = time.perf_counter()
    with torch.inference_mode():
        sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
    elapsed = time.perf_counter() - t0

    completion_ids = sequences[0, prompt_len:]
    completion_len = int(completion_ids.shape[0])
    completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
    return completion_text, prompt_len, completion_len, elapsed


def verify_hidden_state_extraction(model, tokenizer, messages: list[dict], no_think: bool) -> None:
    import torch

    prompt_text = format_chat_prompt(tokenizer, messages, no_think=no_think)
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(get_input_device(model))
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=input_ids, output_hidden_states=True)
    elapsed = time.perf_counter() - t0
    hs = out.hidden_states
    num_layers = len(hs) - 1
    last_shape = tuple(hs[-1].shape)
    print(
        f"  [check_hidden] OK in {elapsed:.2f}s | num_layers={num_layers} "
        f"| hidden_state shape={last_shape} | dtype={hs[-1].dtype}"
    )
    del out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_task(
    benchmark: TextCraftBenchmark,
    task,
    model,
    tokenizer,
    args: argparse.Namespace,
    do_hidden_check: bool = False,
) -> dict:
    effective_max_steps = (
        task.info.get("max_steps", args.max_steps) if args.dynamic_steps else args.max_steps
    )
    obs = benchmark.reset(task)
    messages = [
        {"role": "system", "content": task.system_prompt},
        {
            "role": "user",
            "content": f"Task: {task.instruction}\n\nObservation:\n{obs.observation_text}",
        },
    ]

    if do_hidden_check:
        verify_hidden_state_extraction(model, tokenizer, messages, no_think=args.no_think)

    steps_log = []
    total_gen_tokens = 0
    total_gen_time = 0.0
    t_ep = time.perf_counter()

    try:
        for step_idx in range(effective_max_steps):
            action_text, prompt_toks, comp_toks, gen_s = generate_turn(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                max_seq_len=args.max_seq_len,
                no_think=args.no_think,
            )
            total_gen_tokens += comp_toks
            total_gen_time += gen_s

            obs = benchmark.step(action_text)
            tps = comp_toks / gen_s if gen_s > 0 else 0.0

            action_preview = action_text.replace("\n", " | ")
            if len(action_preview) > 100:
                action_preview = action_preview[:97] + "..."
            obs_preview = obs.observation_text.replace("\n", " | ")
            if len(obs_preview) > 90:
                obs_preview = obs_preview[:87] + "..."

            print(
                f"  [Step {step_idx + 1:>2}/{effective_max_steps}] "
                f"({comp_toks:>3} tok, {tps:>5.1f} tok/s) "
                f"Action: {action_preview!r} -> Obs: {obs_preview!r}"
            )

            steps_log.append(
                {
                    "step": step_idx,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "gen_seconds": round(gen_s, 3),
                    "action": action_text,
                    "observation": obs.observation_text,
                    "reward": obs.step_reward,
                    "is_done": obs.is_done,
                }
            )

            if obs.is_done:
                break

            messages.append({"role": "assistant", "content": action_text})
            messages.append({"role": "user", "content": f"Observation:\n{obs.observation_text}"})

        is_success = benchmark.evaluate(task)
    finally:
        benchmark.close()

    ep_time = time.perf_counter() - t_ep
    avg_tps = total_gen_tokens / total_gen_time if total_gen_time > 0 else 0.0

    return {
        "task_id": task.task_id,
        "goal": task.info.get("goal_name"),
        "depth": task.info.get("depth"),
        "optimal_steps": task.info.get("optimal_steps"),
        "max_steps": effective_max_steps,
        "num_steps": len(steps_log),
        "is_success": is_success,
        "total_gen_tokens": total_gen_tokens,
        "avg_tok_per_sec": round(avg_tps, 2),
        "elapsed_seconds": round(ep_time, 2),
        "steps": steps_log,
    }


def main() -> None:
    args = parse_args()
    print_env_diagnostics()

    if args.check_env:
        return

    benchmark = TextCraftBenchmark(
        num_tasks=args.num_tasks,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        max_distractors=args.max_distractors,
        max_steps=args.max_steps,
        seed=args.seed,
        balanced=not args.unbalanced,
    )
    tasks = benchmark.list_tasks()[: args.num_tasks]

    print(f"\nSelected {len(tasks)} TextCraft tasks:")
    for i, t in enumerate(tasks, 1):
        print(
            f"  {i}. {t.task_id:<40} depth={t.info['depth']}  "
            f"optimal_steps={t.info['optimal_steps']}  max_steps={t.info['max_steps']}"
        )

    if args.dry_run:
        print("\n[dry_run] Skipping model load and rollouts.")
        return

    model, tokenizer = load_model_and_tokenizer(args)

    results = []
    for i, task in enumerate(tasks, 1):
        print("\n" + "-" * 70)
        print(
            f"Task {i}/{len(tasks)}: {task.task_id} | Goal: craft {task.info['goal_name']} "
            f"(depth={task.info['depth']}, optimal={task.info['optimal_steps']})"
        )
        print("-" * 70)
        res = run_task(
            benchmark=benchmark,
            task=task,
            model=model,
            tokenizer=tokenizer,
            args=args,
            do_hidden_check=(args.check_hidden and i == 1),
        )
        results.append(res)
        status = "SUCCESS" if res["is_success"] else "FAILED"
        print(
            f"  => {status} in {res['num_steps']}/{res['max_steps']} steps "
            f"({res['elapsed_seconds']:.1f}s, {res['avg_tok_per_sec']:.1f} tok/s)"
        )

    successes = sum(1 for r in results if r["is_success"])
    print("\n" + "=" * 70)
    print(f"Summary ({args.model}): {successes}/{len(results)} succeeded")
    print("=" * 70)
    for r in results:
        mark = "PASS" if r["is_success"] else "FAIL"
        print(
            f"  [{mark}] {r['task_id']:<38} depth={r['depth']}  "
            f"steps={r['num_steps']:>2}/{r['max_steps']:<2}  {r['avg_tok_per_sec']:>5.1f} tok/s  {r['elapsed_seconds']:>5.1f}s"
        )

    try:
        import torch

        if torch.cuda.is_available():
            print("\nPeak GPU memory allocated:")
            for idx in range(torch.cuda.device_count()):
                peak = torch.cuda.max_memory_allocated(idx) / (1024**3)
                print(f"  GPU {idx}: {peak:.2f} GB")
    except Exception:
        pass

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": args.model,
            "args": vars(args),
            "success_count": successes,
            "total_tasks": len(results),
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()
