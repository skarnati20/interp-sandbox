#!/usr/bin/env python3
"""
Activation-patching experiment on TextCraft.

For each task (default: depth 3 and 4):
  1. Build a quantity-aware optimal "gold" plan and verify it in the environment.
  2. (positional/other_task controls) teacher-force gold turns to get donor pre_gen residuals.
  3. Run the model on-policy (greedy). Detect the FIRST DIVERGENT TURN with an environment-based
     rule (see `is_divergent`), not the probe.
  4. At that turn only, replace the layer-L pre_gen residual with a donor vector, then let the
     model continue unpatched. Record whether the episode succeeds.
Main condition `replan`: re-plan the correct next action from the model's CURRENT inventory, run the
model's own prompt + a hint naming that action (clean run), and patch its pre_gen residual into the
un-hinted run (corrupted). Controls: none, other_task, random (norm-matched), positional (old gold-turn).
Optional --alpha interpolates: h' = (1-alpha)*h + alpha*donor.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.activations import ActivationExtractor
from src.benchmark.textcraft import TextCraftBenchmark, TextCraftActionParser
from src.benchmark.textcraft.gold import build_gold_plan, replan_next_action, verify_plan


# ----------------------------------------------------------------------------- helpers
def norm_cmd(text: str) -> str:
    """Canonical command string for comparing a model action with a gold action."""
    p = TextCraftActionParser.parse(text)
    if p.action_type == "get":
        return f"get {max(1, p.target_count)} {p.target.replace('_', ' ')}"
    if p.action_type == "craft":
        ing = ", ".join(sorted(f"{c} {n}" for n, c in (p.ingredients or [])))
        return f"craft {max(1, p.target_count)} {p.target} using {ing}"
    return p.action_type


def is_divergent(action: str, obs_text: str, remaining_gold: Counter) -> tuple[bool, str | None]:
    """
    Environment-based divergence rule. An action is divergent if
      - the environment rejected it (could not find / invalid / not enough items), or
      - it succeeded but is not one of the still-remaining gold actions (wrong/redundant work), or
      - it is a no-progress command (inventory / think).
    Gold actions are matched order-insensitively as a multiset. Returns (divergent, matched_gold_key).
    """
    low = obs_text.lower()
    if low.startswith("could not") or "invalid command" in low:
        return True, None
    key = norm_cmd(action)
    # gold `get`s are batched; accept any get of a needed raw item with count <= remaining need
    if key.startswith("get "):
        _, cnt, name = key.split(" ", 2)
        for g in list(remaining_gold):
            if g.startswith("get ") and g.split(" ", 2)[2] == name and remaining_gold[g] > 0:
                return False, g
        return True, None
    if remaining_gold.get(key, 0) > 0:
        return False, key
    return True, None


def build_prompt(task, obs_text):
    return [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": f"Task: {task.instruction}\n\nObservation:\n{obs_text}"},
    ]


def gold_messages(bench, task, plan):
    """Returns [(messages_for_turn_i, gold_action_i)] by replaying the gold plan in the env."""
    obs = bench.reset(task)
    msgs = build_prompt(task, obs.observation_text)
    out = []
    for a in plan:
        out.append((list(msgs), a))
        obs = bench.step(a)
        msgs = msgs + [
            {"role": "assistant", "content": a},
            {"role": "user", "content": f"Observation:\n{obs.observation_text}"},
        ]
        if obs.is_done:
            break
    return out


# ----------------------------------------------------------------------------- model side
class Patcher:
    def __init__(self, extractor: ActivationExtractor, layer: int):
        self.ex = extractor
        self.layer = layer

    @torch.inference_mode()
    def pre_gen(self, messages) -> torch.Tensor:
        """Layer-L residual at the last prompt token. hidden_states[L+1] == output of layers[L]."""
        tok = self.ex.tokenizer
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids[:, -(self.ex.max_seq_len - 512):].to(self.ex.device)
        out = self.ex.model(input_ids=ids, output_hidden_states=True)
        return out.hidden_states[self.layer + 1][0, -1, :].float().cpu()

    def generate(self, messages, patch: torch.Tensor | None = None, alpha: float = 1.0) -> str:
        """Greedy generation; if `patch` is given, overwrite the last-prompt-token residual during prefill only."""
        handle = None
        if patch is not None:
            layer_mod = self.ex.model.model.layers[self.layer]
            vec = patch.to(self.ex.device)

            def hook(module, inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                if h.shape[1] > 1:  # prefill pass only (decode steps have seq_len 1)
                    h = h.clone()
                    v = vec.to(h.dtype)
                    h[:, -1, :] = (1 - alpha) * h[:, -1, :] + alpha * v
                return (h,) + output[1:] if is_tuple else h

            handle = layer_mod.register_forward_hook(hook)
        try:
            res = self.ex.step_forward(messages, temperature=0.0)
        finally:
            if handle is not None:
                handle.remove()
        return res.completion_text.strip()


# ----------------------------------------------------------------------------- episode
def hinted_messages(messages, correct_action):
    """Clean-run context: same history, plus an explicit hint naming the correct next command."""
    m = [dict(x) for x in messages]
    m[-1]["content"] += f"\n\nHint: the correct next command is: {correct_action}"
    return m


def run_episode(bench, task, patcher, cond, alpha, max_steps, other_donor=None, rng=None, verbose=False):
    """
    cond:
      none        no patching (baseline)
      replan      donor = layer-L pre_gen of the SAME history + hint naming the re-planned correct action
      other_task  donor = pre_gen from a hinted context of a different task (control)
      random      Gaussian noise, norm-matched to the replan donor (control)
      positional  donor = pre_gen of gold-trace turn n_matched (older, weaker variant)
    Patching happens only at the first divergent turn; afterwards the model runs unpatched.
    """
    plan = build_gold_plan(bench, task)
    gold_turns = gold_messages(bench, task, plan) if cond == "positional" else None
    remaining = Counter(norm_cmd(a) for a in plan)

    obs = bench.reset(task)
    msgs = build_prompt(task, obs.observation_text)
    n_matched, div_turn, patched, patch_info = 0, None, False, {}
    for step in range(max_steps):
        saved = (Counter(bench.inventory), bench.is_completed)
        action = patcher.generate(msgs, None)
        obs_try = bench.step(action)
        div, match = is_divergent(action, obs_try.observation_text, remaining)
        if div and div_turn is None:
            div_turn = step
            if cond != "none":
                bench.inventory, bench.is_completed = Counter(saved[0]), saved[1]
                correct = replan_next_action(bench, task, dict(saved[0]))
                patch_info = {"unpatched_action": action, "correct_action": correct}
                donor = None
                if cond == "replan" and correct:
                    donor = patcher.pre_gen(hinted_messages(msgs, correct))
                elif cond == "positional":
                    donor = patcher.pre_gen(gold_turns[min(n_matched, len(gold_turns) - 1)][0])
                elif cond == "other_task" and other_donor is not None:
                    donor = other_donor
                elif cond == "random" and correct:
                    ref = patcher.pre_gen(hinted_messages(msgs, correct))
                    v = torch.from_numpy(rng.standard_normal(ref.shape).astype(np.float32))
                    donor = v / v.norm() * ref.norm()
                if donor is not None:
                    action = patcher.generate(msgs, donor, alpha)
                    patched = True
                    patch_info["patched_action"] = action
                    patch_info["fixed"] = bool(correct) and norm_cmd(action) == norm_cmd(correct)
                obs_try = bench.step(action)
                div, match = is_divergent(action, obs_try.observation_text, remaining)
        if match is not None and remaining.get(match, 0) > 0:
            remaining[match] -= 1
            n_matched += 1
        if verbose:
            print(f"      step {step} div={div} act={action.splitlines()[0][:60]!r}")
        obs = obs_try
        if obs.is_done:
            break
        msgs = msgs + [
            {"role": "assistant", "content": action},
            {"role": "user", "content": f"Observation:\n{obs.observation_text}"},
        ]
    return {"success": bool(bench.evaluate(task)), "steps": step + 1, "div_turn": div_turn,
            "patched": patched, **patch_info}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--depths", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--max_tasks_per_depth", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--conditions", nargs="+", default=["none", "replan", "other_task", "random", "positional"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_dir", default="data/runs/patching")
    ap.add_argument("--dry_run", action="store_true", help="Build/verify gold plans only (no model).")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = TextCraftBenchmark(num_tasks=544)

    tasks = []
    skipped = []
    for t in bench.list_tasks():
        if t.info["depth"] not in args.depths:
            continue
        try:
            plan = build_gold_plan(bench, t)
            ok, _ = verify_plan(bench, t, plan)
        except Exception:
            ok, plan = False, []
        if ok and len(plan) <= t.info["max_steps"]:
            tasks.append((t, plan))
        else:
            skipped.append(t.task_id)
    if args.max_tasks_per_depth:
        cnt, kept = Counter(), []
        for t, p in tasks:
            if cnt[t.info["depth"]] < args.max_tasks_per_depth:
                kept.append((t, p)); cnt[t.info["depth"]] += 1
        tasks = kept
    print(f"{len(tasks)} tasks with verified gold plans; {len(skipped)} skipped (unplannable/over budget): {skipped}")
    if args.dry_run:
        for t, p in tasks:
            print(t.info["depth"], t.info["goal_name"], len(p), p)
        return

    ex = ActivationExtractor(model=args.model)
    patcher = Patcher(ex, args.layer)
    rng = np.random.default_rng(args.seed)

    # other-task donor: hinted pre_gen at the first turn of a different task (control)
    other_donor = {}
    for i, (t, plan) in enumerate(tasks):
        ot, oplan = tasks[(i + 1) % len(tasks)]
        om = gold_messages(bench, ot, oplan)[0]
        other_donor[t.task_id] = patcher.pre_gen(hinted_messages(om[0], om[1]))

    results = []
    for i, (t, plan) in enumerate(tasks):
        for cond in args.conditions:
            r = run_episode(bench, t, patcher, cond, args.alpha, t.info["max_steps"],
                            other_donor=other_donor[t.task_id], rng=rng)
            r.update(task_id=t.task_id, depth=t.info["depth"], condition=cond, alpha=args.alpha, layer=args.layer)
            results.append(r)
            print(f"[{i+1}/{len(tasks)}] d{r['depth']} {t.info['goal_name']:26} {cond:10} "
                  f"success={r['success']} div_turn={r['div_turn']} patched={r['patched']} fixed={r.get('fixed')}")
        with open(out_dir / "results.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    import pandas as pd
    df = pd.DataFrame(results)
    df.to_parquet(out_dir / "results.parquet", index=False)
    summ = df.groupby(["depth", "condition"]).agg(
        n=("success", "size"), success=("success", "mean"), patched=("patched", "mean"),
        fixed=("fixed", "mean")).round(3).reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
