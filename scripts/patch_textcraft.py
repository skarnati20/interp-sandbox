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
from src.benchmark.textcraft.gold import build_gold_plan, GoldPlanner, replan_next_action, verify_plan, item_id_to_str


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


def remaining_work(bench, task, inventory: dict) -> float:
    """Planner workload left from `inventory`: #crafts + total quantity still to `get`. inf if unplannable."""
    try:
        plan = GoldPlanner(bench.crafting_tree, set(task.info["recipes"])).plan(task.info["goal_item_id"], inventory)
    except Exception:
        return float("inf")
    w = 0
    for a in plan:
        k = norm_cmd(a)
        w += int(k.split(" ", 2)[1]) if k.startswith("get ") else 1
    return w


def is_divergent(obs_text: str, work_before: float, work_after: float) -> bool:
    """
    A turn is divergent unless it made progress: the environment accepted it AND the planner's
    remaining workload strictly decreased. Covers rejected commands, inventory/think, redundant
    gets and wrong crafts, without requiring the model to follow the gold ORDER.
    """
    low = obs_text.lower()
    if low.startswith("could not") or "invalid command" in low:
        return True
    return not (work_after < work_before)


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


def get_useful_items_for_goal(tree, goal_item_id: str) -> set[str]:
    """Finds all item IDs and tags that transitively belong to the target recipe DAG."""
    recipes = tree.traverse_recipe_tree(goal_item_id, set())
    valid_items = {goal_item_id}
    for r in recipes:
        valid_items.add(r.output_item.item_tag.name)
        for inp in r.input_items:
            valid_items.add(inp.item_tag.name)
            if inp.item_tag.tag:
                valid_items.update(tree.get_items_with_tags(inp.item_tag.tag))
    return valid_items


def get_clean_history_messages(bench, task, current_inv: dict):
    """
    Constructs the clean, optimal message history leading from empty inventory up to `current_inv`.
    Filters out any useless junk or distractor crafts that do not belong to the target recipe DAG.
    Simulates the clean action sequence through `bench` to get authentic observation strings.
    """
    useful_set = get_useful_items_for_goal(bench.crafting_tree, task.info["goal_item_id"])
    useful_inv = {k: v for k, v in current_inv.items() if k in useful_set and v > 0}

    if not useful_inv:
        obs = bench.reset(task)
        return build_prompt(task, obs.observation_text), []

    planner = GoldPlanner(bench.crafting_tree, set(task.info["recipes"]))
    clean_actions = []
    scratch_inv = Counter()
    gets = Counter()
    for item_id, count in useful_inv.items():
        if count <= 0:
            continue
        try:
            planner._make(item_id, count, scratch_inv, clean_actions, gets)
        except Exception:
            if not bench.crafting_tree.is_craftable(item_id):
                gets[item_id] += count

    get_lines = [f"get {n} {item_id_to_str(i)}" for i, n in gets.items()]
    all_clean_actions = get_lines + clean_actions

    saved_inv = Counter(bench.inventory)
    saved_completed = bench.is_completed

    obs = bench.reset(task)
    msgs = build_prompt(task, obs.observation_text)
    for a in all_clean_actions:
        obs = bench.step(a)
        msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": f"Observation:\n{obs.observation_text}"})

    bench.inventory = Counter(saved_inv)
    bench.is_completed = saved_completed

    return msgs, all_clean_actions


def run_episode(bench, task, patcher, cond, alpha, max_steps, other_donor=None, rng=None, verbose=False):
    """
    cond:
      none           no patching (baseline)
      clean_history  donor = layer-L pre_gen of the clean history that produces current inventory
                     (no hint text, pure representation transplant once model has acquired items)
      replan         donor = layer-L pre_gen of the SAME history + hint naming the re-planned correct action
      other_task  donor = pre_gen from a hinted context of a different task (control)
      random      Gaussian noise, norm-matched to the replan donor (control)
      positional  donor = pre_gen of gold-trace turn (#progress turns so far)  (older, weaker variant)
      hint_text   no activation patch: the hint is put in the prompt as plain text for that turn
                  (ceiling for the method; history keeps the un-hinted prompt)
    Patching happens at EVERY divergent turn until the step budget runs out or the task is solved.
    A turn is divergent if it makes no progress (see is_divergent). The patched regeneration is
    accepted whether or not it makes progress; there is one patch attempt per turn.
    """
    plan = build_gold_plan(bench, task)
    gold_turns = gold_messages(bench, task, plan) if cond == "positional" else None

    obs = bench.reset(task)
    msgs = build_prompt(task, obs.observation_text)
    n_progress, n_div, n_patched, n_fixed, first_div = 0, 0, 0, 0, None
    events = []
    for step in range(max_steps):
        inv_before = Counter(bench.inventory)
        done_before = bench.is_completed
        w0 = remaining_work(bench, task, dict(inv_before))
        action = patcher.generate(msgs, None)
        obs_try = bench.step(action)
        w1 = 0 if bench.is_completed else remaining_work(bench, task, dict(bench.inventory))
        div = is_divergent(obs_try.observation_text, w0, w1)
        if div:
            n_div += 1
            if first_div is None:
                first_div = step
            if cond != "none" and not obs_try.is_done:
                bench.inventory, bench.is_completed = Counter(inv_before), done_before
                correct = replan_next_action(bench, task, dict(inv_before))
                if cond == "clean_history":
                    useful_set = get_useful_items_for_goal(bench.crafting_tree, task.info["goal_item_id"])
                    has_useful = any(k in useful_set and v > 0 for k, v in inv_before.items())
                    if has_useful:
                        clean_msgs, clean_acts = get_clean_history_messages(bench, task, dict(inv_before))
                        donor = patcher.pre_gen(clean_msgs)
                    else:
                        # No useful items in inventory: let environment feedback play out naturally
                        donor = None

                elif cond == "replan" and correct:
                    donor = patcher.pre_gen(hinted_messages(msgs, correct))
                elif cond == "positional":
                    donor = patcher.pre_gen(gold_turns[min(n_progress, len(gold_turns) - 1)][0])
                elif cond == "other_task" and other_donor is not None:
                    donor = other_donor
                elif cond == "random" and correct:
                    ref = patcher.pre_gen(hinted_messages(msgs, correct))
                    v = torch.from_numpy(rng.standard_normal(ref.shape).astype(np.float32))
                    donor = v / v.norm() * ref.norm()

                if cond == "hint_text" and correct:
                    new_action = patcher.generate(hinted_messages(msgs, correct), None)
                    n_patched += 1
                    donor = True  # mark as an intervention for logging below
                elif donor is not None:
                    new_action = patcher.generate(msgs, donor, alpha)
                    n_patched += 1
                else:
                    new_action = action
                obs_try = bench.step(new_action)
                w1 = 0 if bench.is_completed else remaining_work(bench, task, dict(bench.inventory))
                still_div = is_divergent(obs_try.observation_text, w0, w1)
                if donor is not None:
                    n_fixed += int(not still_div)
                    events.append({"turn": step, "unpatched": action, "correct": correct, "patched": new_action,
                                   "made_progress": not still_div, "same_as_unpatched": new_action.strip() == action.strip(), "exact": bool(correct) and norm_cmd(new_action) == norm_cmd(correct)})
                action, div = new_action, still_div
        if not div:
            n_progress += 1
        if verbose:
            print(f"      step {step} div={div} act={action.splitlines()[0][:60]!r}")
        obs = obs_try
        if obs.is_done:
            break
        msgs = msgs + [
            {"role": "assistant", "content": action},
            {"role": "user", "content": f"Observation:\n{obs.observation_text}"},
        ]
    return {"success": bool(bench.evaluate(task)), "steps": step + 1, "first_div_turn": first_div,
            "n_div_turns": n_div, "n_patched": n_patched, "n_fixed": n_fixed,
            "patched": n_patched > 0, "fixed": (n_fixed / n_patched) if n_patched else None,
            "events": events}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--depths", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--max_tasks_per_depth", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--conditions", nargs="+", default=["none", "clean_history"])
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
                  f"success={r['success']} first_div={r['first_div_turn']} div_turns={r['n_div_turns']} patched={r['n_patched']} progress_after_patch={r['n_fixed']}")
        with open(out_dir / "results.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    import pandas as pd
    df = pd.DataFrame(results)
    df.assign(events=df.events.map(json.dumps)).to_parquet(out_dir / "results.parquet", index=False)
    summ = df.groupby(["depth", "condition"]).agg(
        n=("success", "size"), success=("success", "mean"), div_turns=("n_div_turns", "mean"),
        patches=("n_patched", "mean"), progress_after_patch=("n_fixed", "mean"), fixed_rate=("fixed", "mean")).round(3).reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
