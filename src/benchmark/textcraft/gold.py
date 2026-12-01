"""
Quantity-aware gold-plan generator for TextCraft.

`CraftingTree.optimal_steps` counts every unique ingredient once and ignores quantities, so it
under-counts. This planner produces an actually executable action list (verified by replaying it
through TextCraftBenchmark) and is used as the donor trajectory for activation patching.
"""

from __future__ import annotations

from collections import Counter
from math import ceil
from typing import Optional

from .crafting_tree import CraftingTree, Recipe, item_id_to_str
from .textcraft import TextCraftBenchmark
from ..base import TaskInstance


class GoldPlanner:
    def __init__(self, tree: CraftingTree, allowed_recipes: Optional[set[str]] = None):
        self.tree = tree
        self.allowed = allowed_recipes  # recipe_str set visible in the prompt (None = no restriction)
        self._unit: dict[str, tuple[float, Optional[Recipe]]] = {}

    def _canon(self, name: str) -> str:
        """Resolve plural/singular tag-name mismatches (e.g. 'wooden_slabs' -> 'wooden_slab')."""
        if name in self.tree.tag_set or name in self.tree.itemid_set:
            return name
        if name.endswith("s") and (name[:-1] in self.tree.tag_set or name[:-1] in self.tree.itemid_set):
            return name[:-1]
        return name

    def _recipes_for(self, name: str) -> list[Recipe]:
        name = self._canon(name)
        recs = self.tree.get_matching_target_recipes(name)
        if self.allowed is not None:
            recs = [r for r in recs if r.recipe_str in self.allowed]
        return recs

    def _is_raw(self, name: str) -> bool:
        return not self.tree.is_craftable(name)

    def _members(self, tag: str) -> list[str]:
        return list(self.tree.get_items_with_tags(tag))

    def unit_cost(self, name: str, stack: frozenset = frozenset()) -> tuple[float, Optional[Recipe], str]:
        """Approx. actions to make ONE output batch of `name`. Returns (cost, recipe, concrete_item)."""
        name = self._canon(name)
        if name in stack:
            return float("inf"), None, name
        if self.tree.is_tag(name) and not self._recipes_for(name):
            best = (float("inf"), None, name)
            for m in self._members(name):
                c = self.unit_cost(m, stack | {name})
                if c[0] < best[0]:
                    best = c
            return best
        if self._is_raw(name):
            return 1.0, None, name
        best = (float("inf"), None, name)
        for r in self._recipes_for(name):
            c = 1.0
            for inp in r.input_items:
                c += self.unit_cost(inp.item_tag.name, stack | {name})[0] * (inp.count / max(1, r.output_item.count))
            if c < best[0]:
                best = (c, r, name)
        return best

    def plan(self, goal_item_id: str, inventory: Optional[dict] = None) -> list[str]:
        """Plan the remaining actions from `inventory` (concrete item ids -> count); empty = fresh start."""
        actions: list[str] = []
        inv: Counter = Counter({k: v for k, v in (inventory or {}).items() if v > 0})
        gets: Counter = Counter()
        self._make(goal_item_id, 1, inv, actions, gets)
        # hoist all `get`s to the front (one batched get per raw item)
        get_lines = [f"get {n} {item_id_to_str(i)}" for i, n in gets.items()]
        return get_lines + actions

    def _make(self, name: str, need: int, inv: Counter, actions: list[str], gets: Counter) -> str:
        """Ensure `need` of `name` is in inv (consuming happens in the caller). Returns concrete item id."""
        name = self._canon(name)
        if self.tree.is_tag(name):  # satisfy a tag ingredient from inventory first
            held = [(inv[m], m) for m in self._members(name) if inv[m] >= need]
            if held:
                return max(held)[1]
        _, recipe, concrete = self.unit_cost(name)
        if recipe is None and not self._is_raw(concrete):
            raise ValueError(f"No viable plan for {name}")
        if recipe is None:  # raw material
            have = inv[concrete]
            if have < need:
                gets[concrete] += need - have
                inv[concrete] = need
            return concrete

        have = inv[concrete]
        if have >= need:
            return concrete
        runs = ceil((need - have) / recipe.output_item.count)
        for _ in range(runs):
            for inp in recipe.input_items:
                tag_or_id = inp.item_tag.name
                got = self._make(tag_or_id, inp.count, inv, actions, gets)
                inv[got] -= inp.count
                if inp.item_tag.tag and not inp.item_tag.item_id:
                    pass
            actions.append(recipe.recipe_str)
            inv[concrete] += recipe.output_item.count
        return concrete


def build_gold_plan(bench: TextCraftBenchmark, task: TaskInstance) -> list[str]:
    allowed = set(task.info["recipes"])
    planner = GoldPlanner(bench.crafting_tree, allowed_recipes=allowed)
    return planner.plan(task.info["goal_item_id"])


def replan_next_action(bench: TextCraftBenchmark, task: TaskInstance, inventory: dict) -> Optional[str]:
    """Next correct command given the CURRENT inventory (None if no plan / already done)."""
    allowed = set(task.info["recipes"])
    plan = GoldPlanner(bench.crafting_tree, allowed_recipes=allowed).plan(task.info["goal_item_id"], inventory)
    return plan[0] if plan else None


def verify_plan(bench: TextCraftBenchmark, task: TaskInstance, plan: list[str]) -> tuple[bool, list[str]]:
    """Replays the plan in the environment. Returns (success, observations)."""
    obs = bench.reset(task)
    out = []
    for a in plan:
        obs = bench.step(a)
        out.append(obs.observation_text)
        if obs.is_done:
            break
    return bench.evaluate(task), out
