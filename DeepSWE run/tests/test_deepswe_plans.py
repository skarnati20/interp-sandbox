"""Frozen DeepSWE identities, exact holdouts, and calibration isolation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.benchmark.deepswe.plans import (
    catalog_digest, create_plan, digest, load_catalog, load_plan, load_release,
    plan_digest, plan_report, save_plan, selected_tasks,
)
from src.probe.manifest import manifest_split_indices


class TestDeepSWEPlans(unittest.TestCase):
    def test_native_catalog_and_all_source_manifests_are_frozen(self):
        catalog, release = load_catalog(), load_release()
        tasks = sorted(catalog["tasks"], key=lambda task: task["task_number"])
        self.assertEqual(len(tasks), 113)
        self.assertEqual([task["task_number"] for task in tasks], list(range(1, 114)))
        self.assertEqual([task["task_id"] for task in tasks], sorted(task["task_id"] for task in tasks))
        self.assertEqual(len({task["repository"] for task in tasks}), 91)
        self.assertEqual(catalog_digest(catalog), release["catalog_sha256"])
        self.assertEqual(set(release["sources"]), {"benchmark", "pier", "mini_swe_agent"})
        for source in release["sources"].values():
            self.assertEqual(digest(source["files"]), source["tree_sha256"])
            self.assertTrue(all(not Path(name).is_absolute() and ".." not in Path(name).parts for name in source["files"]))
        for task in tasks:
            prefix = f"tasks/{task['task_id']}/"
            expected = {name.removeprefix(prefix): checksum for name, checksum in release["sources"]["benchmark"]["files"].items()
                        if name.startswith(prefix)}
            self.assertEqual(task["task_files"], expected)
            self.assertEqual(task["task_sha256"], digest(expected))
            self.assertEqual(task["collect_sha256"], digest(task["collect_commands"]))
            self.assertEqual(task["image_digests"], {"agent": None, "verifier": None})
            self.assertEqual(task["verifier_image_from"], task["agent_image"])

    def test_abbreviated_native_base_commits_are_preserved_without_fake_resolution(self):
        unresolved = {task["task_id"]: task for task in load_catalog()["tasks"] if task["resolved_base_commit"] is None}
        self.assertEqual(set(unresolved), {"eicrud-keyset-pagination-cursor", "langchain-request-coalescing", "koota-entity-snapshot-rollback"})
        self.assertEqual(unresolved["eicrud-keyset-pagination-cursor"]["base_commit"], "68dafce")
        self.assertEqual(unresolved["langchain-request-coalescing"]["base_commit"], "7cef35b")
        self.assertTrue(all(task["base_commit_resolution"] == "abbreviated_runtime_verification_required" for task in unresolved.values()))

    def test_exact_twenty_eighty_after_calibration_with_repository_holdout(self):
        calibration = create_plan(num_tasks=13, mode="calibration", selection_seed=42)
        plan = create_plan(num_tasks=100, train_tasks=20, eval_tasks=80, selection_seed=42,
                           split_seed=17, split_by="repository", calibration_plan=calibration)
        self.assertEqual(plan["partition_counts"], {"train": 20, "test": 80})
        self.assertEqual((len(plan["tasks"]), len(plan["train"]), len(plan["test"])), (100, 20, 80))
        self.assertTrue({task["task_id"] for task in calibration["tasks"]}.isdisjoint(task["task_id"] for task in plan["tasks"]))
        tasks = selected_tasks(plan)
        repositories = [{task["repository"] for task in tasks if task["probe_split"] == partition} for partition in ("train", "test")]
        self.assertTrue(repositories[0].isdisjoint(repositories[1]))
        self.assertEqual(plan["calibration_exclusion"]["plan_sha256"], plan_digest(calibration))
        self.assertEqual(plan, create_plan(num_tasks=100, train_tasks=20, eval_tasks=80, selection_seed=42,
                                           split_seed=17, split_by="repository", calibration_plan=calibration))

    def test_small_calibration_panel_still_allows_exact_hundred_task_holdout(self):
        calibration = create_plan(task_numbers=[1, 2, 3], mode="calibration")
        plan = create_plan(num_tasks=100, train_tasks=20, eval_tasks=80, selection_seed=42,
                           split_seed=17, split_by="repository", calibration_plan=calibration)
        self.assertEqual(len(plan["tasks"]), 100)
        self.assertEqual(plan["partition_counts"], {"train": 20, "test": 80})
        self.assertTrue({1, 2, 3}.isdisjoint(task["task_number"] for task in plan["tasks"]))

    def test_numbered_and_native_id_memberships_are_exact_and_pr1_compatible(self):
        catalog = load_catalog()
        ids = [task["task_id"] for task in sorted(catalog["tasks"], key=lambda task: task["task_number"])[:4]]
        numbered = create_plan(task_numbers=[4, 2, 1, 3], train_numbers=[3, 1], eval_numbers=[4, 2])
        named = create_plan(task_ids=list(reversed(ids)), train_ids=[ids[2], ids[0]], eval_ids=[ids[3], ids[1]])
        self.assertEqual(numbered, named)
        frame = pd.DataFrame({"task_id": [ids[3], ids[0], ids[2], ids[3]]})
        train, test = manifest_split_indices(frame, numbered)
        self.assertEqual((train.tolist(), test.tolist()), ([1, 2], [0, 3]))

    def test_independent_seeds_and_catalog_reordering(self):
        options = dict(num_tasks=25, train_tasks=5, eval_tasks=20, selection_seed=13, split_seed=27)
        first = create_plan(**options)
        second = create_plan(**{**options, "split_seed": 28})
        third = create_plan(**{**options, "selection_seed": 14})
        self.assertEqual(first["tasks"], second["tasks"])
        self.assertNotEqual(first["train"], second["train"])
        self.assertNotEqual(first["tasks"], third["tasks"])
        catalog = load_catalog()
        catalog["tasks"].reverse()
        self.assertEqual(first, create_plan(catalog=catalog, **options))

    def test_infeasible_repository_counts_and_explicit_repository_leak_fail(self):
        # The first two native tasks belong to the same repository.
        for options in (dict(task_numbers=[1, 2], train_tasks=1, eval_tasks=1),
                        dict(train_numbers=[1], eval_numbers=[2])):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Repository|repository"):
                create_plan(split_by="repository", **options)

    def test_calibration_and_pilot_are_separate_nontrainable_modes(self):
        for mode in ("calibration", "pilot"):
            plan = create_plan(task_numbers=[3], mode=mode)
            self.assertFalse(set(plan) & {"group_by", "train", "test", "partition_counts"})
            self.assertIsNone(selected_tasks(plan)[0]["probe_split"])
            with self.assertRaisesRegex(ValueError, "no probe"):
                create_plan(task_numbers=[3], mode=mode, train_tasks=1, eval_tasks=1)
        calibration = create_plan(task_numbers=[1], mode="calibration")
        with self.assertRaisesRegex(ValueError, "overlap"):
            create_plan(train_numbers=[1], eval_numbers=[3], calibration_plan=calibration)
        with self.assertRaisesRegex(ValueError, "calibration-mode"):
            create_plan(train_numbers=[1], eval_numbers=[3], calibration_plan=create_plan(task_numbers=[2], mode="pilot"))

    def test_invalid_types_duplicates_bounds_and_partition_conflicts_are_rejected(self):
        invalid = [
            dict(num_tasks=114, train_tasks=20, eval_tasks=94),
            dict(task_numbers=[0, 3], train_tasks=1, eval_tasks=1),
            dict(task_numbers=[1, 114], train_tasks=1, eval_tasks=1),
            dict(task_numbers=[True, 3], train_tasks=1, eval_tasks=1),
            dict(task_numbers=[1, 1], train_tasks=1, eval_tasks=1),
            dict(task_ids=["missing", "missing"], train_tasks=1, eval_tasks=1),
            dict(task_ids=[{}, "missing"], train_tasks=1, eval_tasks=1),
            dict(num_tasks=25, train_tasks=True, eval_tasks=24),
            dict(num_tasks=25, train_tasks=5, eval_tasks=19),
            dict(num_tasks=25, train_tasks=5),
            dict(train_numbers=[1], eval_numbers=[1]),
            dict(task_numbers=[1, 2, 3], train_numbers=[1], eval_numbers=[3]),
            dict(train_numbers=[1], eval_ids=["missing"]),
            dict(train_numbers=[1], eval_numbers=[3], train_tasks=1),
            dict(num_tasks=2, train_numbers=[1], eval_numbers=[3]),
            dict(num_tasks=2, train_tasks=1, eval_tasks=1, selection_seed=-1),
            dict(num_tasks=2, train_tasks=1, eval_tasks=1, split_seed=True),
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                create_plan(**options)

    def test_saved_exclusion_and_partition_counts_cannot_silently_change(self):
        calibration = create_plan(task_numbers=[1], mode="calibration")
        plan = create_plan(task_numbers=[3, 4], train_tasks=1, eval_tasks=1, calibration_plan=calibration)
        for mutate in (
                lambda value: value["calibration_exclusion"].update(plan_sha256="wrong"),
                lambda value: value["calibration_exclusion"].update(task_ids=[]),
                lambda value: value["partition_counts"].update(train=2),
                lambda value: value["tasks"][0].update(task_number=True),
                lambda value: value["test"].append(value["train"][0]),
                lambda value: value.pop("calibration_exclusion")):
            modified = copy.deepcopy(plan)
            mutate(modified)
            with self.assertRaises(ValueError):
                selected_tasks(modified)

    def test_saved_plans_are_portable_immutable_and_preserve_missing_groups(self):
        calibration = create_plan(task_numbers=[1], mode="calibration")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            calibration_path = directory / "calibration.json"
            save_plan(calibration, calibration_path)
            plan = create_plan(train_numbers=[3], eval_numbers=[4], calibration_plan=calibration_path)
            path = directory / "main.json"
            save_plan(plan, path)
            calibration_path.unlink()  # The saved exclusion is self-contained.
            self.assertEqual(load_plan(path), plan)
            with self.assertRaises(FileExistsError):
                save_plan(plan, path)
            records = [{"task_id": plan["tasks"][0]["task_id"], "rollout_k": 0}]
            report = plan_report(plan, records, rollouts=2)
            self.assertEqual((report["planned_tasks"], report["completed_tasks"], report["completed_episodes"]), (2, 0, 1))
            self.assertEqual(report["missing_tasks"][0]["missing_rollouts"], [1])
            self.assertEqual(report["partitions"]["test"]["missing_tasks"], 1)
            for invalid in (records * 2, [{"task_id": plan["tasks"][0]["task_id"], "rollout_k": True}],
                            [{"task_id": calibration["tasks"][0]["task_id"], "rollout_k": 0}]):
                with self.assertRaises(ValueError):
                    plan_report(plan, invalid, rollouts=2)


if __name__ == "__main__":
    unittest.main()
