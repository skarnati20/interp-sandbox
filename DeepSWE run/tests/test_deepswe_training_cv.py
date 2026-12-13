"""Versioned 40/20 selection, immutable trace reuse and TRAIN-only task CV."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.benchmark.deepswe.common import REPLAY_FEATURE_ORIGIN, atomic_json, digest, file_digest, publish_episode
from src.benchmark.deepswe.cross_validation import select_regularization
from src.benchmark.deepswe.forecast import FrozenPredictor, freeze_probe
from src.benchmark.deepswe.plans import extend_training_plan, load_plan, plan_digest, plan_report, save_plan, selected_tasks
from src.benchmark.deepswe.training import merge_training
from src.probe.probes.linear_probe import LinearProbe

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "configs/deepswe/plan.experiment.vllm.10-40.json"
PLAN = ROOT / "configs/deepswe/plan.experiment.qwen4.40-20.cv.json"


class TestTrainingPlan(unittest.TestCase):
    def test_exact_forty_twenty_retains_ten_and_all_original_tasks(self):
        before = PARENT.read_bytes()
        parent, plan = load_plan(PARENT), extend_training_plan(PARENT)
        self.assertEqual(plan, load_plan(PLAN))
        self.assertEqual(plan["partition_counts"], {"train": 40, "test": 20})
        train, test = ({row[0] for row in plan[key]} for key in ("train", "test"))
        retained = {row[0] for row in parent["train"]}
        self.assertEqual(len(retained), 10)
        self.assertTrue(retained <= train)
        self.assertEqual(len(train - retained), 30)
        self.assertFalse(train & test)
        self.assertTrue({task["task_id"] for task in parent["tasks"]} <= train | test)
        self.assertEqual(len(plan["training_extension"]["added_task_ids"]), 10)
        self.assertEqual(plan["training_extension"]["parent_plan_sha256"], plan_digest(parent))
        self.assertFalse({1, 2, 3} & {task["task_number"] for task in plan["tasks"]})
        self.assertEqual(PARENT.read_bytes(), before)

    def test_reordered_parent_and_incomplete_collection_do_not_change_assignments(self):
        parent = load_plan(PARENT)
        parent["tasks"].reverse()
        parent["train"].reverse()
        parent["test"].reverse()
        plan = extend_training_plan(parent)
        saved = load_plan(PLAN)
        self.assertEqual(plan["tasks"], saved["tasks"])
        self.assertEqual(plan["train"], saved["train"])
        self.assertEqual(plan["test"], saved["test"])
        tasks = selected_tasks(saved)
        records = [{**task, "rollout_k": 0} for task in tasks[:7]]
        self.assertEqual(plan_report(saved, records), plan_report(saved, list(reversed(records))))
        self.assertEqual(len(plan_report(saved, records)["missing_tasks"]), 53)


def examples(rollouts=1):
    result = {turn: [] for turn in (1, 5, 10)}
    rng = np.random.default_rng(17)
    for i in range(10):
        for rollout in range(rollouts):
            label = int(i >= 4)
            source = {"task_id": f"task-{i}", "rollout_k": rollout, "episode_id": f"task-{i}-{rollout}",
                      "prefix_statistics": {"generated_tokens": i * 5, "elapsed_seconds": float(i)}}
            for turn in result:
                result[turn].append((rng.normal(size=8) + label, label, {**source, "assistant_turn": turn}))
    return result


SETTINGS = {"folds": 4, "seed": 42, "c_grid": [0.01, 1.0], "primary_checkpoint": 5,
            "selection_metric": "task_weighted_log_loss"}


class TestTaskCV(unittest.TestCase):
    def test_four_disjoint_stratified_folds_and_reordered_inputs(self):
        samples = examples()
        selected, report = select_regularization(samples, SETTINGS)
        held_out = []
        for fold in report["folds"]:
            train, validation = map(set, (fold["train_task_ids"], fold["validation_task_ids"]))
            self.assertFalse(train & validation)
            self.assertEqual(len(train | validation), 10)
            self.assertEqual(len(validation & {f"task-{i}" for i in range(4)}), 1)
            held_out.extend(validation)
        self.assertEqual(len(held_out), len(set(held_out)), 10)
        self.assertEqual((selected, report), select_regularization({turn: list(reversed(rows)) for turn, rows in samples.items()}, SETTINGS))
        best = min(report["candidates"], key=lambda item: item["checkpoints"]["5"]["models"]["activation"]["metrics"]["log_loss"])
        self.assertEqual(selected, best["c_reg"])

    def test_scaler_sees_training_folds_only_and_rollouts_stay_together(self):
        sizes, original = [], LinearProbe.fit
        def spy(probe, dataset):
            sizes.append(len(dataset.y))
            return original(probe, dataset)
        with patch.object(LinearProbe, "fit", spy):
            _, report = select_regularization(examples(rollouts=2), SETTINGS)
        self.assertTrue(set(sizes) <= {14, 16})
        self.assertNotIn(20, sizes)
        for candidate in report["candidates"]:
            assignments = []
            for checkpoint in candidate["checkpoints"].values():
                for model in checkpoint["models"].values():
                    mapping = {}
                    for row in model["out_of_fold"]:
                        mapping.setdefault(row["task_id"], set()).add(row["fold"])
                    self.assertTrue(all(len(value) == 1 for value in mapping.values()))
                    assignments.append(mapping)
            self.assertTrue(all(value == assignments[0] for value in assignments))

    def test_insufficient_classes_or_mismatched_checkpoint_cohorts_fail(self):
        with self.assertRaisesRegex(ValueError, "outcome stratum"):
            select_regularization(examples(), {**SETTINGS, "folds": 5})
        samples = examples()
        samples[10].pop()
        with self.assertRaisesRegex(ValueError, "same TRAIN episodes"):
            select_regularization(samples, SETTINGS)


class TestTrainingReuse(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent, self.plan = load_plan(PARENT), load_plan(PLAN)
        self.old = self.root / "old"
        self.new = self.root / "new"
        retained = {row[0] for row in self.parent["train"]}
        self.make_source(self.old, self.parent, retained)
        self.make_source(self.new, self.plan, {row[0] for row in self.plan["train"]} - retained)

    def make_source(self, root, plan, include):
        config = {"feature_origin": REPLAY_FEATURE_ORIGIN, "activation_capture": "checkpoints", "partition": "train",
                  "n_rollouts": 1, "anchors": ["pre_gen"], "layers": [32], "checkpoints": [1, 5, 10],
                  "prefix_boundary": "request", "outcome_policy": "natural_completion_only", "min_train_tasks_per_class": 3,
                  "model": {"backend": "vllm", "model": "fixture", "model_revision": "a" * 40},
                  "model_identity": {"backend": "vllm", "model": "fixture", "model_revision": "a" * 40},
                  "extractor_identity": {"fixture": "same-exact-token-replay"}, "sources": {"fixture": "pinned"},
                  "image_lock": {"schema_version": 1, "benchmark": "deepswe", "partition": "train",
                                 "plan_sha256": plan_digest(plan), "catalog_sha256": plan["catalog_sha256"],
                                 "source": "pinned", "platform": "linux/amd64", "tasks": {}}}
        atomic_json(root / "selection.json", plan)
        atomic_json(root / "run_config.json", config)
        for i, task in enumerate(task for task in selected_tasks(plan) if task["task_id"] in include):
            success = bool(i % 2)
            outcome = {"success": success, "probe_eligible": True, "censored": False, "classification": "native_verifier",
                       "policy": "natural_completion_only", "termination": "Submitted", "cutoff_reasons": [], "budget_exhausted": False}
            record = {**{key: task[key] for key in ("task_id", "task_number", "repository", "probe_split")},
                      "schema_version": 1, "rollout_k": 0, "episode_id": task["task_id"] + "-0", "n_agent_steps": 10,
                      "feature_rows": 3, "activation_turns": [1, 5, 10], "outcome": outcome,
                      "plan_sha256": plan_digest(plan), "config_sha256": digest(config),
                      "model_identity": config["model_identity"], "extractor_identity": config["extractor_identity"]}
            work = root / "working"
            (work / "features").mkdir(parents=True)
            rows = [{**{key: record[key] for key in ("task_id", "task_number", "repository", "probe_split", "rollout_k", "episode_id")},
                     "step_idx": turn - 1, "assistant_turn": turn, "anchor": "pre_gen", "trace_id": f"trace-{turn}",
                     "prompt_tokens": turn + 20, "completion_tokens": 0, "prefix_sha256": digest([task["task_id"], turn])}
                    for turn in (1, 5, 10)]
            x = np.asarray([[[float(success), i / 100, turn / 10]] for turn in (1, 5, 10)], dtype=np.float16)
            np.savez_compressed(work / "features/feat.shard0.npz", X=x, layer_ids=[32])
            (work / "features/meta.shard0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            native = {key: value for key, value in outcome.items() if key not in ("policy", "cutoff_reasons", "budget_exhausted")}
            native["censored"] = None  # Raw runtime fields differ from normalized probe outcomes.
            atomic_json(work / "native_outcome.json", native)
            events = [{"event": "episode_start", "monotonic_ns": 0}]
            for turn in range(1, 11):
                events.extend([{"event": "assistant_request_started", "assistant_turn": turn, "monotonic_ns": turn * 100},
                               {"event": "assistant_response", "assistant_turn": turn, "monotonic_ns": turn * 100 + 1, "completion_tokens": 2}])
            (work / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            publish_episode(work, root / "episodes" / task["task_id"] / "rollout_000", record)

    def test_merge_preserves_feature_bytes_and_original_receipts_then_freezes_cv(self):
        original = {str(path.relative_to(self.old)): file_digest(path) for path in self.old.rglob("*") if path.is_file()}
        output = self.root / "merged"
        report = merge_training(PLAN, [self.new, self.old], output)
        self.assertEqual((report["status"], report["reused_episodes"]), ("complete", 40))
        for path in self.old.glob("episodes/*/rollout_*/features/*"):
            self.assertEqual(path.read_bytes(), (output / path.relative_to(self.old)).read_bytes())
        self.assertEqual(original, {str(path.relative_to(self.old)): file_digest(path) for path in self.old.rglob("*") if path.is_file()})
        # Poisoned TEST data must never be opened by fitting/CV.
        test_id = self.plan["test"][0][0]
        poison = output / "episodes" / test_id / "rollout_000"
        poison.mkdir(parents=True)
        (poison / "completion.json").write_text("held-out labels must not be opened")
        manifest = freeze_probe(PLAN, output, self.root / "probe", layer=32, anchor="pre_gen", checkpoints=(1, 5, 10))
        self.assertEqual(manifest["cross_validation"]["tasks"], 40)
        self.assertEqual(manifest["hyperparameters"]["c_reg"], manifest["cross_validation"]["selected_c_reg"])
        self.assertIn("training_sources.json", manifest["training_inputs"])
        predictor = FrozenPredictor(self.root / "probe")
        predictor.verify_training_inputs(output)
        self.assertEqual(predictor.checkpoints, (1, 5, 10))

    def test_missing_thirty_reported_and_cannot_freeze_or_resplit(self):
        output = self.root / "partial"
        with self.assertRaisesRegex(ValueError, "Missing 30"):
            merge_training(PLAN, [self.old], output)
        self.assertFalse(output.exists())
        report = merge_training(PLAN, [self.old], output, allow_incomplete=True)
        self.assertEqual(len(report["requested_missing"]), 30)
        self.assertEqual(load_plan(output / "selection.json"), self.plan)
        with self.assertRaisesRegex(ValueError, "missing 30"):
            freeze_probe(PLAN, output, self.root / "probe", layer=32, anchor="pre_gen", checkpoints=(1, 5, 10))
        self.assertFalse((self.root / "probe").exists())

    def test_corrupt_features_and_changed_model_are_rejected(self):
        config = json.loads((self.old / "run_config.json").read_text())
        changed = deepcopy(config)
        changed["model_identity"]["model"] = "different-model"
        atomic_json(self.old / "run_config.json", changed)
        with self.assertRaisesRegex(ValueError, "model_identity differs"):
            merge_training(PLAN, [self.new, self.old], self.root / "bad-model")
        atomic_json(self.old / "run_config.json", config)
        feature = next(self.old.glob("episodes/*/rollout_*/features/*.npz"))
        with feature.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            merge_training(PLAN, [self.old], self.root / "bad-feature", allow_incomplete=True)


if __name__ == "__main__":
    unittest.main()
