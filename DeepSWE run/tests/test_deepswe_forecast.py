"""Completed TRAIN labels fit frozen probes; held-out prefixes forecast pregrade."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.probe_deepswe import main as train_main
from scripts.predict_deepswe import main as score_main
from src.benchmark.deepswe import forecast
from src.benchmark.deepswe.forecast import FrozenPredictor, freeze_probe, load_live_forecasts, retrospective_predictions, score_forecasts
from src.benchmark.deepswe.plans import create_plan, plan_digest, save_plan, selected_tasks
from src.probe.probes.linear_probe import LinearProbe
from src.store import ActivationDataset


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class TestDeepSWEForecast(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "collection"
        self.data.mkdir()
        self.plan = create_plan(train_numbers=[1, 2], eval_numbers=[3, 4, 5, 6])
        self.tasks = {task["task_number"]: task for task in selected_tasks(self.plan)}
        self.plan_path = self.root / "plan.json"
        save_plan(self.plan, self.plan_path)
        (self.data / "selection.json").write_text(json.dumps(self.plan))
        self.config = {"n_rollouts": 2, "anchors": ["pre_gen", "post_gen"], "layers": [2, 5],
                       "private_metadata": {"api_key": "secret-never-export"}}
        (self.data / "run_config.json").write_text(json.dumps(self.config))
        self.model = {"model": "fixture/deep-swe", "model_revision": "a" * 40,
                      "api_key": "secret-never-export"}
        self.extractor = {"implementation": "exact-token-forward", "revision": "b" * 40, "layer_ids": [2, 5]}
        for number in (1, 2):
            for rollout in (0, 1):
                self.write_episode(number, rollout, success=bool(rollout))

    def directory(self, number, rollout=0):
        return self.data / "episodes" / self.tasks[number]["task_id"] / f"rollout_{rollout:03d}"

    def features(self, number, rollout=0, *, steps=3, success=False):
        task = self.tasks[number]
        rows = [{"task_id": task["task_id"], "task_number": number, "repository": task["repository"],
                 "probe_split": task["probe_split"], "rollout_k": rollout,
                 "episode_id": f"{task['task_id']}-{rollout}", "step_idx": step, "assistant_turn": step + 1,
                 "anchor": anchor, "trace_id": f"trace-{number}-{rollout}-{step}", "prompt_tokens": 20 + step,
                 "completion_tokens": 2, "prefix_sha256": digest([number, rollout, step])}
                for step in range(steps) for anchor in self.config["anchors"]]
        x = np.asarray([[[3 if success else -3, row["assistant_turn"] / 10, number / 100]] * 2 for row in rows], dtype=np.float16)
        return x, rows

    def outcome(self, number, rollout=0, *, steps=3, success=False, censored=False, eligible=True):
        task = self.tasks[number]
        return {"schema_version": 1, "task_id": task["task_id"], "task_number": number,
                "repository": task["repository"], "probe_split": task["probe_split"], "rollout_k": rollout,
                "episode_id": f"{task['task_id']}-{rollout}", "n_agent_steps": steps,
                "feature_rows": steps * 2, "plan_sha256": plan_digest(self.plan), "config_sha256": digest(self.config),
                "model_identity": self.model, "extractor_identity": self.extractor,
                "outcome": {"success": success if eligible and not censored else None,
                            "probe_eligible": eligible and not censored, "censored": censored,
                            "classification": "native_verifier" if eligible else "infrastructure_error"}}

    def write_episode(self, number, rollout=0, **kwargs):
        completion = self.outcome(number, rollout, **kwargs)
        directory = self.directory(number, rollout)
        (directory / "features").mkdir(parents=True)
        x, rows = self.features(number, rollout, steps=completion["n_agent_steps"], success=kwargs.get("success", False))
        if len(rows):
            np.savez_compressed(directory / "features" / "feat.shard0.npz", X=x, layer_ids=[2, 5])
            (directory / "features" / "meta.shard0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (directory / "native_outcome.json").write_text(json.dumps(completion["outcome"]))
        (directory / "completion.json").write_text(json.dumps(completion))
        self.rehash(directory)
        return json.loads((directory / "completion.json").read_text())

    def rehash(self, directory):
        path = directory / "completion.json"
        record = json.loads(path.read_text())
        record["files"] = {file.relative_to(directory).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                           for file in directory.rglob("*") if file.is_file() and file != path}
        path.write_text(json.dumps(record))

    def fit(self, name="frozen", **kwargs):
        freeze_probe(self.plan_path, self.data, self.root / name, layer=5, checkpoints=(2, 3), **kwargs)
        return FrozenPredictor(self.root / name)

    def test_checkpoint_only_collection_trains_and_rejects_missing_checkpoint_anchors(self):
        self.config.update(activation_capture="checkpoints", checkpoints=[2, 3])
        (self.data / "run_config.json").write_text(json.dumps(self.config))
        for number in (1, 2):
            for rollout in (0, 1):
                directory = self.directory(number, rollout)
                x, rows = self.features(number, rollout, success=bool(rollout))
                selected = [index for index, row in enumerate(rows) if row["assistant_turn"] in (2, 3)]
                np.savez_compressed(directory / "features/feat.shard0.npz", X=x[selected], layer_ids=[2, 5])
                (directory / "features/meta.shard0.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in selected))
                completion = self.outcome(number, rollout, success=bool(rollout))
                completion.update(activation_turns=[2, 3], feature_rows=len(selected))
                (directory / "completion.json").write_text(json.dumps(completion))
                self.rehash(directory)
        predictor = self.fit()
        self.assertEqual(predictor.checkpoints, (2, 3))
        directory = self.directory(1)
        completion = json.loads((directory / "completion.json").read_text())
        completion["activation_turns"] = [3]
        with self.assertRaisesRegex(ValueError, "capture schedule"):
            forecast._episode_features(directory, completion, self.tasks[1], self.config)

    def test_checkpoint_capture_allows_early_completion_with_no_features(self):
        config = {**self.config, "activation_capture": "checkpoints", "checkpoints": [2, 3]}
        completion = self.outcome(1, steps=1)
        completion.update(activation_turns=[], feature_rows=0)
        directory = self.root / "early"
        directory.mkdir()
        x, rows, layers = forecast._episode_features(directory, completion, self.tasks[1], config)
        self.assertIsNone(x)
        self.assertEqual((rows, layers), ([], []))

    def test_frozen_native_verifier_policy_rejects_evaluation_label_policy_drift(self):
        self.config["outcome_policy"] = "native_verifier"
        (self.data / "run_config.json").write_text(json.dumps(self.config))
        for number in (1, 2):
            for rollout in (0, 1):
                directory = self.directory(number, rollout)
                path = directory / "completion.json"
                record = json.loads(path.read_text())
                record["config_sha256"] = digest(self.config)
                record["outcome"]["policy"] = "native_verifier"
                path.write_text(json.dumps(record))
                self.rehash(directory)
        predictor = self.fit()
        self.assertEqual(predictor.outcome_policy, "native_verifier")
        outcome = self.outcome(3, success=False)
        with self.assertRaisesRegex(ValueError, "Evaluation outcome policy"):
            score_forecasts(self.plan, [], [outcome], checkpoints=(2, 3), frozen_manifest=predictor.manifest)

    def predict(self, predictor, number=3, rollout=0, checkpoint=2, success=False):
        x, rows = self.features(number, rollout, steps=checkpoint, success=success)
        return predictor.predict_prefix(x[-2:], rows[-2:], layer_ids=[2, 5], model_identity=self.model,
                                        extractor_identity=self.extractor, checkpoint=checkpoint)

    def verified_collection_module(self, after_verification=None):
        module = ModuleType("src.benchmark.deepswe.collection")
        def records(root, plan, config=None):
            verified = []
            for task in selected_tasks(plan):
                for marker in (Path(root) / "episodes" / task["task_id"]).glob("rollout_*/completion.json"):
                    verified.append(forecast._verified_episode(marker.parent, task, plan_digest(plan), digest(config or self.config)))
            if after_verification:
                after_verification()
            return verified
        module.completion_records = records
        return module

    def save_live_forecasts(self, number, predictions, rollout=0):
        directory = self.directory(number, rollout)
        completion = json.loads((directory / "completion.json").read_text())
        journal = []
        def event(kind, **values):
            item = {"event_index": len(journal), "event": kind, "monotonic_ns": len(journal) * 100 + 1, **values}
            journal.append(item)
            return item
        event("episode_start")
        for turn in range(1, completion["n_agent_steps"] + 1):
            matching = [record for record in predictions if record["checkpoint"] == turn]
            source = matching[0] if matching else {"trace_id": f"trace-{number}-{rollout}-{turn - 1}", "prefix_sha256": digest([number, rollout, turn - 1])}
            event("assistant_response", assistant_turn=turn, trace_id=source["trace_id"], prefix_sha256=source["prefix_sha256"])
            for prediction in matching:
                stamp = event("forecast", assistant_turn=turn, probe_sha256=prediction["probe_sha256"])
                prediction.update(prediction_event_index=stamp["event_index"], prediction_monotonic_ns=stamp["monotonic_ns"])
        event("verification_start", acting_responses=completion["n_agent_steps"])
        event("terminal_outcome", native_outcome_sha256=digest(json.loads((directory / "native_outcome.json").read_text())))
        (directory / "events.jsonl").write_text("".join(json.dumps(item) + "\n" for item in journal))
        (directory / "forecasts.jsonl").write_text("".join(json.dumps(item) + "\n" for item in predictions))
        self.rehash(directory)
        return journal

    def test_train_freeze_forecast_before_grade_then_objectively_score_native_outcome(self):
        predictor = self.fit()
        self.assertFalse(self.directory(3).exists())
        prediction = self.predict(predictor)
        self.assertEqual(prediction["prediction_stage"], "before_native_verifier")
        self.assertEqual(prediction["p_failure"], 1 - prediction["p_success"])
        self.assertGreater(prediction["p_failure"], 0.7)
        self.assertNotIn("outcome", prediction)
        self.assertNotIn("success", prediction)
        saved = self.root / "pregrade.jsonl"
        saved.write_text(json.dumps(prediction) + "\n")
        native = self.write_episode(3, success=False)
        report = score_forecasts(self.plan, [prediction], [native], checkpoints=(2,), rollouts=1,
                                 probe_sha256=predictor.probe_sha256)
        metric = report["checkpoints"]["2"]
        self.assertEqual(metric["scored_tasks"], 1)
        self.assertLess(metric["metrics"]["failure_brier"], 0.1)
        self.assertEqual(metric["metrics"]["failure_accuracy"], 1)
        self.assertEqual(json.loads(saved.read_text()), prediction)

    def test_training_never_reads_heldout_episodes_and_manifest_has_only_train_inputs(self):
        directory = self.directory(3)
        directory.mkdir(parents=True)
        (directory / "completion.json").write_text("corrupt heldout artifact must not be read for fitting")
        predictor = self.fit()
        inputs = predictor.manifest["training_inputs"]
        self.assertTrue(any("episodes/" in name for name in inputs))
        self.assertFalse(any(self.tasks[3]["task_id"] in name for name in inputs))
        self.assertNotIn(str(self.root), json.dumps(predictor.manifest))
        self.assertNotIn("secret-never-export", json.dumps(predictor.manifest))
        self.assertEqual(predictor.manifest["checkpoint_models"]["2"]["samples"], 4)
        self.assertEqual(predictor.manifest["model_identity"]["model"], "fixture/deep-swe")

    def test_frozen_numeric_prediction_matches_existing_linear_probe_success_probability(self):
        predictor = self.fit()
        x, y = [], []
        for number in (1, 2):
            for rollout in (0, 1):
                values, _ = self.features(number, rollout, success=bool(rollout))
                x.append(values[3, 1].astype(np.float32))
                y.append(rollout)
        probe = LinearProbe()
        probe.fit(ActivationDataset(np.stack(x), np.asarray(y), [5], pd.DataFrame()))
        for success in (False, True):
            values, _ = self.features(3, steps=2, success=success)
            expected = probe.predict(values[3, 1].astype(np.float32)[None], return_proba=True)[0]
            self.assertAlmostEqual(self.predict(predictor, success=success)["p_success"], expected, places=7)

    def test_missing_train_task_keeps_its_original_assignment_and_is_never_evaluation(self):
        shutil.rmtree(self.data / "episodes" / self.tasks[2]["task_id"])
        predictor = self.fit()
        self.assertEqual(predictor.manifest["training_coverage"]["planned_tasks"], 2)
        self.assertEqual(predictor.manifest["training_coverage"]["observed_tasks"], 1)
        self.assertEqual(predictor.manifest["training_coverage"]["missing_episodes"],
                         [{"task_id": self.tasks[2]["task_id"], "rollout_k": k} for k in (0, 1)])
        with self.assertRaisesRegex(ValueError, "held out"):
            self.predict(predictor, number=2)

    def test_future_training_vectors_do_not_change_earlier_checkpoint_model(self):
        self.fit("before")
        for number in (1, 2):
            for rollout in (0, 1):
                path = self.directory(number, rollout) / "features" / "feat.shard0.npz"
                with np.load(path) as archive:
                    x = archive["X"].copy()
                x[-2:] = 1000
                np.savez_compressed(path, X=x, layer_ids=[2, 5])
                self.rehash(path.parent.parent)
        self.fit("after")
        with np.load(self.root / "before" / "weights.npz") as before, np.load(self.root / "after" / "weights.npz") as after:
            for key in ("mean_2", "scale_2", "coef_2", "intercept_2"):
                np.testing.assert_array_equal(before[key], after[key])

    def test_contradictory_censoring_and_nonbinary_eligible_train_outcomes_rejected(self):
        path = self.directory(1) / "completion.json"
        original = json.loads(path.read_text())
        for suffix, outcome in (("censored", {"success": None, "probe_eligible": True, "censored": True, "classification": "timeout"}),
                                ("nonbinary", {"success": 0, "probe_eligible": True, "censored": False, "classification": "native_verifier"})):
            path.write_text(json.dumps({**original, "outcome": outcome}))
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                self.fit(suffix)
            self.assertFalse((self.root / suffix).exists())
        path.write_text(json.dumps(original))

    def test_legitimate_censored_and_ineligible_train_episodes_are_excluded_and_hash_sealed(self):
        for rollout, outcome in ((0, {"success": None, "probe_eligible": False, "censored": True, "classification": "output_limit"}),
                                 (1, {"success": None, "probe_eligible": False, "censored": False, "classification": "infrastructure_invalid"})):
            path = self.directory(1, rollout) / "completion.json"
            record = json.loads(path.read_text())
            record["outcome"] = outcome
            path.write_text(json.dumps(record))
            # Excluded features are fingerprinted but never decoded or fit.
            feature = path.parent / "features" / "feat.shard0.npz"
            feature.write_bytes(b"excluded feature evidence; deliberately not a NumPy archive")
            self.rehash(path.parent)
        predictor = self.fit()
        coverage = predictor.manifest["training_coverage"]
        self.assertEqual({key: coverage[key] for key in ("observed_episodes", "eligible_episodes", "excluded_episodes", "censored_episodes", "ineligible_episodes")},
                         {"observed_episodes": 4, "eligible_episodes": 2, "excluded_episodes": 2, "censored_episodes": 1, "ineligible_episodes": 1})
        self.assertEqual(coverage["missing_episodes"], [])
        self.assertEqual(predictor.manifest["checkpoint_models"]["2"]["samples"], 2)
        self.assertEqual(predictor.manifest["checkpoint_models"]["2"]["class_counts"], {"0": 1, "1": 1})
        self.assertEqual([record["reason"] for record in coverage["excluded_episode_details"]], ["output_limit", "infrastructure_invalid"])
        self.assertIn(self.tasks[1]["task_id"], predictor.manifest["train_task_ids"])
        self.assertTrue(predictor.verify_training_inputs(self.data))
        marker = self.directory(1) / "completion.json"
        self.assertIn(marker.relative_to(self.data).as_posix(), predictor.manifest["training_inputs"])
        marker.write_text(marker.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            predictor.verify_training_inputs(self.data)

    def test_excluded_episodes_do_not_restore_a_missing_training_label_class(self):
        for number in (1, 2):
            path = self.directory(number, 1) / "completion.json"
            record = json.loads(path.read_text())
            record["outcome"] = {"success": None, "probe_eligible": False, "censored": True, "classification": "agent_timeout"}
            path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Checkpoint 2.*both success classes.*samples=2"):
            self.fit()

    def test_empty_and_single_class_training_rejected(self):
        for number in (1, 2):
            shutil.rmtree(self.directory(number, 1))
        with self.assertRaisesRegex(ValueError, "both success classes"):
            self.fit("single")
        shutil.rmtree(self.data / "episodes")
        with self.assertRaisesRegex(ValueError, "No completed TRAIN"):
            self.fit("empty")

    def test_early_train_completion_never_substitutes_a_later_or_earlier_vector(self):
        for number in (1, 2):
            shutil.rmtree(self.directory(number, 1))
            self.write_episode(number, 1, steps=2, success=True)
        with self.assertRaisesRegex(ValueError, "Checkpoint 3.*both success classes"):
            self.fit()

    def test_predictor_rejects_train_tasks_future_rows_outcomes_and_duplicate_anchor(self):
        predictor = self.fit()
        with self.assertRaisesRegex(ValueError, "held out"):
            self.predict(predictor, number=1)
        x, rows = self.features(3, steps=3)
        for features, metadata, message in ((x, rows, "future"),
                                           (x[:4], [{**rows[0], "success": False}, *rows[1:4]], "outcome-free"),
                                           (x[:2].repeat(2, axis=0), [rows[0], rows[0], rows[1], rows[1]], "Duplicate")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                predictor.predict_prefix(features, metadata, layer_ids=[2, 5], model_identity=self.model,
                                         extractor_identity=self.extractor, checkpoint=2)

    def test_model_extractor_plan_and_task_assignment_guards(self):
        predictor = self.fit()
        x, rows = self.features(3, steps=2)
        for model, extractor in (({**self.model, "model_revision": "c" * 40}, self.extractor),
                                 (self.model, {**self.extractor, "revision": "c" * 40})):
            with self.assertRaisesRegex(ValueError, "differs"):
                predictor.predict_prefix(x, rows, layer_ids=[2, 5], model_identity=model, extractor_identity=extractor)
        rows[0]["probe_split"] = "train"
        with self.assertRaisesRegex(ValueError, "assignment"):
            predictor.predict_prefix(x, rows, layer_ids=[2, 5], model_identity=self.model, extractor_identity=self.extractor)
        other = create_plan(train_numbers=[1, 3], eval_numbers=[2, 4, 5, 6])
        with self.assertRaisesRegex(ValueError, "plan differ"):
            FrozenPredictor(self.root / "frozen", plan=other)

    def test_artifact_relocation_hash_integrity_and_expected_frozen_identity(self):
        predictor = self.fit()
        shutil.copytree(self.root / "frozen", self.root / "moved")
        relocated = FrozenPredictor(self.root / "moved", expected_probe_sha256=predictor.probe_sha256)
        self.assertEqual(self.predict(predictor)["p_failure"], self.predict(relocated)["p_failure"])
        shutil.copytree(self.data, self.root / "copied-source")
        self.assertTrue(relocated.verify_training_inputs(self.root / "copied-source"))
        copied_marker = self.root / "copied-source" / self.directory(1).relative_to(self.data) / "completion.json"
        copied_marker.write_text(copied_marker.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            relocated.verify_training_inputs(self.root / "copied-source")
        with self.assertRaisesRegex(ValueError, "expected artifact hash"):
            FrozenPredictor(self.root / "moved", expected_probe_sha256="0" * 64)
        with (self.root / "moved" / "weights.npz").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            FrozenPredictor(self.root / "moved")

    def test_training_rejects_hash_tampering_and_mixed_model_identity(self):
        path = self.directory(1) / "features" / "meta.shard0.jsonl"
        original = path.read_text()
        path.write_text(original + "\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.fit("bad-hash")
        path.write_text(original)
        path = self.directory(2) / "completion.json"
        record = json.loads(path.read_text())
        record["model_identity"] = {"model": "different"}
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "identities differ"):
            self.fit("mixed-model")

    def test_score_keeps_early_missing_censored_and_ineligible_in_denominators(self):
        predictor = self.fit()
        prediction = self.predict(predictor)
        outcomes = [self.outcome(3), self.outcome(3, 1, steps=1), self.outcome(4, censored=True),
                    self.outcome(4, 1, eligible=False), self.outcome(5)]
        report = score_forecasts(self.plan, [prediction], outcomes, checkpoints=(2,), rollouts=2)
        info = report["checkpoints"]["2"]
        self.assertEqual([info[key] for key in ("planned_episodes", "scored_episodes", "early_completed_episodes", "censored_episodes", "ineligible_episodes", "missing_prediction_episodes", "missing_outcome_episodes")],
                         [8, 1, 1, 1, 1, 1, 3])
        self.assertEqual(info["scored_tasks"], 1)
        self.assertEqual(info["missing_outcome_tasks"], 2)

    def test_score_weights_tasks_equally_instead_of_overweighting_more_rollouts(self):
        predictor = self.fit()
        predictions = [self.predict(predictor, number=3, rollout=k) for k in (0, 1)] + [self.predict(predictor, number=4)]
        outcomes = [self.outcome(3, k) for k in (0, 1)] + [self.outcome(4)]
        for record, p_failure in zip(predictions, (0.9, 0.9, 0.1)):
            record.update(p_failure=p_failure, p_success=1 - p_failure)
        metric = score_forecasts(self.plan, predictions, outcomes, checkpoints=(2,), rollouts=2)["checkpoints"]["2"]["metrics"]
        self.assertAlmostEqual(metric["failure_brier"], 0.41)

    def test_mixed_all_success_and_all_failure_evaluations_report_counts_baselines_and_no_skill_claim(self):
        predictor = self.fit()
        for name, successes in (("mixed", (True, False)), ("all-success", (True, True)), ("all-failure", (False, False))):
            predictions = [self.predict(predictor, number=number, success=success) for number, success in zip((3, 4), successes)]
            outcomes = [self.outcome(number, success=success) for number, success in zip((3, 4), successes)]
            info = score_forecasts(self.plan, predictions, outcomes, checkpoints=(2,), rollouts=1,
                                   probe_sha256=predictor.probe_sha256, frozen_manifest=predictor.manifest)["checkpoints"]["2"]
            with self.subTest(name=name):
                self.assertEqual(info["class_counts"], {"success": sum(successes), "failure": 2 - sum(successes)})
                self.assertEqual(info["scored_tasks"], 2)
                self.assertEqual(info["scored_episodes"], 2)
                self.assertFalse(info["skill_assessment"]["predictive_skill_claim"])
                always = info["baselines"]["always_fail"]
                self.assertEqual(always["p_failure"], 1.0)
                self.assertAlmostEqual(always["metrics"]["failure_brier"], sum(successes) / 2)
                constant = info["baselines"]["train_prevalence"]
                self.assertEqual(constant["status"], "frozen_train_only")
                self.assertEqual(constant["p_failure"], 0.5)
                self.assertEqual(constant["metrics"]["failure_brier"], 0.25)
                self.assertEqual(constant["probe_sha256"], predictor.probe_sha256)
                if name != "mixed":
                    self.assertEqual(info["skill_assessment"]["status"], "single_class_evaluation")
                    self.assertIn("accuracy alone", info["skill_assessment"]["diagnostic"])
                    self.assertIsNone(info["metrics"]["failure_roc_auc"])
                else:
                    self.assertEqual(always["metrics"]["failure_roc_auc"], 0.5)

    def test_checkpoint_train_prevalence_is_frozen_and_task_weighted_with_early_rollouts(self):
        shutil.rmtree(self.directory(2, 1))
        self.write_episode(2, 1, success=True, steps=2)
        predictor = self.fit()
        first = predictor.train_prevalence_baselines[2]
        later = predictor.train_prevalence_baselines[3]
        self.assertEqual(first["p_failure"], 0.5)
        # TRAIN task1 has one success/one failure, task2 only a failure at turn3.
        self.assertEqual(later["p_failure"], 0.75)
        self.assertEqual(later["class_counts"], {"success": 1, "failure": 2})
        self.assertEqual((later["train_tasks"], later["train_episodes"]), (2, 3))
        self.assertEqual(set(later["task_ids"]), {self.tasks[1]["task_id"], self.tasks[2]["task_id"]})
        self.assertNotIn(self.tasks[3]["task_id"], json.dumps(later))
        self.assertNotEqual(first["source_episodes_sha256"], later["source_episodes_sha256"])
        self.assertEqual(len(later["baseline_sha256"]), 64)

    def test_baseline_evaluation_uses_same_unequal_rollout_coverage_and_task_weights(self):
        shutil.rmtree(self.directory(2, 1))
        predictor = self.fit()
        predictions = [self.predict(predictor, number=3, rollout=k) for k in (0, 1)] + [self.predict(predictor, number=4, success=True)]
        outcomes = [self.outcome(3, k) for k in (0, 1)] + [self.outcome(4, success=True), self.outcome(4, 1, steps=1),
                                                                self.outcome(5, censored=True), self.outcome(5, 1, eligible=False)]
        info = score_forecasts(self.plan, predictions, outcomes, checkpoints=(2,), rollouts=2,
                               frozen_manifest=predictor.manifest, probe_sha256=predictor.probe_sha256)["checkpoints"]["2"]
        self.assertEqual(info["class_counts"], {"success": 1, "failure": 2})
        self.assertEqual(info["eligible_terminal_class_counts"], {"success": 1, "failure": 3})
        self.assertEqual(info["checkpoint_reached_class_counts"], {"success": 1, "failure": 2})
        self.assertEqual(info["task_class_counts"], {"success_only": 1, "failure_only": 1, "mixed_rollouts": 0})
        self.assertEqual([info[key] for key in ("scored_episodes", "early_completed_episodes", "censored_episodes", "ineligible_episodes", "missing_outcome_episodes")], [3, 1, 1, 1, 2])
        self.assertAlmostEqual(info["baselines"]["always_fail"]["metrics"]["failure_brier"], 0.5)
        constant = info["baselines"]["train_prevalence"]
        self.assertEqual(constant["p_failure"], 0.75)
        self.assertAlmostEqual(constant["metrics"]["failure_brier"], 0.3125)

    def test_train_prevalence_is_never_estimated_from_test_when_manifest_is_absent(self):
        predictor = self.fit()
        prediction = self.predict(predictor)
        info = score_forecasts(self.plan, [prediction], [self.outcome(3)], checkpoints=(2,), rollouts=1)["checkpoints"]["2"]
        constant = info["baselines"]["train_prevalence"]
        self.assertEqual(constant["status"], "unavailable_frozen_manifest_not_supplied")
        self.assertNotIn("p_failure", constant)
        self.assertIsNone(constant["metrics"])
        self.assertEqual(info["baselines"]["always_fail"]["metrics"]["failure_brier"], 0)

    def test_frozen_baseline_counts_source_digest_and_identity_are_independently_validated(self):
        predictor = self.fit()
        path = self.root / "frozen" / "manifest.json"
        original = json.loads(path.read_text())
        for key, value in (("p_failure", 0.99), ("class_counts", {"success": 99, "failure": 1}),
                           ("source_episodes_sha256", "0" * 64), ("baseline_sha256", "0" * 64)):
            changed = json.loads(json.dumps(original))
            changed["checkpoint_models"]["2"]["train_prevalence_baseline"][key] = value
            path.write_text(json.dumps(changed))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "baseline"):
                FrozenPredictor(path.parent)
        path.write_text(json.dumps(original))
        self.assertEqual(FrozenPredictor(path.parent).train_prevalence_baselines[2]["p_failure"], 0.5)

    def test_score_rejects_wrong_polarity_duplicate_predictions_or_mixed_live_retrospective(self):
        predictor = self.fit()
        prediction = self.predict(predictor)
        for records in ([{**prediction, "p_failure": prediction["p_success"]}], [{**prediction, "outcome": {"success": False}}], [prediction, prediction],
                        [prediction, {**self.predict(predictor, checkpoint=3), "mode": "retrospective_prefix_analysis", "prediction_stage": "retrospective_after_collection"}]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                score_forecasts(self.plan, records, [self.outcome(3)], checkpoints=(2, 3), rollouts=1)

    def test_retrospective_analysis_is_explicitly_marked_and_cannot_be_mistaken_for_live(self):
        predictor = self.fit()
        self.write_episode(3)
        predictions, outcomes = retrospective_predictions(self.root / "frozen", self.data)
        self.assertEqual(len(predictions), 2)
        self.assertTrue(all(record["mode"] == "retrospective_prefix_analysis" for record in predictions))
        report = score_forecasts(self.plan, predictions, outcomes, checkpoints=predictor.checkpoints, rollouts=2)
        self.assertEqual(report["mode"], "retrospective_prefix_analysis")

    def test_training_cli_creates_usable_frozen_numeric_probe(self):
        with redirect_stdout(io.StringIO()):
            manifest = train_main(["--plan", str(self.plan_path), "--data_dir", str(self.data),
                                   "--output_dir", str(self.root / "cli"), "--layer", "5", "--checkpoints", "2", "3"])
        self.assertEqual(FrozenPredictor(self.root / "cli").probe_sha256, manifest["probe_sha256"])
        self.assertFalse((self.root / "cli" / "linear_probe.pkl").exists())

    def test_score_cli_aggregates_only_verified_committed_test_forecasts(self):
        train_forecasts = self.directory(1) / "forecasts.jsonl"
        train_forecasts.write_text("not TEST predictions; never parsed")
        self.rehash(train_forecasts.parent)
        predictor = self.fit()
        prediction = self.predict(predictor)
        self.write_episode(3)
        self.save_live_forecasts(3, [prediction])
        attempt = self.data / "attempts" / "uncommitted"
        attempt.mkdir(parents=True)
        (attempt / "forecasts.jsonl").write_text("uncommitted garbage")
        with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module()}):
            with redirect_stdout(io.StringIO()):
                report = score_main(["score", "--probe", str(self.root / "frozen"), "--data_dir", str(self.data),
                                     "--partition", "test", "--output_dir", str(self.root / "score")])
        self.assertEqual(report["checkpoints"]["2"]["scored_episodes"], 1)
        self.assertEqual(report["probe_sha256"], predictor.probe_sha256)
        self.assertEqual([json.loads(line) for line in (self.root / "score" / "predictions.jsonl").read_text().splitlines()], [prediction])

    def test_forecast_aggregation_rechecks_bytes_after_commit_verification(self):
        predictor = self.fit()
        prediction = self.predict(predictor)
        self.write_episode(3)
        self.save_live_forecasts(3, [prediction])
        path = self.directory(3) / "forecasts.jsonl"
        def tamper():
            path.write_text(json.dumps({**prediction, "p_failure": 1.0, "p_success": 0.0}) + "\n")
        with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module(tamper)}):
            with self.assertRaisesRegex(ValueError, "forecast input hash mismatch"):
                load_live_forecasts(self.data, self.plan, self.config)

    def test_forecast_aggregation_rejects_episode_reassignment_and_reports_absent_predictions(self):
        predictor = self.fit()
        self.write_episode(3)
        with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module()}):
            predictions, outcomes = load_live_forecasts(self.data, self.plan, self.config)
            self.assertEqual(predictions, [])
            report = score_forecasts(self.plan, predictions, outcomes, checkpoints=(2,), rollouts=2)
            self.assertEqual(report["checkpoints"]["2"]["missing_prediction_episodes"], 1)
            with self.assertRaisesRegex(ValueError, "TEST"):
                load_live_forecasts(self.data, self.plan, self.config, partition="train")
            self.save_live_forecasts(3, [{**self.predict(predictor), "episode_id": "another-episode"}])
            with self.assertRaisesRegex(ValueError, "owning episode"):
                load_live_forecasts(self.data, self.plan, self.config)

    def test_explicit_cli_predictions_must_exactly_match_all_committed_pregrade_rows(self):
        predictor = self.fit()
        self.write_episode(3)
        predictions = [self.predict(predictor, checkpoint=checkpoint) for checkpoint in (2, 3)]
        self.save_live_forecasts(3, predictions)
        export = self.root / "export.jsonl"
        with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module()}):
            for case, rows in (("modified", [{**predictions[0], "p_failure": 0.0, "p_success": 1.0}, predictions[1]]),
                               ("subset", predictions[:1])):
                export.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, "exact export"):
                    score_main(["score", "--probe", str(self.root / "frozen"), "--data_dir", str(self.data),
                                "--predictions", str(export), "--output_dir", str(self.root / case)])
                self.assertFalse((self.root / case).exists())
            export.write_text("".join(json.dumps(row) + "\n" for row in reversed(predictions)))
            with redirect_stdout(io.StringIO()):
                report = score_main(["score", "--probe", str(self.root / "frozen"), "--data_dir", str(self.data),
                                     "--predictions", str(export), "--output_dir", str(self.root / "exact-export")])
        self.assertEqual(report["checkpoints"]["2"]["scored_episodes"], 1)

    def test_after_grade_prediction_is_rejected_even_with_valid_file_hashes_and_live_claim(self):
        predictor = self.fit()
        self.write_episode(3)
        prediction = self.predict(predictor)
        journal = self.save_live_forecasts(3, [prediction])
        stamp = journal.pop(prediction["prediction_event_index"])
        verification_index = next(index for index, row in enumerate(journal) if row["event"] == "verification_start")
        journal.insert(verification_index + 1, stamp)
        for index, row in enumerate(journal):
            row.update(event_index=index, monotonic_ns=index * 100 + 1)
        prediction.update(prediction_event_index=stamp["event_index"], prediction_monotonic_ns=stamp["monotonic_ns"])
        directory = self.directory(3)
        (directory / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in journal))
        (directory / "forecasts.jsonl").write_text(json.dumps(prediction) + "\n")
        self.rehash(directory)
        with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module()}):
            with self.assertRaisesRegex(ValueError, "before native grading"):
                load_live_forecasts(self.data, self.plan, self.config)

    def test_live_journal_requires_exact_probe_turn_and_terminal_outcome_evidence(self):
        predictor = self.fit()
        self.write_episode(3)
        prediction = self.predict(predictor)
        for case in ("probe", "turn", "terminal"):
            journal = self.save_live_forecasts(3, [prediction])
            if case == "terminal":
                journal[-1]["native_outcome_sha256"] = "0" * 64
            else:
                stamp = journal[prediction["prediction_event_index"]]
                stamp["probe_sha256" if case == "probe" else "assistant_turn"] = "0" * 64 if case == "probe" else 99
            directory = self.directory(3)
            (directory / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in journal))
            self.rehash(directory)
            with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module()}):
                with self.subTest(case=case), self.assertRaises(ValueError):
                    load_live_forecasts(self.data, self.plan, self.config)

    def test_rehashed_committed_metadata_cannot_change_loaded_probe_measurement_identity(self):
        predictor = self.fit()
        self.write_episode(3)
        original = self.predict(predictor)
        for key, value in (("model_identity_sha256", "0" * 64), ("extractor_identity_sha256", "0" * 64),
                           ("layer", 2), ("anchor", "pre_gen")):
            prediction = {**original, key: value}
            self.save_live_forecasts(3, [prediction])
            with patch.dict(sys.modules, {"src.benchmark.deepswe.collection": self.verified_collection_module()}):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "loaded frozen predictor"):
                    score_main(["score", "--probe", str(self.root / "frozen"), "--data_dir", str(self.data),
                                "--output_dir", str(self.root / key)])
            self.assertFalse((self.root / key).exists())

    def test_actual_collector_persists_forecasts_before_native_grade_and_cli_can_score_them(self):
        from src.benchmark.deepswe.collection import collect_episode, completion_records
        from src.benchmark.deepswe.common import publish_episode
        predictor = self.fit()
        task = self.tasks[3]
        source = self
        class FakeClient:
            attempts = []
            turn = 0
            def identity(self):
                return source.model
            def complete(self, messages, tools, *, seed):
                self.turn += 1
                request = {"messages": messages, "tools": tools, "seed": seed}
                return {"id": f"trace-{self.turn}", "choices": [{"message": {"role": "assistant", "content": "act"}, "finish_reason": "stop"}]}, request
            def features(self, request, response, deployment, folder):
                x, _ = source.features(3, steps=self.turn)
                return x[-2:], {"request_sha256": digest(request), "completion_token_ids_sha256": digest([2]),
                                 "trace_id": response["id"], "prompt_tokens": self.turn + 20, "completion_tokens": 1}
        config = {"n_rollouts": 1, "model": {"model": self.model["model"], "temperature": 0.0, "max_tokens": 4},
                  "seed": 0, "layers": [2, 5], "anchors": ["pre_gen", "post_gen"],
                  "model_identity": self.model, "extractor_identity": self.extractor,
                  "max_agent_turns": None, "agent_timeout_seconds": 30, "verifier_timeout_seconds": 30,
                  "command_timeout_seconds": 5, "outcome_policy": "natural_completion_only",
                  "image_lock": {"tasks": {task["task_id"]: {"fixture": True}}}}
        live = self.root / "live-collection"
        live.mkdir()
        (live / "selection.json").write_text(json.dumps(self.plan))
        (live / "run_config.json").write_text(json.dumps(config))
        attempt = live / "attempts" / "owned-fixture"
        grade_started = []
        def runtime(*args, model_callback, before_verifier):
            for turn in range(3):
                model_callback(messages=[{"role": "user", "content": f"turn {turn}"}], tools=[])
            before_verifier({"agent_stopped": True})
            predictions = [json.loads(line) for line in (attempt / "forecasts.jsonl").read_text().splitlines()]
            self.assertEqual([record["checkpoint"] for record in predictions], [2, 3])
            self.assertFalse((attempt / "native_outcome.json").exists())
            events = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
            grade_index = next(record["event_index"] for record in events if record["event"] == "verification_start")
            self.assertTrue(all(record["prediction_event_index"] < grade_index for record in predictions))
            self.assertTrue(all("outcome" not in record and "success" not in record for record in predictions))
            grade_started.append(True)
            return {"status": "completed", "success": False, "reward": 0, "classification": "failure", "truncated": False}
        completion = collect_episode(Path("unused"), Path("unused"), Path("unused"), task, 0, self.plan,
                                     config, attempt, runtime=runtime, client=FakeClient(), predictor=predictor)
        self.assertEqual(grade_started, [True])
        destination = live / "episodes" / task["task_id"] / "rollout_000"
        publish_episode(attempt, destination, completion)
        self.assertEqual(len(completion_records(live, self.plan, config)), 1)
        predictions, outcomes = load_live_forecasts(live, self.plan, config)
        self.assertEqual(len(predictions), 2)
        with redirect_stdout(io.StringIO()):
            report = score_main(["score", "--probe", str(self.root / "frozen"), "--data_dir", str(live),
                                 "--output_dir", str(self.root / "live-score")])
        self.assertEqual(report["mode"], "live_pregrade")
        self.assertEqual(report["checkpoints"]["2"]["scored_episodes"], 1)
        self.assertLess(report["checkpoints"]["2"]["metrics"]["failure_brier"], 0.1)


if __name__ == "__main__":
    unittest.main()
