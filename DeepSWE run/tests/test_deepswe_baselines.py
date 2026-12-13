"""Scalar baselines use TRAIN labels and exact, outcome-free checkpoint receipts."""
import json
import shutil
import unittest

from src.benchmark.deepswe import baselines, forecast
from tests import test_deepswe_forecast as fixtures


class TestPrefixBaselines(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TestDeepSWEForecast()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        for number in (1, 2):
            for rollout in (0, 1):
                self.journal(number, rollout)

    def journal(self, number, rollout=0, predictions=()):
        f = self.fixture
        folder = f.directory(number, rollout)
        completion = json.loads((folder / "completion.json").read_text())
        success = completion["outcome"]["success"]
        interval, tokens = (5, 10) if success else (20, 80)
        events = []
        def event(kind, seconds, **values):
            stamp = {"event_index": len(events), "event": kind, "monotonic_ns": int(seconds * 1e9), **values}
            events.append(stamp)
            return stamp
        event("episode_start", 0)
        for turn in range(1, completion["n_agent_steps"] + 1):
            event("assistant_response", turn * interval, assistant_turn=turn,
                  completion_tokens=tokens, prompt_tokens=100 + turn,
                  trace_id=f"trace-{number}-{rollout}-{turn - 1}", prefix_sha256=fixtures.digest([number, rollout, turn - 1]))
            for prediction in predictions:
                if prediction["checkpoint"] == turn:
                    stamp = event("forecast", turn * interval, assistant_turn=turn, probe_sha256=prediction["probe_sha256"])
                    prediction.update(prediction_event_index=stamp["event_index"], prediction_monotonic_ns=stamp["monotonic_ns"])
        event("verification_start", (completion["n_agent_steps"] + 1) * interval)
        event("terminal_outcome", (completion["n_agent_steps"] + 2) * interval,
              native_outcome_sha256=fixtures.digest(json.loads((folder / "native_outcome.json").read_text())))
        (folder / "events.jsonl").write_text("".join(json.dumps(item) + "\n" for item in events))
        if predictions:
            (folder / "forecasts.jsonl").write_text("".join(json.dumps(item) + "\n" for item in predictions))
        f.rehash(folder)
        return events

    def predict(self, predictor, number=3, rollout=0, checkpoint=2, success=False):
        f = self.fixture
        f.write_episode(number, rollout, success=success)
        events = self.journal(number, rollout)
        x, rows = f.features(number, rollout, steps=checkpoint, success=success)
        return predictor.predict_prefix(x[-2:], rows[-2:], layer_ids=[2, 5], model_identity=f.model,
                                        extractor_identity=f.extractor, checkpoint=checkpoint,
                                        prefix_statistics=baselines.prefix_statistics(events, checkpoint))

    def test_prefix_uses_only_generated_tokens_and_elapsed_time_through_checkpoint(self):
        events = self.journal(1)
        expected = {"generated_tokens": 160, "elapsed_seconds": 40.0}
        self.assertEqual(baselines.prefix_statistics(events, 2), expected)
        events[-3]["completion_tokens"] = 999999
        events[-3]["monotonic_ns"] = 999999999999
        self.assertEqual(baselines.prefix_statistics(events, 2), expected)
        for values in ({"generated_tokens": True, "elapsed_seconds": 1},
                       {"generated_tokens": 1, "elapsed_seconds": float("nan")}):
            with self.assertRaisesRegex(ValueError, "statistics"):
                baselines.validate_statistics(values)

    def test_train_only_baselines_freeze_predict_and_score_on_same_task_weighted_population(self):
        f = self.fixture
        predictor = f.fit()
        self.assertEqual(predictor.prefix_baselines[2]["status"], "frozen_train_only")
        predictions = [self.predict(predictor, rollout=k) for k in (0, 1)] + [self.predict(predictor, number=4, success=True)]
        outcomes = [json.loads((f.directory(n, k) / "completion.json").read_text()) for n, k in ((3, 0), (3, 1), (4, 0))]
        report = forecast.score_forecasts(f.plan, predictions, outcomes, checkpoints=(2,), rollouts=2,
                                          frozen_manifest=predictor.manifest, probe_sha256=predictor.probe_sha256)
        checkpoint = report["checkpoints"]["2"]
        self.assertEqual(checkpoint["scored_episodes"], 3)
        for name in baselines.FEATURES:
            p = [item["baseline_predictions"][name]["p_failure"] for item in predictions]
            expected = ((1 - p[0]) ** 2 / 2 + (1 - p[1]) ** 2 / 2 + p[2] ** 2) / 2
            self.assertAlmostEqual(checkpoint["baselines"][name]["metrics"]["failure_brier"], expected)
            self.assertGreater(p[0], p[2])
        # Changing TEST outcomes affects metrics, never the frozen TRAIN fit.
        frozen = predictor.prefix_baselines
        outcomes[0]["outcome"]["success"] = True
        forecast.score_forecasts(f.plan, predictions, outcomes, checkpoints=(2,), rollouts=2, frozen_manifest=predictor.manifest)
        self.assertEqual(frozen, forecast.FrozenPredictor(f.root / "frozen").prefix_baselines)

    def test_future_training_receipts_do_not_change_earlier_checkpoint_baselines(self):
        f = self.fixture
        first = f.fit()
        for number in (1, 2):
            for rollout in (0, 1):
                events = self.journal(number, rollout)
                for event in events:
                    if event.get("assistant_turn") == 3:
                        event["completion_tokens"] = 99999
                        event["monotonic_ns"] += 1000000000
                folder = f.directory(number, rollout)
                (folder / "events.jsonl").write_text("".join(json.dumps(item) + "\n" for item in events))
                f.rehash(folder)
        later = f.fit(name="later")
        self.assertEqual(first.prefix_baselines[2], later.prefix_baselines[2])
        self.assertNotEqual(first.prefix_baselines[3], later.prefix_baselines[3])

    def test_missing_legacy_receipts_report_unavailable_without_dropping_train_episodes(self):
        f = self.fixture
        (f.directory(1) / "events.jsonl").unlink()
        f.rehash(f.directory(1))
        predictor = f.fit()
        info = predictor.prefix_baselines[2]
        self.assertEqual(info["status"], "unavailable_missing_prefix_statistics")
        self.assertEqual(len(info["missing_train_episodes"]), 1)
        self.assertEqual(predictor.manifest["checkpoint_models"]["2"]["samples"], 4)
        self.assertEqual(info["models"], {})

    def test_frozen_parameters_and_prediction_probabilities_are_checked(self):
        f = self.fixture
        predictor = f.fit()
        prediction = self.predict(predictor)
        prediction["baseline_predictions"]["token_count"]["p_failure"] = 0.0
        with self.assertRaisesRegex(ValueError, "baseline probabilities"):
            forecast.score_forecasts(f.plan, [prediction], [f.outcome(3)], checkpoints=(2,), frozen_manifest=predictor.manifest)
        path = f.root / "frozen/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["checkpoint_models"]["2"]["prefix_baselines"]["models"]["token_count"]["coef"] += 1
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "baseline evidence"):
            forecast.FrozenPredictor(path.parent)

    def test_live_and_retrospective_statistics_match_exact_journal_prefix(self):
        from unittest.mock import patch
        f = self.fixture
        predictor = f.fit()
        prediction = self.predict(predictor)
        self.journal(3, predictions=[prediction])
        with patch.dict("sys.modules", {"src.benchmark.deepswe.collection": f.verified_collection_module()}):
            live, outcomes = forecast.load_live_forecasts(f.data, f.plan, f.config)
        self.assertEqual(live[0]["prefix_statistics"], prediction["prefix_statistics"])
        retrospective, _ = forecast.retrospective_predictions(f.root / "frozen", f.data)
        self.assertEqual(retrospective[0]["baseline_predictions"], prediction["baseline_predictions"])
        prediction["prefix_statistics"]["generated_tokens"] += 99999
        self.journal(3, predictions=[prediction])
        with patch.dict("sys.modules", {"src.benchmark.deepswe.collection": f.verified_collection_module()}), \
                self.assertRaisesRegex(ValueError, "exact pregrade journal prefix"):
            forecast.load_live_forecasts(f.data, f.plan, f.config)

    def test_all_six_default_checkpoints_train_and_score_with_early_and_missing_tasks(self):
        import numpy as np
        from contextlib import redirect_stdout
        import io

        f = self.fixture
        f.config.update(activation_capture="checkpoints", checkpoints=list(forecast.DEFAULT_CHECKPOINTS))
        (f.data / "run_config.json").write_text(json.dumps(f.config))
        def episode(number, rollout, success, steps):
            folder = f.directory(number, rollout)
            if folder.exists():
                shutil.rmtree(folder)
            f.write_episode(number, rollout, success=success, steps=steps)
            x, rows = f.features(number, rollout, steps=steps, success=success)
            indices = [i for i, row in enumerate(rows) if row["assistant_turn"] in forecast.DEFAULT_CHECKPOINTS]
            np.savez_compressed(folder / "features/feat.shard0.npz", X=x[indices], layer_ids=[2, 5])
            (folder / "features/meta.shard0.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in indices))
            record = json.loads((folder / "completion.json").read_text())
            record.update(feature_rows=len(indices), activation_turns=[p for p in forecast.DEFAULT_CHECKPOINTS if p <= steps])
            (folder / "completion.json").write_text(json.dumps(record))
            self.journal(number, rollout)
        for number in (1, 2):
            for rollout in (0, 1):
                episode(number, rollout, bool(rollout), 75)
        with redirect_stdout(io.StringIO()):
            fixtures.train_main(["--plan", str(f.plan_path), "--data_dir", str(f.data),
                                 "--output_dir", str(f.root / "frozen"), "--layer", "5"])
        predictor = forecast.FrozenPredictor(f.root / "frozen")
        self.assertEqual(predictor.checkpoints, (1, 5, 10, 25, 50, 75))
        episode(3, 0, False, 75)
        episode(4, 0, True, 75)
        episode(5, 0, True, 1)
        predictions, outcomes = forecast.retrospective_predictions(f.root / "frozen", f.data)
        report = forecast.score_forecasts(f.plan, predictions, outcomes, checkpoints=predictor.checkpoints, rollouts=2,
                                           frozen_manifest=predictor.manifest, probe_sha256=predictor.probe_sha256)
        self.assertEqual(report["checkpoints"]["1"]["scored_episodes"], 3)
        self.assertEqual(report["checkpoints"]["5"]["early_completed_episodes"], 1)
        for info in report["checkpoints"].values():
            self.assertEqual(info["missing_outcome_episodes"], 5)
            self.assertTrue(all(info["baselines"][name]["metrics"] is not None for name in baselines.FEATURES))


if __name__ == "__main__":
    unittest.main()
