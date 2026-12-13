"""Score saved live forecasts, or explicitly perform retrospective prefix analysis.

True live predictions are produced by FrozenPredictor.predict_prefix in the
trusted collector before its native grader. This CLI never claims a new
after-collection prediction was live.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.common import REPLAY_FEATURE_ORIGIN
from src.benchmark.deepswe.forecast import (FrozenPredictor, load_live_forecasts, retrospective_predictions,
                                            score_forecasts, score_replay_experiment)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "retrospective"))
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Optional exact export of committed live forecasts; checked against the authoritative per-episode records")
    parser.add_argument("--partition", choices=("test",), default="test", help="Only the saved held-out TEST partition can be scored")
    args = parser.parse_args(argv)
    predictor = FrozenPredictor(args.probe)
    config = json.loads((args.data_dir / "run_config.json").read_text())
    replay = predictor.manifest.get("feature_origin") == REPLAY_FEATURE_ORIGIN
    if replay and args.mode != "retrospective":
        parser.error("Exact-token replay uses retrospective scoring")
    if args.mode == "retrospective":
        if args.predictions is not None:
            parser.error("--predictions belongs to score mode")
        predictions, outcomes = retrospective_predictions(args.probe, args.data_dir)
    else:
        committed_predictions, outcomes = load_live_forecasts(args.data_dir, predictor.plan, config, partition=args.partition)
        predictions = committed_predictions if args.predictions is None else [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
        canonical = lambda row: json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if args.predictions is not None and sorted(map(canonical, predictions)) != sorted(map(canonical, committed_predictions)):
            raise ValueError("--predictions must be an exact export of all committed pregrade forecasts; modified or omitted rows are forbidden")
        if any(record.get("mode") != "live_pregrade" for record in predictions):
            raise ValueError("score mode accepts only saved live predictions; use retrospective mode for later prefix analysis")
    expected = {"probe_sha256": predictor.probe_sha256, "model_identity_sha256": predictor.manifest["model_identity_sha256"],
                "extractor_identity_sha256": predictor.manifest["extractor_identity_sha256"],
                "layer": predictor.layer, "anchor": predictor.anchor}
    if any(any(record.get(key) != value for key, value in expected.items()) for record in predictions):
        raise ValueError("Forecast model/extractor/layer/anchor identity differs from the loaded frozen predictor")
    if replay:
        report = score_replay_experiment(predictor, predictions, outcomes, rollouts=config["n_rollouts"])
    else:
        report = score_forecasts(predictor.plan, predictions, outcomes, checkpoints=predictor.checkpoints,
                                 rollouts=config.get("n_rollouts", 1), probe_sha256=predictor.probe_sha256,
                                 frozen_manifest=predictor.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "predictions.jsonl").write_text("".join(json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in predictions))
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
