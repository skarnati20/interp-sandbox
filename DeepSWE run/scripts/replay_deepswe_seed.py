"""Replay the saved DeepSWE task 3 loop onset against an authenticated service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.capacity import _deadline
from src.benchmark.deepswe.collection import response_seed
from src.benchmark.deepswe.common import atomic_json, digest
from src.benchmark.deepswe.inference import ActivationClient, normalized_identity, validate_settings

TASK_ID = "actionlint-action-pinning-lint"
TURN = 20


def bash_actions(trace):
    """Compare parsed commands in order, ignoring generated tool-call IDs."""
    if trace.get("finish_reason") != "tool_calls" or trace.get("tool_parse_errors") != []:
        return []
    calls = trace["parsed_message"].get("tool_calls") or []
    commands = []
    for call in calls:
        function = call["function"]
        try:
            arguments = json.loads(function["arguments"])
        except (TypeError, ValueError):
            return []
        if (function["name"] != "bash" or not isinstance(arguments, dict) or set(arguments) != {"command"}
                or not isinstance(arguments["command"], str) or not arguments["command"].strip()):
            return []
        commands.append(arguments["command"])
    return commands


def replay(config, baseline, output=None, *, client_factory=ActivationClient):
    settings = validate_settings(config["model"])
    request = baseline["request"]
    identity = baseline["model_info"]
    expected_request = {"messages": request["messages"], "tools": request["tools"], "seed": 0,
                        "stream": True, "stream_options": {"include_usage": True},
                        **{key: settings[key] for key in ("model", "max_tokens", "temperature", "top_p")}}
    if (request != expected_request or digest(request) != baseline["request_sha256"]
            or any(digest(baseline[f"{part}_token_ids"]) != baseline[f"{part}_token_ids_sha256"]
                   for part in ("prompt", "completion"))
            or identity["model_revision"] != settings["model_revision"]
            or identity["context_limit"] != settings["expected_context_limit"]
            or not (baseline_actions := bash_actions(baseline))):
        raise ValueError("Replay requires the intact seed-0 trace and its original generation settings")
    scheduled = response_seed({"seed_schedule": "per_response_v1", "seed": 0}, TASK_ID, 0, TURN)
    seeds = [0, scheduled, 1, 2]
    report = {"schema_version": 1, "purpose": "seed_replay_only", "task_id": TASK_ID,
              "assistant_turn": TURN, "baseline_request_sha256": baseline["request_sha256"],
              "prompt_tokens": len(baseline["prompt_token_ids"]), "seeds": seeds, "runs": [], "status": "prepared"}
    if output is None:
        return report

    output.mkdir(mode=0o700)
    path = output / "replay_report.json"
    atomic_json(path, report)
    try:
        with _deadline(900):
            client = client_factory(settings)
            try:
                live = client.identity()
                if normalized_identity(live) != normalized_identity(identity):
                    report["status"] = "service_identity_mismatch"
                    raise ValueError("Replay service differs from the baseline service identity")
                for seed in seeds:
                    response, sent = client.complete(request["messages"], request["tools"], seed=seed)
                    _, trace = client.features(sent, response, live, output / f"seed-{seed}")
                    if (sent != {**request, "seed": seed} or trace["prompt_token_ids"] != baseline["prompt_token_ids"]
                            or trace["generation"] != {**baseline["generation"], "seed": seed}):
                        report["status"] = "request_mismatch"
                        raise ValueError("Replay changed the baseline prompt or generation settings")
                    actions = bash_actions(trace)
                    run = {"seed": seed, "trace_id": trace["trace_id"], "finish_reason": trace["finish_reason"],
                           "parse_errors": len(trace["tool_parse_errors"]), "valid_bash_actions": len(actions),
                           "same_completion_tokens": trace["completion_token_ids"] == baseline["completion_token_ids"],
                           "same_actions": bool(actions) and actions == baseline_actions,
                           "different_valid_actions": bool(actions) and actions != baseline_actions}
                    report["runs"].append(run)
                    if seed == 0 and not (run["same_completion_tokens"] and run["same_actions"]):
                        report["status"] = "control_mismatch"
                        break
                    atomic_json(path, report)
                else:
                    report["status"] = "completed"
            finally:
                client.close()
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except Exception as error:
        if report["status"] == "prepared":
            report["status"] = "failed"
        report["error_class"] = type(error).__name__
    finally:
        atomic_json(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot_dir", type=Path, required=True, help="Saved 128k task 3 pilot artifacts")
    parser.add_argument("--config", type=Path, help="Collection settings, defaulting to the saved pilot config")
    parser.add_argument("--output_dir", type=Path, help="Fresh diagnostic directory. Omit for local input verification only.")
    args = parser.parse_args(argv)
    config = args.config or args.pilot_dir / "collection-config.json"
    manifest = (args.pilot_dir / "collection" / "episodes" / TASK_ID / "rollout_000" / "agent_traces"
                / f"turn_{TURN:05d}" / "manifest.json")
    baseline = json.loads(manifest.read_text())
    # The canonical manifest sorts JSON keys. Qwen's template renders tool
    # schemas in insertion order, which survives in the native call log.
    calls = manifest.parents[2] / "model_calls.jsonl"
    original, = [row["request"] for line in calls.read_text().splitlines()
                if (row := json.loads(line)).get("response", {}).get("id") == baseline["trace_id"]]
    for key in ("messages", "tools"):
        if original[key] != baseline["request"][key]:
            raise ValueError("Native call log differs from the saved baseline request")
        baseline["request"][key] = original[key]
    report = replay(json.loads(config.read_text()), baseline, args.output_dir)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] not in {"prepared", "completed"})


if __name__ == "__main__":
    raise SystemExit(main())
