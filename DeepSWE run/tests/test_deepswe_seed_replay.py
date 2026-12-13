"""Offline checks for the fixed-prompt replay and its seed-0 control."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.replay_deepswe_seed import TASK_ID, TURN, main, replay
from src.benchmark.deepswe.common import digest


class TestSeedReplay(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "configs/deepswe/collection.pilot.128k.seeded.json"
        self.config = json.loads(path.read_text())
        settings = self.config["model"]
        request = {"messages": [{"role": "user", "content": "Read a file"}], "tools": [], "seed": 0,
                   "stream": True, "stream_options": {"include_usage": True},
                   **{key: settings[key] for key in ("model", "max_tokens", "temperature", "top_p")}}
        self.baseline = {"model_info": {"model_revision": settings["model_revision"], "context_limit": 131072,
                                        "pod_id": "stopped-pod"},
                         "request": request, "request_sha256": digest(request), "prompt_token_ids": [1, 2],
                         "prompt_token_ids_sha256": digest([1, 2]), "completion_token_ids": [3],
                         "completion_token_ids_sha256": digest([3]), "finish_reason": "tool_calls", "tool_parse_errors": [],
                         "generation": {"seed": 0, "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 4096},
                         "parsed_message": {"tool_calls": [{"id": "original", "function": {
                             "name": "bash", "arguments": '{"command":"ls"}'}}]}}

    def test_control_matches_tokens_and_actions_before_trying_alternate_seeds(self):
        baseline = self.baseline
        for reproduce in (True, False):
            with self.subTest(reproduce=reproduce), tempfile.TemporaryDirectory() as directory:
                seeds = []

                class Client:
                    def __init__(self, settings):
                        pass

                    def identity(self):
                        return {**baseline["model_info"], "pod_id": "new-pod"}

                    def complete(self, messages, tools, *, seed):
                        seeds.append(seed)
                        return {}, {**baseline["request"], "messages": messages, "tools": tools, "seed": seed}

                    def features(self, request, response, identity, folder):
                        trace = deepcopy(baseline)
                        seed = request["seed"]
                        trace["generation"]["seed"] = seed
                        trace["trace_id"] = str(seed)
                        if seed or not reproduce:
                            trace["completion_token_ids"] = [4]
                        call = trace["parsed_message"]["tool_calls"][0]
                        call["id"] = "new"
                        call["function"]["arguments"] = '{"command": "pwd"}' if seed else '{ "command": "ls" }'
                        return None, trace

                    def close(self):
                        pass

                output = Path(directory) / "replay"
                report = replay(self.config, baseline, output, client_factory=Client)
                self.assertEqual(report, json.loads((output / "replay_report.json").read_text()))
                self.assertTrue(report["runs"][0]["same_actions"])
                if reproduce:
                    self.assertEqual(report["status"], "completed")
                    self.assertEqual(seeds, report["seeds"])
                    self.assertTrue(all(run["different_valid_actions"] for run in report["runs"][1:]))
                else:
                    self.assertEqual(report["status"], "control_mismatch")
                    self.assertEqual(seeds, [0])

    def test_offline_check_rejects_modified_prompt(self):
        self.baseline["request"]["messages"][0]["content"] = "Different prompt"
        with self.assertRaisesRegex(ValueError, "intact seed-0 trace"):
            replay(self.config, self.baseline)

    def test_cli_restores_tool_schema_insertion_order_from_the_native_call_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = root / "collection" / "episodes" / TASK_ID / "rollout_000"
            manifest = episode / "agent_traces" / f"turn_{TURN:05d}" / "manifest.json"
            manifest.parent.mkdir(parents=True)
            self.baseline["trace_id"] = "baseline-id"
            self.baseline["request"]["tools"] = [{"type": "function", "function": {"name": "bash", "description": "Run"}}]
            manifest.write_text(json.dumps(self.baseline, sort_keys=True))
            (root / "collection-config.json").write_text(json.dumps(self.config))
            (episode / "model_calls.jsonl").write_text(json.dumps({"request": self.baseline["request"],
                                                                 "response": {"id": "baseline-id"}}) + "\n")
            with patch("scripts.replay_deepswe_seed.replay", return_value={"status": "prepared"}) as run, patch("builtins.print"):
                self.assertEqual(main(["--pilot_dir", str(root)]), 0)
            tool = run.call_args.args[1]["request"]["tools"][0]
            self.assertEqual(list(tool), ["type", "function"])
            self.assertEqual(list(tool["function"]), ["name", "description"])
