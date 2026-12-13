"""The optional 262k preparation preserves model, budget, and task boundaries."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from src.benchmark.deepswe.collection import validate_config
from src.benchmark.deepswe.inference import context_capacity
from src.benchmark.deepswe.plans import create_plan, selected_tasks

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return json.loads((ROOT / "configs/deepswe" / name).read_text())


class TestDeepSWECapacityConfigs(unittest.TestCase):
    def test_requested_context_matches_the_pinned_native_text_position_limit(self):
        fixture = ROOT / "tests/fixtures/qwen3_8_27b"
        source = json.loads((fixture / "source.json").read_text())
        raw = (fixture / "config.json").read_bytes()
        self.assertEqual(source["revision"], "37561816e66b5b9153b1b64c10968c18c1e6f4a0")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), source["files"]["config.json"])
        native = json.loads(raw)
        self.assertEqual(native["text_config"]["max_position_embeddings"], 262144)
        self.assertEqual(config("agent.qwen3_8_27b.262k.service.json")["context_limit"], native["text_config"]["max_position_embeddings"])

    def test_new_service_changes_only_context_from_the_existing_pinned_service(self):
        original = config("agent.qwen3_8_27b.service.json")
        large = config("agent.qwen3_8_27b.262k.service.json")
        self.assertEqual(original["context_limit"], 32768)
        self.assertEqual(large["context_limit"], 262144)
        expected = {**original, "context_limit": 262144}
        self.assertEqual(large, expected)
        self.assertEqual(large["model_revision"], "37561816e66b5b9153b1b64c10968c18c1e6f4a0")
        self.assertEqual(large["tokenizer_revision"], large["model_revision"])
        self.assertEqual(large["role"], "assistant")
        self.assertEqual(large["tool_parser_family"], "qwen3_5_xml")
        self.assertEqual(large["chat_template_kwargs"], {"enable_thinking": False, "preserve_thinking": True})
        self.assertEqual(large["layer_ids"], [32])
        self.assertEqual(large["anchors"], ["pre_gen", "post_gen"])

    def test_large_context_pilot_preserves_task_three_and_all_existing_bounds(self):
        original = config("collection.pilot.json")
        large = config("collection.pilot.262k.json")
        expected = copy.deepcopy(original)
        expected["model"]["expected_context_limit"] = 262144
        self.assertEqual(large, expected)
        plan = create_plan(task_numbers=[3], mode="pilot")
        self.assertEqual([(task["task_number"], task["probe_split"]) for task in selected_tasks(plan)], [(3, None)])
        self.assertEqual(validate_config(large, plan), large)
        self.assertEqual(large["max_agent_turns"], 200)
        self.assertEqual((large["agent_timeout_seconds"], large["verifier_timeout_seconds"], large["wall_clock_seconds"]), (5400, 1800, 7800))
        service = config("agent.qwen3_8_27b.262k.service.json")
        capacity = context_capacity(service, large["model"])
        self.assertEqual(capacity["effective_prompt_tokens"], 258048)
        self.assertEqual(service["max_new_tokens"], large["model"]["max_tokens"])
        self.assertEqual(large["model"]["max_tokens"], 4096)
        with self.assertRaises(ValueError):
            context_capacity(config("agent.qwen3_8_27b.service.json"), large["model"])


if __name__ == "__main__":
    unittest.main()
