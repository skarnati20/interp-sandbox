"""Offline checks for saved-prompt smoke diagnostics."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from scripts.smoke_deepswe_vllm import STOPS, boundary_prompt, checked_prompt, fingerprint_snapshot, force_length
from src.benchmark.deepswe.inference import InferenceLimit
from src.benchmark.deepswe.vllm import VLLMRolloutClient

ROOT = Path(__file__).resolve().parents[1]


class TestVLLMSmoke(unittest.TestCase):
    def test_snapshot_verifies_both_repository_and_shared_blob_layouts(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            repo = cache / "models--fixture--coder"
            snapshot = repo / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            blob = repo / "blobs"
            blob.mkdir()
            contents = b"pinned checkpoint shard"
            digest = hashlib.sha256(contents).hexdigest()
            hub_blob = blob / digest
            hub_blob.write_bytes(contents)
            shard = snapshot / "model.safetensors"
            shard.symlink_to("../../blobs/" + digest)
            settings = {"model": "fixture/coder", "model_revision": "a" * 40}
            expected = fingerprint_snapshot(snapshot, settings)
            shared = cache / "blobs" / "shared-weight"
            shared.parent.mkdir()
            hub_blob.rename(shared)
            hub_blob.symlink_to("../../blobs/shared-weight")
            self.assertEqual(fingerprint_snapshot(snapshot, settings), expected)
            shared.write_bytes(b"changed weights")
            with self.assertRaisesRegex(ValueError, "content hash"):
                fingerprint_snapshot(snapshot, settings)

    def test_renderer_boundary_checked_before_any_decode(self):
        rendered = []

        def render(_client, request):
            message = request["messages"][-1]["content"]
            rendered.append(message)
            return [3] * (4 + message.count(" x"))

        original = {"messages": [{"role": "user", "content": "saved"}]}
        with patch("scripts.smoke_deepswe_vllm.render", side_effect=render):
            request, prompt = boundary_prompt(None, original, 12, 4)
            _, overflow = boundary_prompt(None, original, 13, 4)
        self.assertEqual(original["messages"][-1]["content"], "saved")
        self.assertEqual(len(checked_prompt(prompt, 16, 4)), 12)
        with self.assertRaises(InferenceLimit):
            checked_prompt(overflow, 16, 4)
        self.assertEqual(force_length(request, 4)["min_tokens"], 4)
        self.assertEqual(len(rendered), 2)

    def test_stream_preserves_terminal_stop_evidence_for_both_qwen_tokens(self):
        settings = json.loads((ROOT / "configs/deepswe/collection.experiment.vllm.json").read_text())["model"]

        def respond(request):
            body = json.loads(request.content)
            token, = body["allowed_token_ids"]
            self.assertEqual(body["stop_token_ids"], STOPS)
            info = {"id": "diagnostic", "model": settings["model"]}
            # vLLM may leave the primary EOS stop_reason unset.
            stop = None if token == STOPS[0] else token
            choice = {"index": 0, "delta": {}, "token_ids": [token], "finish_reason": "stop", "stop_reason": stop}
            chunks = [{"prompt_token_ids": [3, 4], "choices": [choice]},
                      {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}]
            return httpx.Response(200, text="".join(f"data: {json.dumps({**info, **chunk})}\n\n" for chunk in chunks)
                                  + "data: [DONE]\n\n")

        with patch.dict("os.environ", {"DEEPSWE_MODEL_API_KEY": "offline-smoke-test-key"}), \
                httpx.Client(transport=httpx.MockTransport(respond)) as transport:
            client = VLLMRolloutClient(settings, client=transport)
            request = client.chat_request([{"role": "user", "content": "saved"}], [], seed=0)
            for token in STOPS:
                with self.subTest(token=token):
                    trace = client.complete_request({**request, "max_tokens": 8, "allowed_token_ids": [token]},
                                                    diagnostic=True)
                    self.assertEqual(trace["completion_token_ids"], [token])
                    choice = client.attempts[-1]["terminal_choice"]
                    self.assertEqual(choice["token_ids"], [token])
                    self.assertEqual(choice["stop_reason"], None if token == STOPS[0] else token)
