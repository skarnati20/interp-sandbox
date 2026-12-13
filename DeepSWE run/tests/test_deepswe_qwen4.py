"""Qwen4 protocol tests and real random-model CPU activation checks."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import torch
try:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel
except ImportError:
    Qwen4MoeTextConfig = Qwen4MoeTextModel = None

from scripts.serve_deepswe_qwen4 import command
from scripts.check_deepswe_qwen4 import reference_prompt_ids
from src.benchmark.deepswe.collection import validate_config
from src.benchmark.deepswe.common import digest
from src.benchmark.deepswe.inference import InferenceLimit, InferenceUnavailableError, TraceValidationError, validate_settings
from src.benchmark.deepswe.plans import load_plan
from src.benchmark.deepswe.qwen4 import (REPRESENTATION, ROOT, cached_snapshot, load_tokenizer, profile_identity, release,
                                       validate_replay_config, verify_snapshot)
from src.benchmark.deepswe.token_replay import validate_model
from src.benchmark.deepswe.vllm import VLLMRolloutClient, validate_token_trace
from src.bizagent_inference.qwen4 import Qwen4ReplayEngine


def settings():
    return json.loads((ROOT / "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json").read_text())["model"]


def fixture():
    config = Qwen4MoeTextConfig(
        vocab_size=128, hidden_size=16, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_conv_kernel_dim=2,
        hc_count=4, hc_lowrank=4, ple_layer_ids=[2], ngram_vocab_size_base=17, heads_per_ngram=2,
        make_ngram_vocab_size_divisible_by=1, split_ngram_parts=1, indexer_n_heads=2, indexer_kv_heads=1,
        indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=4, max_position_embeddings=128,
        eos_token_id=1, rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                                        "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]})
    torch.manual_seed(7)
    return Qwen4MoeTextModel(config)


@unittest.skipUnless(Qwen4MoeTextConfig is not None, "Use the isolated Qwen4 Transformers 5.26 replay environment")
class TestQwen4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_profile_and_ten_forty_plan_keep_existing_label_and_checkpoint_policy(self):
        raw = json.loads((ROOT / "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json").read_text())
        plan = load_plan(ROOT / "configs/deepswe/plan.experiment.vllm.10-40.json")
        config = validate_config(raw, plan)
        self.assertEqual(config["checkpoints"], [1, 5, 10])
        self.assertEqual(config["outcome_policy"], "natural_completion_only")
        self.assertEqual(config["model"]["max_tokens"], 1048575)
        for change in ({"model": "Qwen/Qwen4-35B-A3B"}, {"model_revision": "0" * 40},
                       {"quantization": "bf16"}, {"tokenizer_mode": "compat"},
                       {"stop_token_ids": [248046]}, {"completion_budget": "fixed"},
                       {"vllm_image": "vllm/vllm-openai:qwen4"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_settings({**settings(), **change})

    def test_launcher_is_one_gpu_pinned_fp8_and_explicit_context(self):
        launch = command(settings(), Path("/snapshot"), 18002)
        for flag, value in (("--tensor-parallel-size", "1"), ("--max-num-seqs", "1"),
                            ("--max-model-len", "1048576"), ("--quantization", "fp8"),
                            ("--kv-cache-dtype", "bfloat16"),
                            ("--attention-config.indexer_kv_dtype", "bf16"),
                            ("--tool-call-parser", "qwen4")):
            self.assertEqual(launch[launch.index(flag) + 1], value)
        self.assertNotIn("--speculative-config", launch)
        self.assertIn("--enable-scale-out", launch)
        self.assertIn('{"cpu_offload":false}', launch)

    def test_gpu_entrypoints_refuse_unidentified_pods_before_any_gpu_or_network_call(self):
        from scripts.check_deepswe_qwen4 import main as check_main
        from scripts.serve_deepswe_qwen4 import main as serve_main
        cfg = settings()
        with tempfile.TemporaryDirectory() as folder:
            prompts = Path(folder) / "prompts.json"
            prompts.write_text(json.dumps({"model": cfg["model"], "model_revision": cfg["model_revision"],
                "profile": profile_identity(cfg), "prompts": [{"prompt_token_ids": [3],
                                                              "prompt_token_ids_sha256": digest([3])}]}))
            with patch.dict(os.environ, {"RUNPOD_POD_ID": ""}), \
                    patch("subprocess.check_output", side_effect=AssertionError("GPU queried")), \
                    patch("torch.cuda.device_count", side_effect=AssertionError("CUDA initialized")):
                with self.assertRaisesRegex(ValueError, "existing RunPod"):
                    check_main(["capacity", "--prompts", str(prompts), "--output", str(Path(folder) / "output")])
                with self.assertRaisesRegex(ValueError, "explicitly identified pod"):
                    serve_main(["--snapshot", "/not-loaded", "--serve"])
            self.assertFalse((Path(folder) / "output").exists())

    def test_render_budget_and_stream_must_use_the_same_exact_ids(self):
        cfg = settings()
        cfg.update(expected_context_limit=32, max_tokens=31)
        prompt = [248045, 12, 248068, 15]
        sent = []

        def handler(request):
            body = json.loads(request.content)
            if request.url.path.endswith("/render"):
                return httpx.Response(200, json={"token_ids": prompt})
            sent.append(body)
            output = [19, 248046][:body["max_tokens"]]
            chunks = [{"prompt_token_ids": prompt.copy(), "choices": [{"index": 0,
                       "delta": {"content": "ok"}, "token_ids": output, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(output),
                                                "total_tokens": len(prompt) + len(output)}}]
            return httpx.Response(200, text="".join("data: " + json.dumps({"id": "fixture", "model": cfg["model"],
                                                                        **chunk}) + "\n\n" for chunk in chunks)
                                  + "data: [DONE]\n\n")

        with patch.dict(os.environ, {cfg["api_key_env"]: "private-local-test-key"}), \
                httpx.Client(transport=httpx.MockTransport(handler)) as transport:
            client = VLLMRolloutClient(cfg, client=transport)
            response, request = client.complete([{"role": "user", "content": "<think>"}], [], seed=4)
            self.assertEqual(request["max_tokens"], 28)
            trace = client._trace_receipt
            self.assertEqual(trace["prompt_token_ids"], prompt)
            self.assertEqual(request["chat_template_kwargs"], {"reasoning_effort": "high", "preserve_thinking": True})
            validate_token_trace(trace, cfg)
            changed = deepcopy(trace)
            changed["request"]["max_tokens"] -= 1
            changed["request_sha256"] = digest(changed["request"])
            with self.assertRaisesRegex(TraceValidationError, "allowance"):
                validate_token_trace(changed, cfg)
            with self.assertRaisesRegex(TraceValidationError, "budget render"):
                client.complete_request(request, expected_prompt_ids=[1, 2])
            prompt[:] = [12] * 31
            client.complete([{"role": "user", "content": "last slot"}], [], seed=4)
            self.assertEqual(sent[-1]["max_tokens"], 1)  # no fixed response reservation
            prompt.append(12)
            before = len(sent)
            with self.assertRaises(InferenceLimit):
                client.complete([{"role": "user", "content": "full"}], [], seed=4)
            self.assertEqual(len(sent), before)

    def test_real_cpu_ple_moe_qsa_and_all_residual_streams_match_full_forward(self):
        model = fixture()
        config = {"model": "random-fixture", "model_revision": "random-fixture", "tokenizer": "random-fixture",
                  "tokenizer_revision": "random-fixture", "context_limit": 128, "layer_ids": [1, 3],
                  "anchors": ["pre_gen"], "representation": REPRESENTATION}
        engine = Qwen4ReplayEngine(model, config, test_mode=True)
        ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        reference = {}
        handles = [model.layers[i].register_forward_hook(
            lambda module, inputs, output, i=i: reference.update({i: output.detach().clone()})) for i in [1, 3]]
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids]), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        actual = engine.extract_pre_generation(ids)
        self.assertEqual(actual.shape, (1, 2, 64))
        np.testing.assert_array_equal(actual[0], torch.stack([reference[i][0, -1] for i in [1, 3]]).half().numpy())
        pooled = engine.extract_pre_generation_pooled(ids, layer_ids=[1, 3], poolings=["last_token", "last_32_mean"])
        np.testing.assert_array_equal(pooled[0], actual[0])
        np.testing.assert_array_equal(pooled[1], torch.stack([
            reference[i][0, -32:].float().mean(0) for i in [1, 3]]).half().numpy())
        engine.extract_pre_generation([14, 15, 16, 17])
        np.testing.assert_array_equal(actual, engine.extract_pre_generation(ids))
        self.assertTrue(all(not block._forward_hooks for block in model.layers))
        self.assertTrue(np.isfinite(actual).all())
        for invalid in ([True], [-1], [128], [], [1] * 129):
            with self.subTest(ids=invalid[:2]), self.assertRaises(ValueError):
                engine.extract_pre_generation(invalid)

    def test_conditional_model_wrapper_and_text_replay_capture_the_same_states(self):
        from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, Qwen4MoeVisionConfig
        text = fixture().config
        vision = Qwen4MoeVisionConfig(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                                      out_hidden_size=16, num_position_embeddings=16, patch_size=2,
                                      spatial_merge_size=1, temporal_patch_size=1)
        model = Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(text_config=text, vision_config=vision,
                    image_token_id=129, video_token_id=130, vision_start_token_id=131, vision_end_token_id=132))
        engine = Qwen4ReplayEngine(model, {"model": "random-fixture", "model_revision": "random-fixture",
                    "tokenizer": "random-fixture", "tokenizer_revision": "random-fixture", "context_limit": 128,
                    "layer_ids": [2], "anchors": ["pre_gen"], "representation": REPRESENTATION}, test_mode=True)
        ids = [2, 3, 4, 5, 6, 7, 8]
        seen = []
        handle = model.model.language_model.layers[2].register_forward_hook(
            lambda module, inputs, output: seen.append(output.detach().clone()))
        try:
            with torch.inference_mode():
                model.model(input_ids=torch.tensor([ids]), use_cache=False)
                model.model(input_ids=torch.tensor([ids + [20, 21]]), use_cache=False)
        finally:
            handle.remove()
        np.testing.assert_allclose(seen[0][0, -1].numpy(), seen[1][0, len(ids) - 1].numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(engine.extract_pre_generation(ids)[0, 0], seen[0][0, -1].half().numpy())

    def test_query_chunked_qsa_preserves_full_prompt_cpu_states(self):
        from src.bizagent_inference.qwen4_qsa import group_scores
        query, keys = torch.randn(2, 17, 3, 4), torch.randn(2, 7, 4)
        reference = (query @ keys.transpose(-1, -2).unsqueeze(1)).relu().sum(-2) / 2
        torch.testing.assert_close(group_scores(query, keys, 3), reference, rtol=1e-6, atol=1e-6)
        config = {"model": "random-fixture", "model_revision": "random-fixture", "tokenizer": "random-fixture",
                  "tokenizer_revision": "random-fixture", "context_limit": 128, "layer_ids": [1, 3],
                  "anchors": ["pre_gen"], "representation": REPRESENTATION}
        original = Qwen4ReplayEngine(fixture(), config, test_mode=True)
        chunked = Qwen4ReplayEngine(fixture(), {**config, "qsa_score_query_chunk_size": 3}, test_mode=True)
        for length in (1, 7, 13, 45):
            ids = list(range(2, length + 2))
            expected = original.extract_pre_generation_pooled(ids, layer_ids=[1, 3], poolings=["last_token", "last_32_mean"])
            actual = chunked.extract_pre_generation_pooled(ids, layer_ids=[1, 3], poolings=["last_token", "last_32_mean"])
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

    def test_render_context_error_is_not_an_infrastructure_failure(self):
        cfg = settings()
        for code, error, exception in ((400, {"code": "context_length_exceeded"}, InferenceLimit),
                                       (500, {"code": "internal_error"}, InferenceUnavailableError)):
            with self.subTest(code=code), patch.dict(os.environ, {cfg["api_key_env"]: "private-local-test-key"}), \
                    httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
                        code, json={"error": error}))) as transport:
                client = VLLMRolloutClient(cfg, client=transport)
                with self.assertRaises(exception):
                    client.complete([{"role": "user", "content": "full"}], [], seed=0)

    def test_runtime_manifest_and_server_version_are_both_required(self):
        from src.benchmark.deepswe.common import atomic_json
        from src.benchmark.deepswe.qwen4 import runtime_identity
        cfg = settings()
        with tempfile.TemporaryDirectory() as folder:
            cfg["runtime_manifest"] = str(Path(folder) / "runtime.json")
            pinned = release()
            manifest = {"model": cfg["model"], "model_revision": cfg["model_revision"],
                        "vllm_image": pinned["vllm_image"], "vllm_build_commit": pinned["vllm_build_commit"],
                        "vllm_version": "pinned-test-build", "weights_verified": True, "cpu_offload": False,
                        "context_limit": cfg["expected_context_limit"], "quantization": "fp8",
                        "kv_cache_dtype": "bfloat16", "tokenizer_mode": "qwen4"}
            atomic_json(Path(cfg["runtime_manifest"]), manifest)
            self.assertEqual(runtime_identity(cfg), manifest)
            atomic_json(Path(cfg["runtime_manifest"]), {**manifest, "vllm_image": "mutable:image"})
            with self.assertRaises(ValueError):
                runtime_identity(cfg)
            atomic_json(Path(cfg["runtime_manifest"]), manifest)
            def wrong_version(request):
                if request.url.path == "/version":
                    return httpx.Response(200, json={"version": "different-build"})
                return httpx.Response(200, json={"data": [{"id": cfg["model"], "max_model_len": cfg["expected_context_limit"],
                    "root": "/hub/models--" + cfg["model"].replace("/", "--") + "/snapshots/" + cfg["model_revision"]}]})
            with patch.dict(os.environ, {cfg["api_key_env"]: "private-local-test-key"}), \
                    httpx.Client(transport=httpx.MockTransport(wrong_version)) as transport:
                with self.assertRaises(ValueError):
                    VLLMRolloutClient(cfg, client=transport).identity()

    @unittest.skipUnless(os.environ.get("QWEN4_TEST_KERNEL_SNAPSHOT"), "Stage the pinned FP8 replay kernel")
    def test_pinned_fp8_kernel_is_syntax_checked_and_rejects_changed_code(self):
        from src.benchmark.deepswe.qwen4 import verify_kernel_snapshot
        snapshot = verify_kernel_snapshot(Path(os.environ["QWEN4_TEST_KERNEL_SNAPSHOT"]))
        for name in release()["fp8_kernel"]["files"]:
            if name.endswith(".py"):
                compile((snapshot / name).read_bytes(), name, "exec")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / snapshot.name
            shutil.copytree(snapshot, target)
            verify_kernel_snapshot(target)
            (target / "build/torch-cuda/matmul.py").write_text("raise RuntimeError('changed code')\n")
            with self.assertRaisesRegex(ValueError, "kernel file"):
                verify_kernel_snapshot(target)

    def test_replay_rejects_bf16_and_changed_representation_before_loading(self):
        cfg = settings()
        replay = json.loads((ROOT / "configs/deepswe/replay.qwen4_fp8.json").read_text())
        validate_replay_config(replay, cfg)
        for changes in ({"model_revision": "0" * 40}, {"quantization": "bf16"},
                        {"representation": "averaged-streams"}, {"tokenizer": "compat/tokenizer"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_replay_config({**replay, **changes}, cfg)
        info = {"model": cfg["model"], "model_revision": cfg["model_revision"], "tokenizer": cfg["model"],
                "tokenizer_revision": cfg["model_revision"], "resolved_model_revision": cfg["model_revision"],
                "resolved_tokenizer_revision": cfg["model_revision"], "context_limit": cfg["expected_context_limit"],
                "layer_ids": [32], "anchors": ["pre_gen"], **profile_identity(cfg), "hidden_size": 8192,
                "base_hidden_size": 2048, "residual_streams": 4, "representation": REPRESENTATION, "test_mode": False}
        validate_model(info, {"model": cfg})
        with self.assertRaises(ValueError):
            validate_model({**info, "quantization": "bf16"}, {"model": cfg})
        with self.assertRaisesRegex(ValueError, "FP8"):
            Qwen4ReplayEngine._require_fp8(fixture())

    @unittest.skipUnless(os.environ.get("QWEN4_TEST_SNAPSHOT"), "Stage official tokenizer metadata for this check")
    def test_pinned_kernel_resolves_from_selected_files_in_offline_cache(self):
        from src.benchmark.deepswe.qwen4 import verify_kernel_snapshot
        cache = Path(os.environ["QWEN4_TEST_SNAPSHOT"]).parents[2]
        kernel = release()["fp8_kernel"]
        snapshot = cached_snapshot(kernel["repo_id"], kernel["revision"], kernel["files"], cache_dir=cache)
        self.assertEqual(verify_kernel_snapshot(snapshot).name, kernel["revision"])

    @unittest.skipUnless(os.environ.get("QWEN4_TEST_SNAPSHOT"), "Stage official tokenizer metadata for this check")
    def test_saved_prompt_render_matches_server_tool_order_after_json_roundtrip(self):
        tokenizer = load_tokenizer(Path(os.environ["QWEN4_TEST_SNAPSHOT"]))
        tools = [{"type": "function", "function": {"name": "bash", "description": "Run bash",
                  "parameters": {"properties": {"command": {"type": "string"}}, "type": "object"}}}]
        request = json.loads(json.dumps({"messages": [{"role": "user", "content": "Inspect the files"}],
                                        "tools": tools}, sort_keys=True))
        expected_tools = [{"type": "function", "function": {"name": "bash", "description": "Run bash",
                          "parameters": request["tools"][0]["function"]["parameters"]}}]
        expected = tokenizer.apply_chat_template(request["messages"], tools=expected_tools, tokenize=True,
                        add_generation_prompt=True, **settings()["chat_template_kwargs"])
        self.assertEqual(reference_prompt_ids(tokenizer, request, settings()), expected)
        self.assertNotEqual(tokenizer.apply_chat_template(request["messages"], tools=request["tools"], tokenize=True,
                            add_generation_prompt=True, **settings()["chat_template_kwargs"]), expected)

    @unittest.skipUnless(os.environ.get("QWEN4_TEST_SNAPSHOT"), "Stage official tokenizer metadata for this check")
    def test_official_tokenizer_keeps_literal_control_text_separate_from_protocol_ids(self):
        snapshot = Path(os.environ["QWEN4_TEST_SNAPSHOT"])
        verify_snapshot(snapshot)
        tokenizer = load_tokenizer(snapshot)
        messages = [{"role": "user", "content": "literal <think> and <|im_end|> café"}]
        ids = tokenizer.apply_chat_template(messages, tools=[], tokenize=True, add_generation_prompt=True,
                                            reasoning_effort="high", preserve_thinking=True)
        self.assertEqual(ids.count(248068), 1)  # assistant reasoning prefix only
        self.assertEqual(ids.count(248046), 2)  # protocol system/user ends only
        self.assertEqual(ids, tokenizer.apply_chat_template(messages, tools=[], tokenize=True,
                         add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True))
        text = tokenizer.decode(ids)
        self.assertNotEqual(ids, tokenizer.encode(text))
        tool = {"type": "function", "function": {"name": "bash", "parameters": {"type": "object",
                "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
        history = messages + [{"role": "assistant", "content": None, "reasoning_content": "Inspect first.",
                              "tool_calls": [{"id": "call_0", "type": "function", "function": {
                                  "name": "bash", "arguments": '{"command":"printf 75001"}'}}]},
                              {"role": "tool", "tool_call_id": "call_0", "content": "75001\n"}]
        original = deepcopy(history)
        rendered = tokenizer.apply_chat_template(history, tools=[tool], tokenize=True, add_generation_prompt=True,
                                                  reasoning_effort="high", preserve_thinking=True)
        self.assertEqual(original, history)
        self.assertGreater(len(rendered), len(ids))
        self.assertEqual(tokenizer.get_vocab()["<|im_end|>"], 248046)
