"""Prepare/check saved Qwen4 prompts locally, then explicitly test one-H200 capacity."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.smoke_deepswe_vllm import boundary_prompt, check_tool_response, force_length
from src.benchmark.deepswe.common import atomic_json, digest, file_digest
from src.benchmark.deepswe.inference import validate_settings
from src.benchmark.deepswe.qwen4 import (ROOT, load_replay_engine, load_tokenizer, profile_identity,
                                       validate_replay_config)
from src.benchmark.deepswe.vllm import VLLMRolloutClient, validate_token_trace

STAGES = (131072, 262144, 524288, 1048576)


def reference_prompt_ids(tokenizer, request, settings):
    # The pinned vLLM request models serialize tool fields in declaration order.
    # The official tokenizer preserves that order in the JSON tool preamble.
    tools = [{"type": tool["type"], "function": {
        key: tool["function"][key] for key in ("name", "description", "parameters", "strict", "defer_loading")
        if key in tool["function"]}} for tool in request["tools"]]
    return tokenizer.apply_chat_template(request["messages"], tools=tools, tokenize=True,
                                         add_generation_prompt=True, **settings["chat_template_kwargs"])


def prepare(inputs, snapshot, settings):
    tokenizer = load_tokenizer(snapshot)
    selected = []
    for item in json.loads(Path(inputs).read_text()):
        original = item["request"]
        request = VLLMRolloutClient.chat_request(SimpleNamespace(settings=settings), original["messages"],
                                               original.get("tools", []), seed=original.get("seed", 0))
        # Match the canonical JSON file before computing IDs, including nested
        # schema properties whose insertion order survives server parsing.
        request = json.loads(json.dumps(request, sort_keys=True))
        ids = reference_prompt_ids(tokenizer, request, settings)
        selected.append({"saved_turn": item["saved_turn"], "request": request, "prompt_token_ids": ids,
                         "prompt_token_ids_sha256": digest(ids)})
    return {"model": settings["model"], "model_revision": settings["model_revision"],
            "profile": profile_identity(settings), "source_inputs_sha256": file_digest(Path(inputs)),
            "kind": "saved-structured-prompts-rendered-for-qwen4-not-collected-rollouts", "prompts": selected}


def validate_prepared(prepared, settings):
    if (prepared["model"] != settings["model"] or prepared["model_revision"] != settings["model_revision"]
            or prepared["profile"] != profile_identity(settings) or not prepared["prompts"]):
        raise ValueError("Saved prompts do not match the pinned Qwen4 generation profile")
    for item in prepared["prompts"]:
        ids = item["prompt_token_ids"]
        if (not isinstance(ids, list) or not ids or len(ids) >= settings["expected_context_limit"]
                or any(type(token) is not int or not 0 <= token < 248320 for token in ids)
                or digest(ids) != item["prompt_token_ids_sha256"]):
            raise ValueError("Invalid saved Qwen4 prompt IDs")


def local_check(prepared, snapshot, settings):
    tokenizer = load_tokenizer(snapshot)
    validate_prepared(prepared, settings)

    def render(_client, request):
        return reference_prompt_ids(tokenizer, request, settings)

    lengths = {}
    for item in prepared["prompts"]:
        actual = render(None, item["request"])
        if actual != item["prompt_token_ids"] or digest(actual) != item["prompt_token_ids_sha256"]:
            raise ValueError("Saved Qwen4 token IDs changed")
        lengths[str(item["saved_turn"])] = len(actual)
    # Render every proposed capacity boundary on CPU. This exercises the real
    # Python tokenizer through 1M tokens, without loading model weights.
    item = prepared["prompts"][0]
    with patch("scripts.smoke_deepswe_vllm.render", side_effect=render):
        boundaries = {str(stage): len(boundary_prompt(None, item["request"], stage - 256,
                                                     len(item["prompt_token_ids"]))[1])
                      for stage in STAGES if stage <= settings["expected_context_limit"]}
    return {"status": "passed_local_token_checks", "prompt_tokens": lengths,
            "boundary_prompt_tokens": boundaries, "gpu_capacity": "pending", "weights_loaded": False}


def replay_inputs(prepared, settings, receipts):
    """Verify actual serving receipts before loading any replay weights."""
    report = json.loads((receipts / "capacity.json").read_text())
    expected = {"model": settings["model"], "model_revision": settings["model_revision"],
                "context_limit": settings["expected_context_limit"], **profile_identity(settings)}
    if any(report["model_identity"].get(key) != value for key, value in expected.items()):
        raise ValueError("Capacity receipts do not match the Qwen4 FP8 checkpoint")
    result = []
    for item in prepared["prompts"]:
        name = f"saved-turn-{item['saved_turn']}"
        file = receipts / f"{name}.json"
        if file_digest(file) != report["requests"][name]["receipt_sha256"]:
            raise ValueError("Capacity receipt changed")
        trace = json.loads(file.read_text())
        validate_token_trace(trace, {**settings, "max_tokens": trace["request"]["max_tokens"],
                                     "completion_budget": "diagnostic_fixed"})
        if trace["prompt_token_ids"] != item["prompt_token_ids"]:
            raise ValueError("Capacity receipt IDs differ from the saved checkpoint")
        result.append({"saved_turn": item["saved_turn"], "prompt_token_ids": trace["prompt_token_ids"],
                       "source_receipt_sha256": file_digest(file)})
    return result


def capacity(prepared, settings, output, native_python):
    client = VLLMRolloutClient(settings)
    report = {"status": "running", "model_identity": client.identity(), "requests": {}}
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP="True", MSWEA_SILENT_STARTUP="1",
                      MSWEA_GLOBAL_CONFIG_DIR=str(output / "mini-config"))

    def sample(name, request, ids):
        started = time.monotonic()
        trace = client.complete_request(request, diagnostic=True, expected_prompt_ids=ids)
        if trace["completion_tokens"] != request["max_tokens"]:
            raise ValueError("Capacity decode did not exercise its complete requested tail")
        atomic_json(output / f"{name}.json", trace)
        report["requests"][name] = {"prompt_tokens": len(ids), "completion_tokens": trace["completion_tokens"],
                                     "seconds": time.monotonic() - started,
                                     "receipt_sha256": file_digest(output / f"{name}.json")}
        atomic_json(output / "capacity.json", report)

    try:
        for item in prepared["prompts"]:
            if client.render(item["request"]) != item["prompt_token_ids"]:
                raise ValueError("vLLM did not use the official saved Qwen4 token IDs")
            sample(f"saved-turn-{item['saved_turn']}", force_length(item["request"], 128), item["prompt_token_ids"])
        first = prepared["prompts"][0]
        tool_request = {**first["request"], "max_tokens": min(16384, settings["expected_context_limit"] -
                                                            len(first["prompt_token_ids"]))}
        tool = client.complete_request(tool_request, diagnostic=True, expected_prompt_ids=first["prompt_token_ids"])
        if tool["response"]["choices"][0]["finish_reason"] == "length":
            raise ValueError("Tool diagnostic hit its output allowance; no task label was produced")
        next_ids = check_tool_response(client, tool_request, tool["response"], native_python)
        report["native_tool_roundtrip_sha256"] = digest(next_ids)
        atomic_json(output / "native-tool.json", tool)
        for stage in STAGES:
            if stage > settings["expected_context_limit"]:
                continue
            request, ids = boundary_prompt(client, first["request"], stage - 256, len(first["prompt_token_ids"]))
            sample(f"context-{stage}", force_length(request, 256), ids)
        stop_request = deepcopy(first["request"])
        stop_request.pop("tools", None)
        stop_request.pop("tool_choice", None)
        ids = client.render(stop_request)
        for stop in settings["stop_token_ids"]:
            trace = client.complete_request({**stop_request, "max_tokens": 8, "allowed_token_ids": [stop]},
                                            diagnostic=True, expected_prompt_ids=ids)
            if trace["completion_token_ids"] != [stop] or trace["response"]["choices"][0]["finish_reason"] != "stop":
                raise ValueError(f"Qwen4 stop token {stop} did not terminate generation")
            atomic_json(output / f"stop-{stop}.json", trace)
        report["status"] = "passed_serving_capacity_replay_pending"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        client.close()
        atomic_json(output / "capacity.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "local", "capacity", "replay"))
    parser.add_argument("--collection_config", type=Path,
                        default=ROOT / "configs/deepswe/collection.experiment.qwen4_fp8.vllm.json")
    parser.add_argument("--inputs", type=Path, help="Original saved structured prompts, for prepare")
    parser.add_argument("--prompts", type=Path, help="Prepared Qwen4 prompt file")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay_config", type=Path, default=ROOT / "configs/deepswe/replay.qwen4_fp8.json")
    parser.add_argument("--receipts", type=Path, help="Capacity output directory, required for GPU replay")
    parser.add_argument("--native_python", type=Path, help="Pinned Mini/Pier interpreter for the inert tool roundtrip")
    parser.add_argument("--expected_runpod_pod_id")
    args = parser.parse_args(argv)
    settings = validate_settings(json.loads(args.collection_config.read_text())["model"])
    if args.mode == "prepare":
        if args.inputs is None or args.snapshot is None or args.output is None:
            parser.error("prepare requires --inputs, --snapshot and --output")
        if args.output.exists():
            raise FileExistsError(args.output)
        atomic_json(args.output, prepare(args.inputs, args.snapshot, settings))
        return 0
    if args.prompts is None:
        parser.error("Choose --prompts")
    prepared = json.loads(args.prompts.read_text())
    validate_prepared(prepared, settings)
    if args.mode == "local":
        if args.snapshot is None:
            parser.error("local requires --snapshot")
        result = local_check(prepared, args.snapshot, settings)
    else:
        if not args.expected_runpod_pod_id or os.environ.get("RUNPOD_POD_ID") != args.expected_runpod_pod_id:
            raise ValueError("GPU diagnostics require the explicitly identified existing RunPod")
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
        if len(gpu) != 1 or "H200" not in gpu[0] or args.output is None:
            raise ValueError("GPU diagnostics require one visible H200 and a fresh --output")
        if args.mode == "capacity":
            if args.native_python is None:
                parser.error("capacity requires --native_python for the inert native tool roundtrip")
            result = capacity(prepared, settings, args.output, args.native_python)
        else:
            if args.receipts is None:
                parser.error("replay requires the actual --receipts from the capacity run")
            verified = replay_inputs(prepared, settings, args.receipts)
            config = json.loads(args.replay_config.read_text())
            validate_replay_config(config, settings)
            config["expected_runpod_pod_id"] = args.expected_runpod_pod_id
            engine = load_replay_engine(config, args.output)
            args.output.mkdir(parents=True, exist_ok=False)
            import numpy as np
            result = {"status": "passed_saved_prompt_replay", "extractor": engine.model_info, "features": {}}
            for item in verified:
                features = engine.extract_pre_generation(item["prompt_token_ids"])
                name = f"turn-{item['saved_turn']}.npy"
                np.save(args.output / name, features)
                result["features"][name] = {"shape": list(features.shape), "sha256": file_digest(args.output / name),
                                            "source_receipt_sha256": item["source_receipt_sha256"]}
    if args.output is not None and args.mode != "capacity":
        atomic_json(args.output / "report.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
