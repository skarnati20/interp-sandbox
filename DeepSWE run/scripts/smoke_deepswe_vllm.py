"""Run a saved-prompt vLLM and exact-token replay smoke on one staged GPU host."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark.deepswe.common import atomic_json, digest, file_digest
from src.benchmark.deepswe.inference import InferenceLimit, validate_settings
from src.benchmark.deepswe.vllm import VLLMRolloutClient

STOPS = [248046, 248044]
# PyPI vllm-0.23.0-2-cp38-abi3-manylinux_2_28_x86_64.whl.
VLLM_WHEEL = "872aeb7c36a1ea942216af067ce870ffdf960804e829367e1b4eb36d4831c03c"
ROOT = Path(__file__).resolve().parent.parent


def load_inputs(path, settings):
    saved = {item["saved_turn"]: item for item in json.loads(path.read_text())}
    selected = [saved[turn] for turn in (1, 20)]
    if settings["vllm_version"] != "0.23.0" or settings.get("stop_token_ids") != STOPS:
        raise ValueError("Smoke requires the pinned vLLM release and both Qwen stop IDs")
    for item in selected:
        request, ids = item["request"], item["prompt_token_ids"]
        if (request["model"] != settings["model"] or not ids
                or not all(type(token) is int and token >= 0 for token in ids)
                or len(ids) + settings["max_tokens"] >= settings["expected_context_limit"]):
            raise ValueError("Saved prompt does not match the smoke model and context budget")
    return selected


def fingerprint_runtime(python):
    code = """import importlib.metadata as m, json, platform, torch
d = m.distribution('vllm')
print(json.dumps(dict(version=d.version, direct_url=json.loads(d.read_text('direct_url.json') or '{}'),
                      cuda=torch.version.cuda, architecture=platform.machine(), python=platform.python_version(),
                      packages=sorted((p.metadata['Name'], p.version) for p in m.distributions()))))
"""
    runtime = json.loads(subprocess.check_output([python, "-c", code], text=True, timeout=60))
    archive = runtime.pop("direct_url").get("archive_info", {})
    wheel_hash = archive.get("hashes", {}).get("sha256", archive.get("hash", "").removeprefix("sha256="))
    if runtime["version"] != "0.23.0" or runtime["architecture"] != "x86_64" or wheel_hash != VLLM_WHEEL:
        raise ValueError("Install the hash-pinned Linux x86-64 vLLM wheel into the separate smoke interpreter")
    runtime["wheel_sha256"] = VLLM_WHEEL
    return runtime


def fingerprint_snapshot(snapshot, settings):
    expected = ("models--" + settings["model"].replace("/", "--"), "snapshots", settings["model_revision"])
    if snapshot.parts[-3:] != expected:
        raise ValueError("Use the pinned Hugging Face snapshot path")
    weights = {}
    for path in snapshot.glob("*.safetensors"):
        if not path.is_symlink():
            raise ValueError("Use the staged Hugging Face cache with content-addressed weight blobs")
        blob = Path(os.path.abspath(path.parent / path.readlink()))
        physical = path.resolve(strict=True)
        cache = snapshot.parents[2]
        if (blob.parent != snapshot.parents[1] / "blobs" or not re.fullmatch(r"[0-9a-f]{64}", blob.name)
                or not physical.is_relative_to(cache.resolve()) or file_digest(physical) != blob.name):
            raise ValueError("Cached checkpoint shard differs from its Hugging Face content hash")
        weights[path.name] = blob.name
    if not weights:
        raise ValueError("The snapshot has no staged weights")
    return {"metadata_sha256": {path.name: file_digest(path) for path in sorted(snapshot.iterdir())
                                if path.suffix in (".json", ".jinja") and path.is_file()},
            "weight_blobs": weights}


def checked_prompt(ids, context, output):
    if len(ids) + output > context:
        raise InferenceLimit("context_limit", "Rendered prompt exceeds the reserved output budget")
    return ids


def render(client, request):
    # A small render budget keeps the over-cap diagnostic out of generation.
    result = client.client.post(client.settings["base_url"] + "/chat/completions/render",
                                json={**request, "max_tokens": 1, "min_tokens": 0}, headers=client._api_headers)
    if result.is_error:
        raise ValueError(f"vLLM render returned {result.status_code}: {result.text[:1000]}")
    ids = result.json()["token_ids"]
    if not isinstance(ids, list) or not ids or not all(type(token) is int and token >= 0 for token in ids):
        raise ValueError("vLLM renderer did not return exact input token IDs")
    return ids


def boundary_prompt(client, request, target, original_length):
    padded = deepcopy(request)
    message = padded["messages"][-1]
    original = message["content"]
    if not isinstance(original, str):
        raise ValueError("Boundary padding requires a saved text message")
    count = target - original_length
    for _ in range(8):
        message["content"] = original + "\nSmoke padding:" + " x" * count
        ids = render(client, padded)
        if len(ids) == target:
            return padded, ids
        count += target - len(ids)
        if count < 0:
            break
    raise ValueError("Could not render the exact boundary diagnostic")


def native_tool_roundtrip(model_name, messages, response):
    import litellm
    from minisweagent.models.litellm_model import LitellmModel

    model = LitellmModel(model_name=model_name)
    actions = model._parse_actions(litellm.ModelResponse(**response))
    assistant = response["choices"][0]["message"]
    observations = model.format_observation_messages(
        {**assistant, "extra": {"actions": actions}},
        [{"output": "Inert smoke test result", "returncode": 0, "exception_info": None} for _ in actions])
    expected = [call["id"] for call in assistant["tool_calls"]]
    if (not expected or [item.get("tool_call_id") for item in observations] != expected
            or any(not call_id for call_id in expected)):
        raise ValueError("Native Mini could not round-trip the tool call IDs")
    return model._prepare_messages_for_api([*messages, assistant, *observations])


def check_tool_response(client, request, response, native_python):
    code = """import json, sys
from scripts.smoke_deepswe_vllm import native_tool_roundtrip
print(json.dumps(native_tool_roundtrip(**json.load(sys.stdin))))
"""
    payload = {"model_name": client.settings["model"], "messages": request["messages"], "response": response}
    messages = json.loads(subprocess.check_output([native_python, "-c", code], cwd=ROOT, text=True, timeout=60,
                                                  input=json.dumps(payload)))
    return render(client, {**request, "messages": messages})


def force_length(request, count):
    return {**request, "max_tokens": count, "min_tokens": count, "ignore_eos": True}


def stream_saved(client, selected, output, report, save, native_python):
    records = {}

    def sample(name, request, ids, expected_count=None, *, stop=None):
        started = time.monotonic()
        trace = client.complete_request(request, diagnostic=True)
        elapsed = time.monotonic() - started
        attempt = client.attempts[-1]
        choice = attempt["terminal_choice"]
        file = output / f"{name}.json"
        handoff = time.monotonic()
        atomic_json(file, {**trace, "terminal_choice": choice})
        write_seconds = time.monotonic() - handoff
        prompt_details = trace["response"]["usage"].get("prompt_tokens_details") or {}
        result = {"seconds": elapsed, "first_token_seconds": attempt["first_token_seconds"],
                  "prompt_tokens": len(ids), "completion_tokens": trace["completion_tokens"],
                  "cached_tokens": prompt_details.get("cached_tokens", 0), "receipt_write_seconds": write_seconds,
                  "finish_reason": choice["finish_reason"], "stop_reason": choice.get("stop_reason"),
                  "last_token_id": trace["completion_token_ids"][-1], "receipt_sha256": file_digest(file)}
        report["requests"][name] = result
        save()
        if trace["prompt_token_ids"] != ids or expected_count is not None and trace["completion_tokens"] != expected_count:
            raise ValueError(f"{name} token IDs or completion count differ")
        if stop is not None and (trace["completion_token_ids"] != [stop] or choice["finish_reason"] != "stop"
                                 or choice.get("stop_reason") not in (None, stop)):
            raise ValueError(f"vLLM did not stop on token {stop}")
        return trace, result

    requests = [client.chat_request(item["request"]["messages"], item["request"]["tools"],
                                    seed=item["request"]["seed"]) for item in selected]
    context = client.settings["expected_context_limit"]
    output_cap = client.settings["max_tokens"]
    for item, request in zip(selected, requests):
        exact = checked_prompt(render(client, request), context, output_cap)
        if exact != item["prompt_token_ids"]:
            raise ValueError(f"vLLM render differs from saved turn {item['saved_turn']}")
    for name, request, item in zip(("short", "history"), requests, selected):
        fixed = force_length(request, 128)
        _, records[name] = sample(name, fixed, item["prompt_token_ids"], 128)
    _, records["history_repeat"] = sample("history_repeat", force_length(requests[1], 128),
                                           selected[1]["prompt_token_ids"], 128)
    if records["history_repeat"]["cached_tokens"] <= records["history"]["cached_tokens"]:
        raise ValueError("Exact history repeat did not increase cached prompt tokens")
    # Tool parsing uses a natural completion with the normal serving policy.
    tool_request = {**requests[1], "max_tokens": 512}
    trace, _ = sample("tool", tool_request, selected[1]["prompt_token_ids"])
    next_ids = check_tool_response(client, tool_request, trace["response"], native_python)
    report["tool_roundtrip_prompt_sha256"] = digest(next_ids)
    stop_request = client.chat_request(requests[0]["messages"], [], seed=requests[0]["seed"])
    stop_request.pop("tools")
    stop_prompt = render(client, stop_request)
    for token in STOPS:
        sample(f"stop-{token}", {**stop_request, "max_tokens": 8, "allowed_token_ids": [token]},
               stop_prompt, expected_count=1, stop=token)

    target = context - output_cap
    boundary, ids = boundary_prompt(client, requests[1], target, len(selected[1]["prompt_token_ids"]))
    _, too_long = boundary_prompt(client, requests[1], target + 1, len(selected[1]["prompt_token_ids"]))
    try:
        checked_prompt(too_long, context, output_cap)
    except InferenceLimit:
        report["over_budget_render_rejected"] = len(too_long)
    else:
        raise ValueError("Over-budget rendered prompt was accepted")
    sample("boundary", force_length(boundary, output_cap), checked_prompt(ids, context, output_cap), output_cap)


def compare_replay(selected, config, output, report, save):
    import numpy as np
    import torch
    from src.bizagent_inference import InferenceEngine

    started = time.monotonic()
    engine = InferenceEngine.from_config({**config, "layer_ids": [32], "anchors": ["pre_gen"]}, output / "hf-traces")
    report["transformers_start_seconds"] = time.monotonic() - started
    original_generate = engine.model.generate

    def fixed_generate(**kwargs):
        return original_generate(**kwargs, min_new_tokens=kwargs["max_new_tokens"])

    engine.model.generate = fixed_generate
    try:
        for name, item in zip(("short", "history", "history_repeat"), (*selected, selected[1])):
            request = {**item["request"], "max_tokens": 128, "capture_activations": False}
            prepared = engine.prepare(request)
            if prepared.prompt_ids != item["prompt_token_ids"]:
                raise ValueError("Transformers rendered a different saved prompt")
            started = time.monotonic()
            _, manifest = engine.complete(prepared)
            if manifest["completion_tokens"] != 128:
                raise ValueError("Transformers did not produce the matched decode length")
            report["transformers_seconds"][name] = time.monotonic() - started
            save()
    finally:
        engine.model.generate = original_generate

    for name in ("short", "history", "boundary"):
        receipt = output / f"{name}.json"
        started = time.monotonic()
        trace = json.loads(receipt.read_bytes())
        read_seconds = time.monotonic() - started
        ids = trace["prompt_token_ids"]
        started = time.monotonic()
        features = engine.extract_pre_generation(ids)
        elapsed = time.monotonic() - started
        if features.shape != (1, 1, 5120) or features.dtype != np.float16 or not np.isfinite(features).all():
            raise ValueError("Replay did not return finite layer-32 pre_gen features")
        captured = {}

        def capture(_module, _args, result):
            state = result[0] if isinstance(result, tuple) else result
            captured["x"] = state[:, -1, :].detach().to("cpu", torch.float16).numpy()

        # A full model pass is independent of the replay engine's early exit.
        # The short input is enough for the hook check. Keep the large pass
        # limited to the production extractor for the boundary capacity probe.
        if name == "short":
            handle = engine.blocks[32].register_forward_hook(capture)
            try:
                tokens = torch.tensor([ids], dtype=torch.long, device=engine.device)
                with torch.inference_mode():
                    engine.backbone(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False,
                                    output_hidden_states=False, return_dict=True)
            finally:
                handle.remove()
            np.testing.assert_allclose(features[0], captured["x"], rtol=1e-3, atol=1e-3)
        report["replay"][name] = {"seconds": elapsed, "receipt_read_seconds": read_seconds, "receipt_bytes": receipt.stat().st_size,
                                  "feature_shape": list(features.shape), "independent_hook_match": name == "short"}
        save()


def smoke(args, settings, selected, output, report, save):
    snapshot = Path(os.path.abspath(args.snapshot))
    replay_config = json.loads(args.service_config.read_text())
    model, revision = settings["model"], settings["model_revision"]
    expected_replay = {"model": model, "model_revision": revision, "tokenizer": model, "tokenizer_revision": revision,
                       "context_limit": settings["expected_context_limit"], "require_accelerated_kernels": True}
    if any(replay_config.get(key) != value for key, value in expected_replay.items()):
        raise ValueError("Smoke replay requires the matching optimized Transformers service configuration")
    report["replay_config_sha256"] = file_digest(args.service_config)
    report["runtime"] = fingerprint_runtime(args.vllm_python)
    report["snapshot"] = fingerprint_snapshot(snapshot, settings)
    report["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                             "--format=csv,noheader"], text=True, timeout=15).splitlines()
    if len(report["gpu"]) != 2:
        raise ValueError("Smoke requires two GPUs for the experiment's tensor-parallel configuration")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    settings["base_url"] = f"http://127.0.0.1:{args.port}/v1"
    os.environ[settings["api_key_env"]] = secrets.token_hex(32)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_CACHE=str(snapshot.parents[2]),
                      LITELLM_LOCAL_MODEL_COST_MAP="True", MSWEA_SILENT_STARTUP="1",
                      MSWEA_GLOBAL_CONFIG_DIR=str(output / "mini-config"))
    launch = [str(args.vllm_python), "-m", "vllm.entrypoints.openai.api_server", "--model", str(snapshot),
              "--served-model-name", settings["model"], "--host", "127.0.0.1", "--port", str(args.port),
              "--dtype", "bfloat16", "--tensor-parallel-size", "2", "--max-model-len", str(settings["expected_context_limit"]),
              "--generation-config", "vllm", "--enable-prefix-caching", "--enable-prompt-tokens-details",
              "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    report["launch"] = launch
    save()
    with (output / "vllm.log").open("xb") as log:
        started = time.monotonic()
        server = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                  env={**os.environ, "VLLM_API_KEY": os.environ[settings["api_key_env"]]})
        try:
            with httpx.Client(timeout=settings["timeout_seconds"], trust_env=False) as http:
                client = VLLMRolloutClient(settings, client=http)
                deadline = started + args.startup_seconds
                while time.monotonic() < deadline and server.poll() is None:
                    try:
                        if http.get(settings["base_url"].removesuffix("/v1") + "/health", timeout=2).is_success:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(2)
                else:
                    raise RuntimeError("Pinned vLLM server failed readiness; see vllm.log")
                report["vllm_start_seconds"] = time.monotonic() - started
                report["model_identity"] = client.identity()
                stream_saved(client, selected, output, report, save, args.native_python)
        finally:
            started = time.monotonic()
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(server.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    continue
                break
            report["vllm_stop_seconds"] = time.monotonic() - started
            save()
    compare_replay(selected, replay_config, output, report, save)
    names = ("short", "history", "history_repeat")
    vllm = sum(report["requests"][name]["seconds"] + report["requests"][name]["receipt_write_seconds"] for name in names)
    replay = sum(report["replay"][name]["seconds"] + report["replay"][name]["receipt_read_seconds"]
                 for name in ("short", "history"))
    transformers = sum(report["transformers_seconds"].values()) + sum(
        report["replay"][name]["seconds"] for name in ("short", "history"))
    report["timing"] = {"vllm_with_replay_and_local_handoff_seconds": vllm + replay,
                        "transformers_with_checkpoint_extraction_seconds": transformers,
                        "vllm_start_and_stop_seconds": report["vllm_start_seconds"] + report["vllm_stop_seconds"],
                        "net_speedup": transformers / (vllm + replay)}
    if report["timing"]["net_speedup"] < args.min_speedup:
        raise ValueError("Saved workload did not meet the required net speedup")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--collection_config", type=Path, default=ROOT / "configs/deepswe/collection.experiment.vllm.json")
    parser.add_argument("--validate_inputs", action="store_true")
    parser.add_argument("--vllm_python", type=Path)
    parser.add_argument("--native_python", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--service_config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=18002)
    parser.add_argument("--startup_seconds", type=int, default=600)
    parser.add_argument("--min_speedup", type=float, default=1.0)
    args = parser.parse_args(argv)
    settings = validate_settings(json.loads(args.collection_config.read_text())["model"])
    selected = load_inputs(args.inputs, settings)
    if args.validate_inputs:
        print(json.dumps({"status": "inputs_valid", "saved_turns": [item["saved_turn"] for item in selected],
                          "prompt_lengths": [len(item["prompt_token_ids"]) for item in selected]}))
        return 0
    if any(value is None for value in (args.vllm_python, args.native_python, args.snapshot, args.service_config, args.output)):
        parser.error("Smoke requires --vllm_python, --native_python, --snapshot, --service_config and --output")
    if not 0 < args.port < 65536 or args.startup_seconds < 1 or not (1 <= args.min_speedup < float("inf")):
        parser.error("Invalid smoke port, startup timeout or minimum net speedup")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "inputs_sha256": file_digest(args.inputs), "requests": {}, "replay": {},
              "tools_executed": False, "transformers_seconds": {}, "min_speedup": args.min_speedup}

    def save():
        atomic_json(args.output / "smoke_report.json", report)

    save()
    try:
        smoke(args, settings, selected, args.output, report, save)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        report["status"] = "passed"
        print(args.output / "smoke_report.json")
    finally:
        save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
