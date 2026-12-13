"""Serial capacity-only checks against an already authorized inference service.

These synthetic prompts exercise prefill, one generated token and exact
activation extraction. They are neither benchmark episodes nor decode-speed
or long-horizon validation.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal
import threading
import time

import numpy as np

from .common import atomic_json, digest, file_digest
from .inference import ActivationClient, validate_settings

STAGES = (32768, 65536, 131072, 258048, 262143)
CONTEXT_TOKENS = 262144
MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def implementation_identity():
    return {name: file_digest(Path(__file__).with_name(name)) for name in
            ("capacity.py", "capacity_prompts.py", "inference.py", "common.py")}


class CapacityValidationError(ValueError):
    pass


class CapacityCheckError(RuntimeError):
    def __init__(self, message, report):
        self.report = report
        super().__init__(message)


@contextmanager
def _deadline(seconds):
    """Bound headers, SSE keepalives, artifact fetches and local preparation."""
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("Capacity checks require the main thread for enforceable wall deadlines")
    previous = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    def interrupt(number, frame):
        # Raising first lets the HTTP context unwind while retaining TimeoutError;
        # cancelling first would convert it into a transport CancelledError.
        raise TimeoutError("Capacity check wall deadline exceeded")
    signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if previous_timer[0] > 0:
            remaining = previous_timer[0] - (time.monotonic() - started)
            if remaining > 0:
                signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def _settings(config, artifact_timeout_seconds):
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError("Capacity config must contain DeepSWE model endpoint settings")
    settings = deepcopy(config["model"])
    if settings.get("model") != MODEL or settings.get("model_revision") != REVISION:
        raise ValueError("Capacity checks require the pinned Qwen3.8-27B model")
    if settings.get("expected_context_limit") != CONTEXT_TOKENS:
        raise ValueError("Capacity checks require an explicit 262144-token service context")
    settings.update(max_tokens=1, temperature=0.0, artifact_timeout_seconds=artifact_timeout_seconds)
    return validate_settings(settings)


def _service(info):
    if (info.get("model") != MODEL or info.get("model_revision") != REVISION
            or info.get("tokenizer", MODEL) != MODEL or info.get("tokenizer_revision") != REVISION
            or info.get("context_limit") != CONTEXT_TOKENS or info.get("model_type") != "qwen3_5"
            or info.get("text_model_type") != "qwen3_5_text" or info.get("num_hidden_layers") != 64
            or info.get("hidden_size") != 5120 or info.get("layer_ids") != [32]
            or info.get("anchors") != ["pre_gen", "post_gen"]):
        raise CapacityValidationError("Capacity service model/tokenizer/native context/extractor configuration differs")


def _native_model(manifest):
    model = manifest.get("model_config", {})
    text = model.get("text_config", {})
    if (model.get("model_type") != "qwen3_5" or text.get("model_type") != "qwen3_5_text"
            or text.get("max_position_embeddings") != CONTEXT_TOKENS
            or text.get("num_hidden_layers") != 64 or text.get("hidden_size") != 5120):
        raise CapacityValidationError("Admitted trace does not prove native 262144-token Qwen text support")


def check_capacity(config, output_dir, *, stages=STAGES, stage_timeout_seconds=3600,
                   wall_clock_seconds=14400, artifact_timeout_seconds=180, cache_dir=None,
                   client=None, tokenizer=None):
    """Use a fresh output directory; stop at the first unsuccessful stage.

    ``client``/``tokenizer`` are dependency-injection hooks for offline tests.
    The production CLI always authenticates the configured service and loads
    tokenizer files from an already cached immutable snapshot only.
    """
    from .capacity_prompts import CAPACITY_TOOLS, build_capacity_messages, load_capacity_tokenizer, rendered_capacity_identity
    if (not isinstance(stages, (list, tuple)) or not stages or any(type(stage) is not int or stage not in STAGES for stage in stages)
            or list(stages) != sorted(set(stages))):
        raise ValueError("Capacity stages must be a nonempty ordered subset of the five declared prompt sizes")
    for value in (stage_timeout_seconds, wall_clock_seconds, artifact_timeout_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Capacity timeout budgets must be explicit positive finite seconds")
    settings = _settings(config, artifact_timeout_seconds)
    settings["timeout_seconds"] = min(settings["timeout_seconds"], stage_timeout_seconds, wall_clock_seconds)
    settings["artifact_timeout_seconds"] = min(artifact_timeout_seconds, stage_timeout_seconds, wall_clock_seconds)
    injected = client is not None or tokenizer is not None
    implementation = implementation_identity()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "purpose": "capacity_only", "benchmark_episode": False,
              "status": "running", "full_context_status": "not_validated", "service_context_tokens": CONTEXT_TOKENS,
              "validation_backend": "injected_cpu_fixture" if injected else "authenticated_runpod_service",
              "requested_prompt_stages": list(stages), "required_prompt_stages": list(STAGES), "reserved_completion_tokens": 1,
              "decode_4096_tokens_status": "not_validated", "benchmark_horizon_status": "not_validated",
              "interpretation": "synthetic prefill + one generated token + exact layer32 pre/post extraction only",
              "timeouts_seconds": {"stage": stage_timeout_seconds, "overall": wall_clock_seconds,
                                   "http": settings["timeout_seconds"], "artifact": settings["artifact_timeout_seconds"]},
              "model_settings_sha256": digest(settings),
              "server_phase_memory_telemetry": {"status": "unavailable", "reason": "Separate GPU wrapper metrics are not exposed by the inference API"},
              "implementation_sha256": implementation,
              "stages": []}
    owned, primary = client is None, None
    active = client
    def save():
        if active is not None:
            atomic_json(output / "provider_attempts.json", active.attempts)
        report["files"] = {path.relative_to(output).as_posix(): file_digest(path)
                           for path in sorted(output.rglob("*")) if path.is_file() and path.name not in {"capacity_report.json", "capacity_report.json.tmp"}}
        atomic_json(output / "capacity_report.json", report)
    def save_preserving(error):
        try:
            save()
        except BaseException as failure:
            if error is None:
                raise
            error.add_note(f"Capacity diagnostics could not be saved: {type(failure).__name__}")
    def safe_error(error):
        message = f"{type(error).__name__}: {error}"
        for key in ("api_key_env", "artifact_key_env"):
            value = os.environ.get(settings[key], "")
            if value:
                message = message.replace(value, "<redacted>")
        return message
    def verify_implementation():
        if implementation_identity() != implementation:
            raise CapacityValidationError("Capacity implementation changed during validation")
    save()
    started = time.monotonic()
    try:
        active = active or ActivationClient(settings)
        with _deadline(wall_clock_seconds):
            info = active.identity()
            _service(info)
            report["model_identity_sha256"] = digest(info)
            atomic_json(output / "model-info.json", info)
            tokenizer = tokenizer or load_capacity_tokenizer(info, cache_dir=cache_dir)
            for target in stages:
                stage = {"requested_prompt_tokens": target, "requested_total_tokens": target + 1, "status": "running",
                         "trace_status": "unavailable", "trace_interpretation": "No trace has been retrieved and verified through the API"}
                report["stages"].append(stage)
                folder = output / "stages" / f"prompt_{target:06d}"
                folder.mkdir(parents=True)
                stage_started = time.monotonic()
                stage_error = None
                try:
                    remaining = wall_clock_seconds - (stage_started - started)
                    if remaining <= 0:
                        raise TimeoutError("Capacity check overall wall deadline exceeded")
                    with _deadline(min(stage_timeout_seconds, remaining)):
                        verify_implementation()
                        if active.identity() != info:
                            raise CapacityValidationError("Capacity service identity changed before stage")
                        messages = build_capacity_messages(tokenizer, info, target, tools=CAPACITY_TOOLS)
                        planned = rendered_capacity_identity(tokenizer, info, messages, tools=CAPACITY_TOOLS)
                        ids = planned.get("prompt_token_ids")
                        if (not isinstance(ids, list) or len(ids) != target or any(type(token) is not int or token < 0 for token in ids)
                                or planned.get("prompt_tokens") != target or planned.get("prompt_token_ids_sha256") != digest(ids)):
                            raise CapacityValidationError("Local tokenizer did not produce the exact planned prompt IDs/count/hash")
                        atomic_json(folder / "planned_prompt.json", {"messages": messages, "tools": CAPACITY_TOOLS, **planned})
                        completed_at = time.monotonic()
                        try:
                            response, request = active.complete(messages, CAPACITY_TOOLS, seed=0)
                        finally:
                            stage["completion_request_wall_seconds"] = time.monotonic() - completed_at
                        stage.update(trace_id=response.get("id"), trace_status="not_verified")
                        atomic_json(folder / "response.json", response)
                        fetched_at = time.monotonic()
                        try:
                            x, manifest = active.features(request, response, info, folder / "trace")
                        finally:
                            stage["trace_download_validation_wall_seconds"] = time.monotonic() - fetched_at
                        if manifest.get("model_info") != info or digest(manifest.get("model_config")) != info.get("model_config_sha256"):
                            raise CapacityValidationError("Admitted trace deployment/model configuration differs from pinned full service identity")
                        _native_model(manifest)
                        if (manifest.get("prompt_token_ids") != ids or manifest.get("prompt_tokens") != target
                                or manifest.get("completion_tokens") != 1 or len(manifest.get("completion_token_ids", [])) != 1
                                or response.get("usage", {}).get("total_tokens") != target + 1):
                            raise CapacityValidationError("Admitted exact prompt IDs/completion/context differ from the local capacity plan")
                        if x.shape != (2, 1, 5120) or x.dtype != np.float16 or not np.isfinite(x).all():
                            raise CapacityValidationError("Capacity activations are not finite layer32 pre/post features")
                        if active.identity() != info:
                            raise CapacityValidationError("Capacity service identity changed after stage")
                        verify_implementation()
                        stage.update(status="passed", trace_status="verified", trace_interpretation="Exact capacity prompt/model/activation proof verified",
                                     trace_id=manifest["trace_id"], prompt_tokens=target, completion_tokens=1, total_tokens=target + 1,
                                     planned_prompt_token_ids_sha256=digest(ids), admitted_prompt_token_ids_sha256=manifest["prompt_token_ids_sha256"],
                                     feature_shape=list(x.shape), layer_ids=manifest["layer_ids"], anchors=manifest["anchors"],
                                     features_sha256=manifest["features_sha256"], model_identity_sha256=digest(info))
                        duration = manifest.get("duration_seconds")
                        if type(duration) in (int, float) and math.isfinite(duration) and duration >= 0:
                            stage["server_duration_seconds"] = duration
                except BaseException as error:
                    stage_error = error
                    stage.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed", error=safe_error(error))
                    raise
                finally:
                    stage["total_stage_wall_seconds"] = time.monotonic() - stage_started
                    save_preserving(stage_error)
            verify_implementation()
            report["status"] = "fixture_only" if injected else "complete" if tuple(stages) == STAGES else "partial"
            report["requested_protocol_gate_status"] = "passed"
            if not injected and tuple(stages) == STAGES and all(stage["status"] == "passed" for stage in report["stages"]):
                report["full_context_status"] = "validated"
        return report
    except BaseException as error:
        primary = error
        report.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                      full_context_status="not_validated", error=safe_error(error))
        if active is not None:
            try:
                active.cancel()
            except BaseException as cleanup:
                error.add_note(f"Capacity transport cancellation failed: {type(cleanup).__name__}")
        if isinstance(error, (KeyboardInterrupt, SystemExit, TimeoutError)):
            raise
        raise CapacityCheckError(safe_error(error), report) from error
    finally:
        if owned and active is not None:
            try:
                active.close()
            except BaseException as error:
                report.update(status="interrupted" if isinstance(primary or error, (KeyboardInterrupt, SystemExit)) else "failed",
                              full_context_status="not_validated", cleanup_error=safe_error(error))
                if primary is None:
                    primary = error
        report["total_wall_seconds"] = time.monotonic() - started
        save_preserving(primary)
        if primary is not None and "cleanup_error" in report and "error" not in report:
            if isinstance(primary, (KeyboardInterrupt, SystemExit, TimeoutError)):
                raise primary
            raise CapacityCheckError(report["cleanup_error"], report) from primary
