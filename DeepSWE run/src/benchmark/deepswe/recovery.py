"""Bounded infrastructure recovery; task cutoffs and validation errors stay final."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import httpx

RETRYABLE = {"out_of_memory", "connection_error", "service_unavailable", "rate_limited", "worker_killed"}
_TRANSPORT = {"ConnectError", "ConnectTimeout", "ReadError", "ReadTimeout", "WriteError", "WriteTimeout",
              "RemoteProtocolError", "LocalProtocolError", "PoolTimeout", "NetworkError"}


class RecoveryServiceUnavailable(RuntimeError):
    pass


def service_failure_code(error, http_status=None):
    """Keep a small reason code, never a provider response or credential."""
    if http_status in (401, 403):
        return "authentication_error"
    text = json.dumps(error, default=str).lower()
    if "context_length_exceeded" in text or http_status == 400 and "maximum context length" in text:
        return "context_limit"
    if any(value in text for value in ("out of memory", "outofmemoryerror", "out_of_memory")):
        return "out_of_memory"
    if http_status == 429:
        return "rate_limited"
    if http_status is not None:
        return "service_unavailable" if 500 <= http_status < 600 else "request_error"
    return None


def _exception_code(name, message=""):
    if (name in {"TraceValidationError", "VerifierCommandUnavailable"} or "TraceValidationError" in message
            or name == "ValueError" and message not in {
                "Native verifier did not produce a valid binary terminal outcome",
                "Native verifier-start ordering evidence is missing"}):
        return "validation_error"
    memory = service_failure_code({"type": name, "message": message})
    if memory == "out_of_memory":
        return memory
    if name in _TRANSPORT or any(value in message for value in _TRANSPORT):
        return "connection_error"
    if name == "InferenceUnavailableError" or "InferenceUnavailableError" in message:
        return "service_unavailable"
    if "cannot connect to the docker daemon" in message.lower():
        return "connection_error"
    return None


def attempt_failure(folder):
    """Inspect failure receipts only; never infer OOM from an agent's text."""
    folder = Path(folder)
    def read(name, default):
        path = folder / name
        if path.is_symlink():
            raise ValueError("Recovery receipts cannot be symlinks")
        return json.loads(path.read_text()) if path.exists() else default
    cutoff = read("cutoffs.json", {})
    if cutoff.get("reasons"):
        return "cutoff"
    status = read("attempt_status.json", {})
    if status.get("status") == "interrupted":
        return "cancelled"
    if status.get("status") == "wall_clock_interrupted_missing":
        return "cutoff"
    native = read("native_outcome.json", {})
    if native.get("censored") or native.get("truncated"):
        return "cutoff"
    infrastructure = native.get("infrastructure_error") or {}
    codes = [_exception_code(infrastructure.get("exception_type"), str(infrastructure.get("exception_message", ""))),
             _exception_code(status.get("error_class"), str(status.get("error", "")))]
    providers = read("provider_attempts.json", [])
    if providers and providers[-1].get("status") == "error":
        last = providers[-1]
        codes.append(last.get("failure_code") or _exception_code(last.get("error_class")))
    for code in ("validation_error", "authentication_error", "request_error", "context_limit", "out_of_memory"):
        if code in codes:
            return code
    if any(code is not None for code in codes):
        return next(code for code in codes if code is not None)
    if status.get("returncode") in (-9, 137):
        return "worker_killed"  # SIGKILL alone does not prove GPU OOM.
    return "unclassified_error"


def attempts_for(output, task_id, rollout):
    folders = sorted((Path(output) / "attempts" / task_id).glob(f"k{rollout:03d}_*"))
    if any(folder.is_symlink() or not folder.is_dir() for folder in folders):
        raise ValueError("Recovery attempt directories must be real directories")
    return folders


def recovery_policy(max_retries, backoff_seconds, timeout_seconds):
    if type(max_retries) is not int or not 0 <= max_retries <= 10:
        raise ValueError("max_infrastructure_retries must be an integer in [0, 10]")
    for name, value, maximum in (("retry_backoff_seconds", backoff_seconds, 300),
                                 ("recovery_timeout_seconds", timeout_seconds, 600)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value > maximum:
            raise ValueError(f"{name} must be finite and between 0 and {maximum}")
    if timeout_seconds == 0:
        raise ValueError("recovery_timeout_seconds must be positive")
    return {"max_infrastructure_retries": max_retries, "retry_backoff_seconds": backoff_seconds,
            "recovery_timeout_seconds": timeout_seconds}


def wait_for_model(client, expected=None, *, timeout_seconds, sleep=time.sleep, monotonic=time.monotonic):
    """Wait for this exact model; authentication or identity drift fails immediately."""
    deadline = monotonic() + timeout_seconds
    transport = getattr(client, "client", None)
    if transport is not None:
        transport.timeout = httpx.Timeout(min(2.0, timeout_seconds))
    while True:
        try:
            identity = client.identity()
            normalized = {key: value for key, value in identity.items() if key != "pod_id"}
            if expected is not None and normalized != expected:
                raise ValueError("Acting model identity changed during infrastructure recovery")
            return identity
        except httpx.HTTPStatusError as exc:
            if service_failure_code({}, exc.response.status_code) not in RETRYABLE:
                raise
        except Exception as exc:
            if _exception_code(type(exc).__name__, str(exc)) not in RETRYABLE:
                raise
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RecoveryServiceUnavailable("Model service did not recover within the configured readiness timeout")
        sleep(min(1.0, remaining))
