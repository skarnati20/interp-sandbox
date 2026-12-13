"""Small authenticated OpenAI-compatible SSE service with trace artifacts."""
from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
import uuid

from .engine import InferenceCancelled, RequestError


def create_server(engine, *, api_key: str, artifact_key: str | None = None, host="127.0.0.1", port=8000,
                  heartbeat_seconds=5.0):
    if not isinstance(api_key, str) or len(api_key) < 16:
        raise ValueError("A nonempty private API key of at least 16 characters is required")
    artifact_key = api_key if artifact_key is None else artifact_key
    if not isinstance(artifact_key, str) or len(artifact_key) < 16:
        raise ValueError("A private artifact key of at least 16 characters is required")
    if heartbeat_seconds <= 0:
        raise ValueError("heartbeat_seconds must be positive")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            # Never put bearer credentials or full private requests in HTTP logs.
            return

        def authorized(self, artifact=False):
            expected = "Bearer " + (artifact_key if artifact else api_key)
            return hmac.compare_digest(self.headers.get("Authorization", ""), expected)

        def send_json(self, status, value, headers=None):
            content = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            for key, item in (headers or {}).items():
                self.send_header(key, item)
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlsplit(self.path).path
            artifact = path.startswith("/v1/traces/")
            if not self.authorized(artifact):
                return self.send_json(401, {"error": {"message": "Unauthorized", "code": "unauthorized"}})
            if path == "/v1/model-info":
                return self.send_json(200, engine.model_info)
            match = re.fullmatch(r"/v1/traces/(chatcmpl-[0-9a-f]{32})(/features\.npz)?", path)
            if not match:
                return self.send_json(404, {"error": {"message": "Not found"}})
            directory = engine.artifact_dir / match.group(1)
            manifest = directory / "manifest.json"
            if not manifest.is_file():
                return self.send_json(404, {"error": {"message": "Trace is not committed"}})
            if match.group(2):
                feature = directory / "features.npz"
                if not feature.is_file():
                    return self.send_json(404, {"error": {"message": "No activations captured for this request"}})
                content = feature.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_json(200, json.loads(manifest.read_text()))

        def do_POST(self):
            if not self.authorized():
                self.close_connection = True
                return self.send_json(401, {"error": {"message": "Unauthorized", "code": "unauthorized"}})
            if urlsplit(self.path).path != "/v1/chat/completions":
                self.close_connection = True
                return self.send_json(404, {"error": {"message": "Not found"}})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 * 1024 * 1024:
                    raise RequestError("Request must have a Content-Length between 1 and 64 MiB")
                request = json.loads(self.rfile.read(size))
                trace_id = "chatcmpl-" + uuid.uuid4().hex
                prepared = engine.prepare(request, request_id=self.headers.get("X-Request-ID"), trace_id=trace_id)
            except (ValueError, TypeError) as error:
                self.close_connection = True
                code = error.code if isinstance(error, RequestError) else "invalid_request_error"
                return self.send_json(400, {"error": {"message": str(error), "type": code, "code": code}})
            headers = {"X-Interp-Trace-ID": trace_id, "X-Request-ID": prepared.request_id or trace_id}
            if not request.get("stream", False):
                try:
                    response, _ = engine.complete(prepared)
                    return self.send_json(200, response, headers)
                except Exception as error:
                    return self.send_json(500, {"error": {"message": str(error), "code": "inference_error"}}, headers)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.close_connection = True
            cancel = threading.Event()
            heartbeat_done = threading.Event()
            write_lock = threading.Lock()
            created = int(time.time())

            def write(data):
                try:
                    with write_lock:
                        self.wfile.write(data)
                        self.wfile.flush()
                except OSError:
                    cancel.set()
                    raise

            def event(delta, finish_reason=None, usage=None):
                value = {"id": trace_id, "trace_id": trace_id, "object": "chat.completion.chunk",
                         "created": created, "model": engine.config["model"],
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
                if usage is not None:
                    value["usage"] = usage
                write(("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode())

            def heartbeat():
                while not heartbeat_done.wait(heartbeat_seconds):
                    try:
                        write(b": inference in progress\n\n")
                    except OSError:
                        return

            heart = threading.Thread(target=heartbeat, daemon=True)
            heart.start()
            try:
                event({"role": "assistant"})
                response, _ = engine.complete(prepared, on_delta=event, cancel_event=cancel)
                event({}, response["choices"][0]["finish_reason"], response["usage"])
                write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError, InferenceCancelled):
                cancel.set()
            except Exception as error:
                try:
                    write(("data: " + json.dumps({"error": {"message": str(error), "code": "inference_error"}}) + "\n\n").encode())
                    write(b"data: [DONE]\n\n")
                except OSError:
                    pass
            finally:
                heartbeat_done.set()
                heart.join()

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
