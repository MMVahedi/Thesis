"""In-process OpenAI-compatible mock chat endpoint for offline runs and tests.

Serves ``POST /v1/chat/completions`` (and ``/chat/completions``) on localhost
with deterministic mock answers derived from the last user message's query
line.  The endpoint records request counts, peak in-flight requests, payloads,
and headers, and can be configured to fail transiently or persistently for
retry tests.  Uses only the standard library (``http.server``).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional


def _answer_for_payload(payload: Dict[str, Any]) -> str:
    """Return the last input symbol of the query line as a deterministic answer."""
    messages = payload.get("messages") or []
    user_content = ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            user_content = str(message.get("content", ""))
            break
    lines = [line.strip() for line in user_content.splitlines() if line.strip()]
    if not lines:
        return "A"
    query = lines[-1]
    left = query.split("->", 1)[0].strip()
    parts = left.split()
    if not parts:
        return "A"
    return parts[-1]


class _MockHandler(BaseHTTPRequestHandler):
    server_version = "MockOpenAI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # keep test/CLI output quiet

    def _write_json(self, status: int, body: Dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        server: "_MockServer" = self.server  # type: ignore[assignment]
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._write_json(404, {"error": {"message": f"unknown path {self.path}"}})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._write_json(400, {"error": {"message": "invalid JSON body"}})
            return

        with server.lock:
            server.request_count += 1
            server.in_flight += 1
            server.max_in_flight = max(server.max_in_flight, server.in_flight)
            server.payloads.append(payload)
            server.last_headers = dict(self.headers)
            fail_status: Optional[int] = None
            if server.fail_remaining > 0:
                fail_status = server.fail_status
                server.fail_remaining -= 1
            elif server.persist_status is not None:
                fail_status = server.persist_status
        try:
            if server.delay > 0:
                time.sleep(server.delay)
            if fail_status is not None:
                self._write_json(
                    fail_status,
                    {"error": {"message": f"mock failure {fail_status}"}},
                )
                return
            content = _answer_for_payload(payload)
            messages = payload.get("messages") or []
            prompt_chars = sum(
                len(str(message.get("content", "")))
                for message in messages
                if isinstance(message, dict)
            )
            usage = {
                "prompt_tokens": max(1, prompt_chars // 4),
                "completion_tokens": max(1, len(content) // 4),
                "total_tokens": max(1, prompt_chars // 4) + max(1, len(content) // 4),
            }
            response = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": str(payload.get("model", "mock")),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            }
            self._write_json(200, response)
        finally:
            with server.lock:
                server.in_flight -= 1


class _MockServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, delay: float = 0.0):
        super().__init__(address, _MockHandler)
        self.delay = delay
        self.lock = threading.Lock()
        self.request_count = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.fail_remaining = 0
        self.fail_status = 503
        self.persist_status: Optional[int] = None
        self.payloads: List[Dict[str, Any]] = []
        self.last_headers: Dict[str, str] = {}


class MockEndpoint:
    """Context manager running an in-process mock OpenAI-compatible endpoint."""

    def __init__(self, host: str = "127.0.0.1", delay: float = 0.0):
        self.host = host
        self.delay = float(delay)
        self._server: Optional[_MockServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url = ""

    def start(self) -> "MockEndpoint":
        if self._server is not None:
            return self
        self._server = _MockServer((self.host, 0), delay=self.delay)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()
        host, port = self._server.server_address[:2]
        self.base_url = f"http://{host}:{port}/v1"
        return self

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None

    def __enter__(self) -> "MockEndpoint":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def _require_server(self) -> _MockServer:
        if self._server is None:
            raise RuntimeError("MockEndpoint is not started")
        return self._server

    @property
    def request_count(self) -> int:
        return self._require_server().request_count

    @property
    def max_in_flight(self) -> int:
        return self._require_server().max_in_flight

    @property
    def payloads(self) -> List[Dict[str, Any]]:
        return self._require_server().payloads

    @property
    def last_headers(self) -> Dict[str, str]:
        return self._require_server().last_headers

    def fail_next(self, count: int, status: int = 503) -> None:
        server = self._require_server()
        with server.lock:
            server.fail_status = int(status)
            server.fail_remaining = int(count)

    def fail_always(self, status: int = 500) -> None:
        server = self._require_server()
        with server.lock:
            server.persist_status = int(status)

    def clear_failures(self) -> None:
        server = self._require_server()
        with server.lock:
            server.fail_remaining = 0
            server.persist_status = None
