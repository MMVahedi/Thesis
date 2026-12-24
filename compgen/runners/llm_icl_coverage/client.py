"""Minimal OpenAI-compatible chat-completions client (standard library only).

Configuration comes from :class:`ModelClientConfig`: base URL, model id, the
name of the environment variable holding the API key, timeout, output-token
limit, retry/backoff settings, concurrency bound, and an on-disk response
cache.  Requests are deterministic (``temperature: 0``) and retries cover only
transient failures (HTTP 429, HTTP 5xx, network errors/timeouts).

The API key is read from the environment at client construction, placed only
into the request's authorization header, and never written to config, cache,
results, or error messages.  Responses are cached by a SHA-256 hash of the
canonical request payload (model + messages + temperature + max_tokens), so
rerunning identical prompts does not issue network requests.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from compgen.runners.llm_icl_coverage.config import ModelClientConfig


class CredentialError(RuntimeError):
    """Raised when the configured API-key environment variable is missing."""


class BudgetExceededError(RuntimeError):
    """Raised when a run would exceed its configured request budget."""


@dataclass(frozen=True)
class CompletionResult:
    """Outcome of one chat-completions request (or cache hit)."""

    content: Optional[str]
    usage: Optional[Dict[str, Any]]
    cached: bool
    attempts: int
    error: Optional[str] = None


class _TransientFailure(Exception):
    """Internal marker for retryable failures."""


class _NonRetryableFailure(Exception):
    """Internal marker for failures that must not be retried."""


def _is_transient_status(code: int) -> bool:
    return code == 429 or 500 <= code <= 599


class OpenAICompatibleClient:
    """Small standard-library client for ``/chat/completions`` endpoints."""

    def __init__(
        self,
        config: ModelClientConfig,
        *,
        max_requests: Optional[int] = None,
        require_api_key: bool = True,
    ):
        if not isinstance(config, ModelClientConfig):
            raise TypeError("config must be a ModelClientConfig")
        if max_requests is not None and (
            isinstance(max_requests, bool)
            or not isinstance(max_requests, int)
            or max_requests < 1
        ):
            raise ValueError("max_requests must be a positive integer or None")
        self.config = config
        self.max_requests = max_requests
        self.require_api_key = require_api_key
        self.cache_dir = Path(config.cache_dir)
        self._lock = threading.Lock()
        self._request_count = 0
        if require_api_key:
            api_key = os.environ.get(config.api_key_env)
            if not api_key:
                raise CredentialError(
                    f"API key environment variable {config.api_key_env!r} is not "
                    "set or empty; export it before running or use "
                    "--mock-endpoint for an offline smoke run"
                )
            self._api_key: Optional[str] = api_key
        else:
            self._api_key = None

    @property
    def request_count(self) -> int:
        """Number of HTTP request attempts sent so far (cache misses)."""
        with self._lock:
            return self._request_count

    def build_payload(self, messages: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
        return {
            "model": self.config.model,
            "messages": [
                {"role": str(message["role"]), "content": str(message["content"])}
                for message in messages
            ],
            "temperature": 0,
            "max_tokens": self.config.max_tokens,
            "n": 1,
        }

    @staticmethod
    def cache_key(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._cache_path(key)
        try:
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or "content" not in data:
            return None
        return data

    def _write_cache(
        self, key: str, content: str, usage: Optional[Dict[str, Any]]
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(key)
        with path.open("w", encoding="utf-8") as stream:
            json.dump({"content": content, "usage": usage}, stream, indent=2)

    def _acquire_request_slot(self) -> None:
        with self._lock:
            if (
                self.max_requests is not None
                and self._request_count >= self.max_requests
            ):
                raise BudgetExceededError(
                    f"request budget exhausted (max_requests={self.max_requests})"
                )
            self._request_count += 1

    def _http_post(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        self._acquire_request_slot()
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                body = ""
            message = f"HTTP {exc.code}" + (f": {body}" if body else "")
            if _is_transient_status(exc.code):
                raise _TransientFailure(message) from exc
            raise _NonRetryableFailure(message) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise _TransientFailure(f"network error: {exc}") from exc
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise _NonRetryableFailure("invalid JSON response") from exc
        if not isinstance(data, dict):
            raise _NonRetryableFailure("unexpected response shape")
        return data

    @staticmethod
    def _extract(
        data: Mapping[str, Any]
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise _NonRetryableFailure(
                "missing choices[0].message.content in response"
            ) from exc
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = str(content)
        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = None
        return content, usage

    def complete(self, messages: Sequence[Mapping[str, str]]) -> CompletionResult:
        """Query the endpoint (or cache) for one chat prompt."""
        payload = self.build_payload(messages)
        key = self.cache_key(payload)
        cached = self._read_cache(key)
        if cached is not None:
            usage = cached.get("usage")
            return CompletionResult(
                content=str(cached.get("content", "")),
                usage=usage if isinstance(usage, dict) else None,
                cached=True,
                attempts=0,
                error=None,
            )

        attempts = 0
        while True:
            attempts += 1
            try:
                data = self._http_post(payload)
                content, usage = self._extract(data)
                self._write_cache(key, content, usage)
                return CompletionResult(
                    content=content,
                    usage=usage,
                    cached=False,
                    attempts=attempts,
                    error=None,
                )
            except _TransientFailure as exc:
                if attempts > self.config.max_retries:
                    return CompletionResult(
                        content=None,
                        usage=None,
                        cached=False,
                        attempts=attempts,
                        error=str(exc),
                    )
                delay = min(
                    self.config.max_backoff,
                    self.config.backoff_base * (2 ** (attempts - 1)),
                )
                if delay > 0:
                    time.sleep(delay)
            except _NonRetryableFailure as exc:
                return CompletionResult(
                    content=None,
                    usage=None,
                    cached=False,
                    attempts=attempts,
                    error=str(exc),
                )

    def complete_many(
        self,
        messages_list: Sequence[Sequence[Mapping[str, str]]],
        max_workers: Optional[int] = None,
    ) -> List[CompletionResult]:
        """Run completions with bounded concurrency, preserving input order."""
        items = list(messages_list)
        if not items:
            return []
        bound = self.config.max_concurrency
        if max_workers is not None:
            bound = min(bound, max(1, int(max_workers)))
        workers = max(1, min(bound, len(items)))
        if workers == 1:
            return [self.complete(messages) for messages in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.complete, messages) for messages in items]
            return [future.result() for future in futures]
