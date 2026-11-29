#!/usr/bin/env python3
"""Standardized HTTP/1.1 keep-alive loopback client for kukui.api/1 services."""
from __future__ import annotations

import http.client
import json
import os
from typing import Any
from urllib.parse import urlsplit
import uuid

DEFAULT_KUKUI_AGENT_URL = "http://127.0.0.1:10710"
DEFAULT_DOUBAO_METRICS_URL = "http://127.0.0.1:10301"
API_PREFIX = "/api/v1"


def resolve_kukui_base_url(
    explicit: str | None = None,
    *,
    default: str = DEFAULT_KUKUI_AGENT_URL,
) -> str:
    """Resolve service base URL from explicit arg, KUKUI_AGENT_URL, or AGENT_BASE_URL."""
    raw = (
        (explicit or "").strip()
        or os.environ.get("KUKUI_AGENT_URL", "").strip()
        or os.environ.get("AGENT_BASE_URL", "").strip()
        or default
    )
    return raw.rstrip("/")


def normalize_v1_path(path: str) -> str:
    """Normalize an endpoint path onto the /api/v1 namespace preserving query string."""
    clean = (path or "/").strip()
    if not clean.startswith("/"):
        clean = "/" + clean
    if clean == API_PREFIX or clean.startswith(API_PREFIX + "/"):
        return clean
    return API_PREFIX + clean


class KukuiApiClient:
    """Persistent HTTP/1.1 keep-alive JSON client for kukui-display-agent & doubao-asr."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client_name: str = "kukui-client",
        timeout_s: float = 1.0,
        default_url: str = DEFAULT_KUKUI_AGENT_URL,
    ) -> None:
        self.base_url = resolve_kukui_base_url(base_url, default=default_url)
        self.client_name = client_name
        self.timeout_s = float(timeout_s)
        parsed = urlsplit(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._scheme = parsed.scheme or "http"
        self._conn: http.client.HTTPConnection | None = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout_s
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout_s
                )
        return self._conn

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        corr_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        """Execute JSON request over keep-alive with one-shot reconnect on EOF/reset."""
        target = normalize_v1_path(path)
        cid = (corr_id or "").strip() or uuid.uuid4().hex[:8]
        body_bytes = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers: dict[str, str] = {
            "Accept": "application/json",
            "X-Kukui-Client": self.client_name,
            "X-Correlation-Id": cid,
            "Connection": "keep-alive",
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body_bytes))
        elif method == "POST":
            headers["Content-Length"] = "0"
        if extra_headers:
            headers.update(extra_headers)

        last_exc: OSError | http.client.HTTPException | None = None
        for attempt in range(2):
            conn = self._ensure_conn()
            try:
                conn.request(method, target, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(parsed, dict):
                    parsed = {"data": parsed}
                return resp.status, resp_headers, parsed
            except (
                http.client.RemoteDisconnected,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                BrokenPipeError,
                ConnectionResetError,
            ) as exc:
                last_exc = exc
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError(f"Unreachable retry exit: {last_exc}")

    def get_json(
        self,
        path: str,
        *,
        corr_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        return self.request_json(
            "GET", path, None, corr_id=corr_id, extra_headers=extra_headers
        )

    def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        corr_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        return self.request_json(
            "POST",
            path,
            payload if payload is not None else {},
            corr_id=corr_id,
            extra_headers=extra_headers,
        )
