"""Lightweight asyncio Server-Sent Events (SSE) hub for kukui-display-agent."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any


class StatusStreamHub:
    """Fan out compact status/dashboard change notifications over SSE (GET /api/v1/events/stream)."""

    def __init__(self, *, max_clients: int = 16, heartbeat_s: float = 25.0) -> None:
        self.max_clients = max(1, int(max_clients))
        self.heartbeat_s = max(5.0, float(heartbeat_s))
        self.seq = 0
        self._clients: set[asyncio.StreamWriter] = set()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def publish(self, event_name: str, data: dict[str, Any] | None = None) -> int:
        self.seq += 1
        if not self._clients:
            return 0
        payload = {"seq": self.seq, "ts_ms": int(time.time() * 1000), **(data or {})}
        frame = (
            f"id: {self.seq}\n"
            f"event: {event_name}\n"
            f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
        ).encode("utf-8")
        delivered = 0
        stale: list[asyncio.StreamWriter] = []
        for writer in list(self._clients):
            if writer.is_closing():
                stale.append(writer)
                continue
            try:
                writer.write(frame)
                delivered += 1
            except Exception:
                stale.append(writer)
        for writer in stale:
            self._clients.discard(writer)
            with contextlib.suppress(Exception):
                writer.close()
        return delivered

    async def serve_stream(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        api_version: int = 1,
        initial_data: dict[str, Any] | None = None,
    ) -> None:
        if len(self._clients) >= self.max_clients:
            # Evict oldest writer if saturated so a reconnect never locks out ha-shell.
            oldest = next(iter(self._clients), None)
            if oldest is not None:
                self._clients.discard(oldest)
                with contextlib.suppress(Exception):
                    oldest.close()

        headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-store\r\n"
            f"X-Kukui-Api-Version: {api_version}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers)
        if initial_data is not None:
            self.seq += 1
            init_payload = {"seq": self.seq, "ts_ms": int(time.time() * 1000), **initial_data}
            frame = (
                f"id: {self.seq}\n"
                "event: status\n"
                f"data: {json.dumps(init_payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
            ).encode("utf-8")
            writer.write(frame)
        await writer.drain()

        self._clients.add(writer)
        read_task = asyncio.create_task(reader.read(64))
        try:
            while not writer.is_closing():
                done, _ = await asyncio.wait({read_task}, timeout=self.heartbeat_s)
                if read_task in done:
                    chunk = read_task.result()
                    if not chunk:
                        break
                    read_task = asyncio.create_task(reader.read(64))
                else:
                    writer.write(b": keepalive\n\n")
                    await writer.drain()
        except (asyncio.CancelledError, ConnectionError, TimeoutError, ValueError):
            pass
        finally:
            self._clients.discard(writer)
            if not read_task.done():
                read_task.cancel()
                with contextlib.suppress(BaseException):
                    await read_task
