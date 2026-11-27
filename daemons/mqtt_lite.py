"""Zero-dependency MQTT 3.1.1 publisher for local Mosquitto + HA Discovery."""
from __future__ import annotations

import json
import socket
import struct
import threading
import time
from typing import Any, Optional


def _encode_remaining_length(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n > 0:
            byte |= 0x80
        out.append(byte)
        if n == 0:
            break
    return bytes(out)


def _encode_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("!H", len(b)) + b


class MQTTLiteClient:
    """Minimal thread-safe MQTT 3.1.1 publisher using stdlib sockets."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 1883,
        client_id: str = "mtk8183-vp6",
        keepalive: int = 30,
    ) -> None:
        self.host = host
        self.port = port
        self.client_id = client_id
        self.keepalive = keepalive
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._last_tx = 0.0

    def _close_unlocked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _connect_unlocked(self) -> bool:
        self._close_unlocked()
        try:
            sock = socket.create_connection((self.host, self.port), timeout=2.5)
            sock.settimeout(2.5)
            # CONNECT packet: protocol "MQTT", level 4 (3.1.1), clean session (0x02)
            var_hdr = _encode_str("MQTT") + struct.pack("!BBH", 4, 0x02, self.keepalive)
            payload = _encode_str(self.client_id)
            pkt = (
                b"\x10"
                + _encode_remaining_length(len(var_hdr) + len(payload))
                + var_hdr
                + payload
            )
            sock.sendall(pkt)
            ack = sock.recv(4)
            if len(ack) < 4 or ack[0] != 0x20 or ack[3] != 0x00:
                sock.close()
                return False
            self._sock = sock
            self._last_tx = time.monotonic()
            return True
        except OSError:
            self._close_unlocked()
            return False

    def ping(self) -> bool:
        with self._lock:
            if self._sock is None:
                return self._connect_unlocked()
            try:
                self._sock.sendall(b"\xC0\x00")
                self._last_tx = time.monotonic()
                # Drain any queued PINGRESP without blocking long
                self._sock.settimeout(0.2)
                try:
                    self._sock.recv(16)
                except socket.timeout:
                    pass
                self._sock.settimeout(2.5)
                return True
            except OSError:
                return self._connect_unlocked()

    def publish(self, topic: str, payload: Any, retain: bool = False) -> bool:
        if isinstance(payload, (dict, list)):
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        elif isinstance(payload, bytes):
            body = payload
        else:
            body = str(payload).encode("utf-8")

        flags = 0x31 if retain else 0x30  # PUBLISH QoS 0
        var_hdr = _encode_str(topic)
        pkt = (
            bytes([flags])
            + _encode_remaining_length(len(var_hdr) + len(body))
            + var_hdr
            + body
        )

        with self._lock:
            for attempt in range(2):
                if self._sock is None and not self._connect_unlocked():
                    continue
                assert self._sock is not None
                try:
                    self._sock.sendall(pkt)
                    self._last_tx = time.monotonic()
                    return True
                except OSError:
                    self._close_unlocked()
            return False

    def maybe_keepalive(self) -> None:
        if time.monotonic() - self._last_tx >= max(5.0, self.keepalive * 0.6):
            self.ping()


HA_DEVICE_INFO = {
    "identifiers": ["kukui_mt8183_vp6_npu"],
    "name": "Kukui MT8183 VP6 NPU",
    "manufacturer": "MediaTek / Open-Source VP6",
    "model": "MT8183 Dual-Core Tensilica Vision P6 (MVPU6)",
}


def publish_ha_discovery(
    client: MQTTLiteClient,
    component: str,
    object_id: str,
    config: dict[str, Any],
) -> bool:
    payload = dict(config)
    payload.setdefault("unique_id", object_id)
    payload.setdefault("device", HA_DEVICE_INFO)
    topic = f"homeassistant/{component}/{object_id}/config"
    return client.publish(topic, payload, retain=True)
