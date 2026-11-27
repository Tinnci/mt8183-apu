"""Zero-dependency MQTT 3.1.1 publisher for local Mosquitto + HA Discovery."""
from __future__ import annotations

import json
import logging
import select
import socket
import struct
import threading
import time
from typing import Any, Callable, Optional

LOG = logging.getLogger("mqtt-lite")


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


def _encode_publish(topic: str, payload: Any, retain: bool = False) -> bytes:
    if isinstance(payload, (dict, list)):
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    elif isinstance(payload, bytes):
        body = payload
    else:
        body = str(payload).encode("utf-8")

    flags = 0x31 if retain else 0x30  # PUBLISH QoS 0
    var_hdr = _encode_str(topic)
    return (
        bytes([flags])
        + _encode_remaining_length(len(var_hdr) + len(body))
        + var_hdr
        + body
    )


class MQTTLiteClient:
    """Minimal thread-safe MQTT 3.1.1 publisher using stdlib sockets."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 1883,
        client_id: str = "mtk8183-vp6",
        keepalive: int = 30,
        will_topic: Optional[str] = None,
        will_payload: str = "offline",
        will_retain: bool = True,
        on_connect: Optional[Callable[["MQTTLiteClient"], None]] = None,
        connect_timeout: float = 1.5,
    ) -> None:
        self.host = host
        self.port = port
        self.client_id = client_id
        self.keepalive = keepalive
        self.will_topic = will_topic
        self.will_payload = will_payload
        self.will_retain = will_retain
        self.on_connect = on_connect
        self.connect_timeout = connect_timeout

        self._sock: Optional[socket.socket] = None
        self._lock = threading.RLock()
        self._last_tx = 0.0
        self._in_on_connect = False
        self._next_connect_ts = 0.0
        self._connect_failures = 0
        self._connected_once = False

    def _close_unlocked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def is_connected(self) -> bool:
        with self._lock:
            return self._sock is not None

    def _socket_alive_unlocked(self) -> bool:
        if self._sock is None:
            return False
        try:
            readable, _, exceptional = select.select([self._sock], [], [self._sock], 0.0)
            if exceptional:
                self._close_unlocked()
                return False
            if readable:
                peek = self._sock.recv(1, socket.MSG_PEEK)
                if peek == b"":
                    self._close_unlocked()
                    return False
        except BlockingIOError:
            return True
        except OSError:
            self._close_unlocked()
            return False
        return True

    def _record_connect_failure_unlocked(self) -> None:
        self._close_unlocked()
        self._connect_failures += 1
        backoff = min(1.0 * (2 ** min(self._connect_failures - 1, 4)), 15.0)
        self._next_connect_ts = time.monotonic() + backoff

    def _connect_unlocked(self, force: bool = False) -> bool:
        if not force and time.monotonic() < self._next_connect_ts:
            return False
        self._close_unlocked()
        sock: Optional[socket.socket] = None
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
            sock.settimeout(self.connect_timeout)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            except OSError:
                pass

            # CONNECT packet: protocol "MQTT", level 4 (3.1.1), clean session (0x02)
            connect_flags = 0x02
            payload = bytearray(_encode_str(self.client_id))
            if self.will_topic:
                connect_flags |= 0x04  # Will Flag (QoS 0)
                if self.will_retain:
                    connect_flags |= 0x20  # Will Retain
                payload.extend(_encode_str(self.will_topic))
                payload.extend(_encode_str(self.will_payload))

            var_hdr = _encode_str("MQTT") + struct.pack("!BBH", 4, connect_flags, self.keepalive)
            pkt = (
                b"\x10"
                + _encode_remaining_length(len(var_hdr) + len(payload))
                + var_hdr
                + bytes(payload)
            )
            sock.sendall(pkt)
            ack = sock.recv(4)
            if len(ack) < 4 or ack[0] != 0x20 or ack[3] != 0x00:
                sock.close()
                self._record_connect_failure_unlocked()
                return False

            self._sock = sock
            self._connect_failures = 0
            self._next_connect_ts = 0.0
            self._last_tx = time.monotonic()
            self._connected_once = True
        except OSError:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self._record_connect_failure_unlocked()
            return False

        if self.on_connect is not None and not self._in_on_connect:
            self._in_on_connect = True
            try:
                self.on_connect(self)
            except Exception as exc:
                LOG.warning("MQTT on_connect callback failed: %s", exc)
            finally:
                self._in_on_connect = False
        return self._sock is not None

    def ensure_connected(self, force: bool = False) -> bool:
        with self._lock:
            if self._sock is not None:
                if self._socket_alive_unlocked():
                    return True
            return self._connect_unlocked(force=force)

    def ping(self) -> bool:
        with self._lock:
            if self._sock is None or not self._socket_alive_unlocked():
                return self._connect_unlocked()
            try:
                self._sock.sendall(b"\xC0\x00")
                self._last_tx = time.monotonic()
                self._sock.settimeout(1.0)
                resp = self._sock.recv(16)
                self._sock.settimeout(self.connect_timeout)
                if not resp or resp[0] != 0xD0:
                    self._close_unlocked()
                    return self._connect_unlocked(force=True)
                return True
            except OSError:
                self._close_unlocked()
                return self._connect_unlocked(force=True)

    def publish(self, topic: str, payload: Any, retain: bool = False) -> bool:
        pkt = _encode_publish(topic, payload, retain=retain)
        with self._lock:
            for _attempt in range(2):
                if self._sock is not None and not self._socket_alive_unlocked():
                    pass
                if self._sock is None and not self._connect_unlocked():
                    return False
                assert self._sock is not None
                try:
                    self._sock.sendall(pkt)
                    self._last_tx = time.monotonic()
                    return True
                except OSError:
                    self._close_unlocked()
            return False

    def maybe_keepalive(self) -> bool:
        with self._lock:
            if self._sock is None:
                return self.ensure_connected()
            if time.monotonic() - self._last_tx >= max(5.0, self.keepalive * 0.5):
                return self.ping()
            return self._socket_alive_unlocked() or self._connect_unlocked(force=True)

    def disconnect(self, publish_will: bool = True) -> None:
        with self._lock:
            if self._sock is not None:
                if publish_will and self.will_topic:
                    try:
                        pkt = _encode_publish(self.will_topic, self.will_payload, retain=self.will_retain)
                        self._sock.sendall(pkt)
                    except OSError:
                        pass
                try:
                    self._sock.sendall(b"\xE0\x00")
                except OSError:
                    pass
            self._close_unlocked()

    def close(self) -> None:
        self.disconnect(publish_will=False)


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
