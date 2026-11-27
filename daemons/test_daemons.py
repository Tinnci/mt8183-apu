#!/usr/bin/env python3
"""Verification tests for VP6 Core 0 Audio VAD and VP6 Core 1 Proximity TinyCNN."""
from __future__ import annotations

import array
import json
import math
import random
import socket
import struct
import threading
import time

from mqtt_lite import MQTTLiteClient, publish_ha_discovery
from vp6_proximity import VP6ProximityCNN, capture_ov02a10_64x48, DEFAULT_CAMERA
from vp6_vad_proxy import VP6AudioVAD


def _synth_pcm(duration_s: float, sample_fn) -> bytes:
    n = int(16000 * duration_s)
    arr = array.array("h", (max(-32767, min(32767, int(sample_fn(i / 16000.0)))) for i in range(n)))
    return arr.tobytes()


def test_vad_core0() -> None:
    print("=== Testing VP6 Core 0 Audio VAD ===")
    vad = VP6AudioVAD(core=0)
    try:
        # 1. Calibrate background floor with quiet room noise
        rng = random.Random(42)
        for _ in range(8):
            quiet = _synth_pcm(0.16, lambda t: rng.gauss(0.0, 25.0))
            res = vad.evaluate(quiet)
        assert res["score"] < 0.35, f"Quiet room score too high: {res}"
        print(f"  [PASS] Quiet noise: score={res['score']:.3f} rms={res['rms']:.1f} cycles={res['cycles']} ({res['vp6_ms']:.2f} ms)")

        # 2. Steady 80 Hz AC/fan rumble
        for _ in range(12):
            hum = _synth_pcm(0.16, lambda t: 600.0 * math.sin(2.0 * math.pi * 80.0 * t) + rng.gauss(0.0, 15.0))
            res_hum = vad.evaluate(hum)
        assert res_hum["score"] < 0.45, f"80 Hz AC hum false trigger: {res_hum}"
        print(f"  [PASS] 80 Hz AC hum rejected: score={res_hum['score']:.3f} rms={res_hum['rms']:.1f}")

        # 3. High-frequency hiss (~5.2 kHz)
        hiss = _synth_pcm(0.16, lambda t: 700.0 * math.sin(2.0 * math.pi * 5200.0 * t))
        res_hiss = vad.evaluate(hiss)
        assert res_hiss["score"] < 0.45, f"5.2 kHz hiss false trigger: {res_hiss}"
        print(f"  [PASS] 5.2 kHz hiss rejected: score={res_hiss['score']:.3f} rms={res_hiss['rms']:.1f}")

        # 4. Human speech-formant burst (300 Hz + 950 Hz + 2100 Hz modulated)
        speech = _synth_pcm(
            0.16,
            lambda t: (
                1800.0 * math.sin(2.0 * math.pi * 300.0 * t)
                + 1400.0 * math.sin(2.0 * math.pi * 950.0 * t)
                + 900.0 * math.sin(2.0 * math.pi * 2100.0 * t)
            ),
        )
        res_sp = vad.evaluate(speech)
        assert res_sp["score"] >= 0.70, f"Speech burst missed: {res_sp}"
        print(
            f"  [PASS] Speech formants detected: score={res_sp['score']:.3f} "
            f"rms={res_sp['rms']:.1f} cycles={res_sp['cycles']} ({res_sp['vp6_ms']:.2f} ms)"
        )
    finally:
        vad.close()


def _synth_room_bg() -> list[float]:
    return [90.0 + 10.0 * math.sin(0.25 * x) + 6.0 * math.cos(0.3 * y) for y in range(32) for x in range(32)]


def test_proximity_core1() -> None:
    print("=== Testing VP6 Core 1 Proximity TinyCNN ===")
    cnn = VP6ProximityCNN(core=1)
    try:
        bg = _synth_room_bg()
        cnn.bg_luma = list(bg)
        cnn.prev_luma = list(bg)

        # 1. Empty room
        t_empty, st_empty = cnn.build_tensor(bg)
        r_empty = cnn.infer_tensor(t_empty)
        assert r_empty["label"] == "empty", f"Expected empty, got {r_empty}"
        assert abs(sum(r_empty["probs"]) - 1.0) < 1e-3
        print(f"  [PASS] Synthetic EMPTY: label={r_empty['label']} probs={[round(p, 3) for p in r_empty['probs']]} cycles={r_empty['cycles']} ({r_empty['vp6_ms']:.2f} ms)")

        # 2. Far person (small textured silhouette off to one side)
        far_frame = list(bg)
        for y in range(10, 22):
            for x in range(2, 9):
                tex = 40.0 if ((x + y) % 2 == 0) else -25.0
                far_frame[y * 32 + x] = max(0.0, min(255.0, bg[y * 32 + x] + 55.0 + tex))
        t_far, _ = cnn.build_tensor(far_frame)
        r_far = cnn.infer_tensor(t_far)
        assert r_far["label"] == "far", f"Expected far, got {r_far}"
        print(f"  [PASS] Synthetic FAR: label={r_far['label']} probs={[round(p, 3) for p in r_far['probs']]} ({r_far['vp6_ms']:.2f} ms)")

        # 3. Near person (large centered textured silhouette)
        near_frame = list(bg)
        for y in range(4, 30):
            for x in range(7, 25):
                tex = 50.0 if ((x * 3 + y * 5) % 4 < 2) else -35.0
                near_frame[y * 32 + x] = max(0.0, min(255.0, 175.0 + tex))
        t_near, _ = cnn.build_tensor(near_frame)
        r_near = cnn.infer_tensor(t_near)
        assert r_near["label"] == "near", f"Expected near, got {r_near}"
        print(f"  [PASS] Synthetic NEAR: label={r_near['label']} probs={[round(p, 3) for p in r_near['probs']]} ({r_near['vp6_ms']:.2f} ms)")

        # 4. Live ov02a10 capture -> VP6 Core 1 inference
        t0 = time.monotonic()
        raw = capture_ov02a10_64x48(DEFAULT_CAMERA)
        cap_ms = (time.monotonic() - t0) * 1000.0
        assert raw is not None and len(raw) >= 64 * 48 * 3, "Failed to capture live ov02a10 frame"
        luma = cnn.rgb64x48_to_luma32x32(raw, rotate_180=True)
        cnn.bg_luma = None
        cnn.prev_luma = None
        t_live, st_live = cnn.build_tensor(luma)
        r_live = cnn.infer_tensor(t_live)
        assert abs(sum(r_live["probs"]) - 1.0) < 1e-3
        print(
            f"  [PASS] Live ov02a10 -> VP6 Core 1: label={r_live['label']} "
            f"probs={[round(p, 3) for p in r_live['probs']]} luma={st_live['mean_luma']:.1f} "
            f"cam={cap_ms:.1f} ms vp6={r_live['vp6_ms']:.2f} ms"
        )
    finally:
        cnn.close()


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _read_mqtt_packet(sock: socket.socket) -> tuple[int, bytes]:
    hdr = _read_exact(sock, 1)[0]
    mult = 1
    rem_len = 0
    while True:
        b = _read_exact(sock, 1)[0]
        rem_len += (b & 0x7F) * mult
        if (b & 0x80) == 0:
            break
        mult *= 128
    payload = _read_exact(sock, rem_len) if rem_len else b""
    return hdr, payload


def _decode_str(buf: bytes, offset: int) -> tuple[str, int]:
    ln = struct.unpack("!H", buf[offset : offset + 2])[0]
    offset += 2
    return buf[offset : offset + ln].decode("utf-8"), offset + ln


def test_mqtt_lite_reliability() -> None:
    print("=== Testing MQTTLiteClient LWT, Keepalive & Reconnect ===")
    connect_packets: list[dict[str, object]] = []
    published: list[tuple[int, str, str]] = []
    disconnects = 0
    active_conns: list[socket.socket] = []
    state_lock = threading.Lock()
    stop_srv = threading.Event()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]

    def handle_conn(conn: socket.socket) -> None:
        nonlocal disconnects
        conn.settimeout(2.0)
        try:
            while not stop_srv.is_set():
                hdr, body = _read_mqtt_packet(conn)
                ptype = hdr & 0xF0
                if ptype == 0x10:  # CONNECT
                    proto, off = _decode_str(body, 0)
                    level, flags, ka = struct.unpack("!BBH", body[off : off + 4])
                    off += 4
                    cid, off = _decode_str(body, off)
                    w_topic = w_msg = None
                    if flags & 0x04:
                        w_topic, off = _decode_str(body, off)
                        w_msg, off = _decode_str(body, off)
                    with state_lock:
                        connect_packets.append({
                            "proto": proto,
                            "level": level,
                            "flags": flags,
                            "keepalive": ka,
                            "client_id": cid,
                            "will_topic": w_topic,
                            "will_payload": w_msg,
                        })
                    conn.sendall(b"\x20\x02\x00\x00")
                elif ptype == 0x30:  # PUBLISH
                    topic, off = _decode_str(body, 0)
                    msg = body[off:].decode("utf-8", "replace")
                    with state_lock:
                        published.append((hdr & 0x0F, topic, msg))
                elif ptype == 0xC0:  # PINGREQ
                    conn.sendall(b"\xD0\x00")
                elif ptype == 0xE0:  # DISCONNECT
                    with state_lock:
                        disconnects += 1
                    break
        except (EOFError, OSError, TimeoutError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def accept_loop() -> None:
        while not stop_srv.is_set():
            try:
                conn, _ = srv.accept()
                with state_lock:
                    active_conns.append(conn)
                threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    t_srv = threading.Thread(target=accept_loop, daemon=True)
    t_srv.start()

    cb_count = 0

    def on_conn(cli: MQTTLiteClient) -> None:
        nonlocal cb_count
        cb_count += 1
        cli.publish("kukui/test/availability", "online", retain=True)
        publish_ha_discovery(
            cli,
            "sensor",
            "test_vp6_obj",
            {"name": "Test VP6 Obj", "state_topic": "kukui/test/state", "availability_topic": "kukui/test/availability"},
        )

    client = MQTTLiteClient(
        host="127.0.0.1",
        port=port,
        client_id="test-client",
        keepalive=20,
        will_topic="kukui/test/availability",
        will_payload="offline",
        will_retain=True,
        on_connect=on_conn,
    )
    try:
        assert client.ensure_connected() is True
        time.sleep(0.1)
        assert cb_count == 1, f"Expected 1 callback, got {cb_count}"
        with state_lock:
            assert len(connect_packets) == 1
            cp = connect_packets[0]
            assert cp["flags"] == 0x26, f"Unexpected CONNECT flags: {hex(cp['flags'])}"
            assert cp["will_topic"] == "kukui/test/availability"
            assert cp["will_payload"] == "offline"
            assert (0x01, "kukui/test/availability", "online") in published
            assert any(t == "homeassistant/sensor/test_vp6_obj/config" and f == 0x01 for f, t, _ in published)
        print("  [PASS] CONNECT LWT + initial discovery + online")

        # Simulate broker restart by dropping server-side socket
        with state_lock:
            for c in active_conns:
                try:
                    c.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    c.close()
                except OSError:
                    pass
            active_conns.clear()
        time.sleep(0.05)

        assert client.publish("kukui/test/state", "ok", retain=True) is True
        time.sleep(0.1)
        assert cb_count == 2, f"Expected reconnect callback (2), got {cb_count}"
        with state_lock:
            assert (0x01, "kukui/test/state", "ok") in published
        assert client.ping() is True
        print("  [PASS] Dead-socket detection + reconnect + re-discovery")

        client.disconnect(publish_will=True)
        time.sleep(0.1)
        with state_lock:
            assert published[-1] == (0x01, "kukui/test/availability", "offline"), f"Unexpected last publish: {published[-1]}"
            assert disconnects == 1, f"Expected clean DISCONNECT, got {disconnects}"
        print("  [PASS] Clean shutdown publishes retained offline + DISCONNECT")
    finally:
        stop_srv.set()
        client.close()
        srv.close()


if __name__ == "__main__":
    test_mqtt_lite_reliability()
    test_vad_core0()
    test_proximity_core1()
    print("ALL DAEMON VP6 TESTS PASSED!")
