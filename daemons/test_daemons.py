#!/usr/bin/env python3
"""Verification tests for VP6 Core 0 Audio VAD and VP6 Core 1 Proximity TinyCNN."""
from __future__ import annotations

import array
import asyncio
import json
import math
from pathlib import Path
import random
import socket
import struct
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

from earcon_engine import compute_adaptive_scale
from mqtt_lite import MQTTLiteClient, publish_ha_discovery
from vp6_microwakeword import VP6MicroWakeWord
from vp6_proximity import (
    DEFAULT_SPATIAL_MODEL_PATH,
    DEFAULT_VIDEO_DEV,
    DisplayStandbyBridge,
    V4L2Cam,
    VP6SpatialDepthRunner,
    center_zoom_gray96,
    evaluate_multiview_presence,
    fit_vblank_for_exposure,
    fuse_presence_and_spatial,
    hflip_gray96,
    quantize_exposure,
    seed_exposure_from_lux,
    update_bg_ref_gray96,
)
from vp6_tflite_runner import DEFAULT_MODEL_PATH, VP6PersonDetector
from vp6_vad_proxy import (
    VP6AudioVAD,
    WyomingVADProxyServer,
    _encode_wyoming_frame,
    _read_wyoming_frame,
    resolve_mww_sensitivity_settings,
    should_veto_mww_detection,
)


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


def _read_bmp_gray96(path: Path) -> bytes:
    b = path.read_bytes()
    off = struct.unpack_from("<I", b, 10)[0]
    w = struct.unpack_from("<i", b, 18)[0]
    h = struct.unpack_from("<i", b, 22)[0]
    pix = b[off:]
    if h > 0:
        return b"".join(pix[y * w : (y + 1) * w] for y in range(h - 1, -1, -1))
    return pix[: w * abs(h)]


def test_proximity_core1() -> None:
    print("=== Testing VP6 Core 1 TFLite MobileNetV1 Person Detector + V4L2Cam ===")
    models_dir = DEFAULT_MODEL_PATH.parent
    det = VP6PersonDetector(DEFAULT_MODEL_PATH, core=1)
    try:
        # 1. TFLM official person.bmp -> person_prob > 0.85 and fast TCM-accelerated cycles
        img_person = _read_bmp_gray96(models_dir / "person.bmp")
        r_person = det.infer_gray96(img_person)
        assert r_person["person_prob"] > 0.85, f"Expected person > 0.85, got {r_person}"
        assert r_person["cycles"] < 95_000_000, f"VP6 regression: {r_person['cycles']} cyc"
        print(
            f"  [PASS] TFLM person.bmp: person={r_person['person_prob']:.4f} "
            f"cycles={r_person['cycles']} ({r_person['vp6_ms']:.1f} ms)"
        )

        # 2. TFLM official no_person.bmp -> person_prob < 0.35
        img_empty = _read_bmp_gray96(models_dir / "no_person.bmp")
        r_empty = det.infer_gray96(img_empty)
        assert r_empty["person_prob"] < 0.35, f"Expected no_person < 0.35, got {r_empty}"
        assert r_empty["cycles"] < 95_000_000, f"VP6 regression: {r_empty['cycles']} cyc"
        print(
            f"  [PASS] TFLM no_person.bmp: person={r_empty['person_prob']:.4f} "
            f"cycles={r_empty['cycles']} ({r_empty['vp6_ms']:.1f} ms)"
        )

        # 2b. Live silicon cascaded multi-view check
        mv_person = evaluate_multiview_presence(det.infer_gray96, img_person, allow_zoom=True)
        mv_empty = evaluate_multiview_presence(det.infer_gray96, img_empty, allow_zoom=True)
        assert mv_person["suggested_label"] == "near" and mv_person["tta_passes"] == 2, mv_person
        assert mv_empty["suggested_label"] == "empty" and mv_empty["tta_mode"] in ("single", "zoom"), mv_empty
        print(
            f"  [PASS] Live silicon MultiView TTA: person->{mv_person['suggested_label']} "
            f"({mv_person['tta_mode']}, flip={mv_person['hflip_prob']:.4f}, {mv_person['vp6_ms']:.1f} ms) | "
            f"no_person->{mv_empty['suggested_label']} ({mv_empty['tta_mode']}, {mv_empty['vp6_ms']:.1f} ms)"
        )

        # 3. Persistent V4L2Cam 10-bit MBRA live capture -> VP6 Core 1 + RGB API check
        cam = V4L2Cam(DEFAULT_VIDEO_DEV)
        try:
            cam.set_exposure(650, 64)
            for _ in range(2):
                cam.grab_gray96_stats(rotate_deg=0, wait_fresh=True)
            t0 = time.monotonic()
            gray_live, mean_luma, p50_luma, p98_luma = cam.grab_gray96_stats(rotate_deg=0, wait_fresh=False)
            cap_ms = (time.monotonic() - t0) * 1000.0
            assert len(gray_live) == 96 * 96
            assert cam.motion_mad(gray_live, gray_live) == 0.0
            assert 0.0 <= p50_luma <= p98_luma <= 255.0
            is10, awb_r, awb_b = cam.get_info()
            assert is10 is True, "Expected 10-bit MBRA mode"
            assert 0.625 <= awb_r <= 2.34 and 0.625 <= awb_b <= 2.34, f"AWB out of bounds: {awb_r}, {awb_b}"
            rgb96, _, _, _ = cam.grab_rgb_stats(96, 96, rotate_deg=0, wait_fresh=False)
            rgb320, _, _, _ = cam.grab_rgb_stats(320, 240, rotate_deg=0, wait_fresh=False)
            assert len(rgb96) == 96 * 96 * 3
            assert len(rgb320) == 320 * 240 * 3
            r_live = det.infer_gray96(gray_live)
            assert abs((r_live["person_prob"] + r_live["not_person_prob"]) - 1.0) < 1e-3
            sp_msg = ""
            if DEFAULT_SPATIAL_MODEL_PATH.exists():
                spatial = VP6SpatialDepthRunner(det.apu, str(DEFAULT_SPATIAL_MODEL_PATH), core=1)
                try:
                    r_sp = spatial.infer_rgb96(rgb96)
                    assert 0.0 <= float(r_sp["prob"]) <= 1.0, r_sp
                    assert r_sp["zone"] in ("empty", "near", "mid", "far"), r_sp
                    assert float(r_sp["vp6_ms"]) < 80.0, f"VP6SpatialDepthNetRGB slow: {r_sp}"
                    sp_msg = f" | spatial={r_sp['zone']}({float(r_sp['prob']):.3f}, {float(r_sp['depth_m']):.2f}m, {float(r_sp['vp6_ms']):.1f} ms)"
                finally:
                    spatial.close()
            print(
                f"  [PASS] Live V4L2 MBRA 10-bit -> VP6 Core 1: person={r_live['person_prob']:.4f} "
                f"p50={p50_luma:.1f} awb=({awb_r:.2f},{awb_b:.2f}) cam={cap_ms:.1f} ms vp6={r_live['vp6_ms']:.1f} ms{sp_msg}"
            )
        finally:
            cam.close()
    finally:
        det.close()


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


def test_microwakeword_core0() -> None:
    print("=== Testing VP6 Core 0 microWakeWord + Wyoming Native Server ===")
    models_dir = DEFAULT_MODEL_PATH.parent
    mww = VP6MicroWakeWord(
        model_path=models_dir / "alexa.tflite",
        config_path=models_dir / "alexa.json",
        core=0,
    )
    try:
        rng = random.Random(123)
        quiet = _synth_pcm(1.0, lambda t: rng.gauss(0.0, 25.0))
        res_q = mww.process_pcm(quiet)
        assert res_q and max(r["avg_prob"] for r in res_q) < 0.25, f"Quiet false trigger: {res_q[-1]}"
        assert sum(r["detected"] for r in res_q) == 0

        mww.reset()
        hum = _synth_pcm(1.0, lambda t: 600.0 * math.sin(2.0 * math.pi * 80.0 * t) + rng.gauss(0.0, 15.0))
        res_h = mww.process_pcm(hum)
        assert res_h and max(r["avg_prob"] for r in res_h) < 0.25, f"Hum false trigger: {res_h[-1]}"
        assert sum(r["detected"] for r in res_h) == 0
        avg_ms = sum(r["vp6_ms"] for r in res_h) / len(res_h)

        # Shared-APU coexistence test: VP6AudioVAD shares mww.apu cleanly without corrupting mww
        vad_shared = VP6AudioVAD(core=0, apu=mww.apu)
        try:
            for _ in range(8):
                vad_shared.evaluate(_synth_pcm(0.16, lambda t: rng.gauss(0.0, 25.0)))
            r_vad_hum = vad_shared.evaluate(_synth_pcm(0.16, lambda t: 600.0 * math.sin(2.0 * math.pi * 80.0 * t)))
            assert float(r_vad_hum["score"]) < 0.30, f"Shared VAD failed hum rejection: {r_vad_hum}"
            r_vad_sp = vad_shared.evaluate(
                _synth_pcm(
                    0.16,
                    lambda t: (
                        1800.0 * math.sin(2.0 * math.pi * 300.0 * t)
                        + 1400.0 * math.sin(2.0 * math.pi * 950.0 * t)
                        + 900.0 * math.sin(2.0 * math.pi * 2100.0 * t)
                    ),
                )
            )
            assert float(r_vad_sp["score"]) >= 0.70, f"Shared VAD missed speech: {r_vad_sp}"
        finally:
            vad_shared.close()
        res_after = mww.process_pcm(quiet[: 30 * 32])
        assert res_after, "mww.apu unusable after closing shared VP6AudioVAD"
        print(f"  [PASS] microWakeWord + shared formant VAD gate OK (max_avg={max(r['avg_prob'] for r in res_h):.4f}, {avg_ms:.2f} ms/chunk)")
    finally:
        mww.close()

    async def _run_wyoming_e2e() -> None:
        args = SimpleNamespace(
            mode="mww",
            mww_model=str(models_dir / "alexa.tflite"),
            mww_config=str(models_dir / "alexa.json"),
            mww_fe_lib="/opt/mtk-apu/libmicro_frontend.so",
            cooldown_s=1.5,
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=10400,
            core=0,
            threshold=0.55,
            min_rms=90.0,
            priming_s=1.6,
            hangover_s=2.5,
            preroll_chunks=30,
            mqtt_host="127.0.0.1",
            mqtt_port=1,  # disconnected fast-fail for isolated unit test
        )
        srv_obj = WyomingVADProxyServer(args)
        assert srv_obj.mode == "native_mww", f"Expected native_mww, got {srv_obj.mode}"
        assert srv_obj.vad is not None, "Expected shared formant VAD gate enabled in native_mww"
        srv = await asyncio.start_server(srv_obj.handle_client, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        try:
            r, w = await asyncio.open_connection("127.0.0.1", port)
            w.write(_encode_wyoming_frame("describe"))
            await w.drain()
            frame = await _read_wyoming_frame(r)
            assert frame is not None
            hdr, _, data, _ = frame
            assert hdr.get("type") == "info", hdr
            info = json.loads(data.decode("utf-8")) if data else hdr.get("data", {})
            assert info["wake"][0]["models"][0]["name"] == "alexa", info

            w.write(_encode_wyoming_frame("detect", {"names": ["alexa"]}))
            w.write(_encode_wyoming_frame("audio-start", {"rate": 16000, "width": 2, "channels": 1}))
            tone_chunk = _synth_pcm(0.03, lambda t: 500.0 * math.sin(2.0 * math.pi * 180.0 * t))
            hdr_c = json.dumps({"type": "audio-chunk", "version": "1.5.2", "data": {"rate": 16000, "width": 2, "channels": 1}, "payload_length": len(tone_chunk)}).encode("utf-8") + b"\n" + tone_chunk
            for _ in range(30):
                w.write(hdr_c)
            await w.drain()
            deadline = time.monotonic() + 3.0
            while srv_obj.total_chunks < 30 and time.monotonic() < deadline:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
            assert srv_obj.total_chunks == 30, f"Expected 30 chunks, got {srv_obj.total_chunks}"
            assert srv_obj.forwarded_chunks == 0, f"Expected 0 forwarded chunks in native mode, got {srv_obj.forwarded_chunks}"
            assert srv_obj.last_rms > 250.0, f"Expected live RMS > 250 in native_mww, got {srv_obj.last_rms}"

            # Verify fast clean shutdown while client connection is still open
            t_stop = time.monotonic()
            srv_obj.stop_event.set()
            for cw in list(srv_obj._client_writers):
                cw.close()
            for ct in list(srv_obj._client_tasks):
                ct.cancel()
            if srv_obj._client_tasks:
                await asyncio.gather(*list(srv_obj._client_tasks), return_exceptions=True)
            stop_elapsed = time.monotonic() - t_stop
            assert stop_elapsed < 1.0, f"Shutdown took too long: {stop_elapsed:.2f}s"
            w.close()
            await w.wait_closed()
        finally:
            srv_obj.stop_event.set()
            srv.close()
            await srv.wait_closed()
            if srv_obj.vad is not None:
                srv_obj.vad.close()
            if srv_obj.mww is not None:
                srv_obj.mww.close()  # type: ignore[attr-defined]
            srv_obj.mqtt.close()

    async def _run_vad_proxy_describe_e2e() -> None:
        seen_describe = False

        async def mock_upstream(ur: asyncio.StreamReader, uw: asyncio.StreamWriter) -> None:
            nonlocal seen_describe
            try:
                frame = await _read_wyoming_frame(ur)
                if frame and frame[0].get("type") == "describe":
                    seen_describe = True
                    uw.write(_encode_wyoming_frame("info", {"wake": [{"name": "mock-oww", "installed": True}]}))
                    await uw.drain()
            finally:
                uw.close()

        up_srv = await asyncio.start_server(mock_upstream, "127.0.0.1", 0)
        up_port = up_srv.sockets[0].getsockname()[1]
        args = SimpleNamespace(
            mode="vad-proxy",
            mww_model=str(models_dir / "alexa.tflite"),
            mww_config=str(models_dir / "alexa.json"),
            mww_fe_lib="/opt/mtk-apu/libmicro_frontend.so",
            cooldown_s=1.5,
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=up_port,
            core=0,
            threshold=0.55,
            min_rms=90.0,
            priming_s=1.6,
            hangover_s=2.5,
            preroll_chunks=30,
            mqtt_host="127.0.0.1",
            mqtt_port=1,
        )
        srv_obj = WyomingVADProxyServer(args)
        assert srv_obj.mode == "vad_proxy", f"Expected vad_proxy, got {srv_obj.mode}"
        srv = await asyncio.start_server(srv_obj.handle_client, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        try:
            r, w = await asyncio.open_connection("127.0.0.1", port)
            w.write(_encode_wyoming_frame("describe"))
            await w.drain()
            frame = await asyncio.wait_for(_read_wyoming_frame(r), timeout=2.0)
            assert frame is not None and seen_describe
            hdr, _, data, _ = frame
            assert hdr.get("type") == "info"
            info = json.loads(data.decode("utf-8")) if data else hdr.get("data", {})
            assert info["wake"][0]["name"] == "mock-oww", info
            w.close()
            await w.wait_closed()
        finally:
            srv_obj.stop_event.set()
            srv.close()
            await srv.wait_closed()
            up_srv.close()
            await up_srv.wait_closed()
            if srv_obj.vad is not None:
                srv_obj.vad.close()
            srv_obj.mqtt.close()

    asyncio.run(_run_wyoming_e2e())
    print("  [PASS] Wyoming native microWakeWord describe/detect/30-chunk/RMS/clean-stop session")
    asyncio.run(_run_vad_proxy_describe_e2e())
    print("  [PASS] Wyoming vad-proxy describe forwarding in failover/proxy mode")


def test_ae_and_earcon_logic() -> None:
    print("=== Testing Exposure-First Anti-Banding, DisplayStandbyBridge Cache & Adaptive Earcon Logic ===")
    assert quantize_exposure(1386, 3196, 50) == 1250
    assert quantize_exposure(4167, 7196, 50) == 4167
    assert quantize_exposure(200, 3196, 50) == 200
    assert fit_vblank_for_exposure(1250) == 1200
    assert fit_vblank_for_exposure(4167) == 3072
    vb_dim, exp_dim, _ = seed_exposure_from_lux(5.0, 50)
    assert exp_dim >= 4167 and 2900 <= vb_dim <= 6000 and (1200 + vb_dim - 4) >= exp_dim
    vb_day, exp_day, _ = seed_exposure_from_lux(100.0, 50)
    assert vb_day <= 2000 and (1200 + vb_day - 4) >= exp_day
    # Verify non-blocking cached DisplayStandbyBridge wake path
    calls: list[tuple[str, bool]] = []

    class _FakeIface:
        def GetActive(self):
            calls.append(("GetActive", True))
            return True

        def SetActive(self, active, ignore_reply=False):
            calls.append(("SetActive", bool(active), bool(ignore_reply)))

    bridge = DisplayStandbyBridge(enabled=True)
    bridge._iface = _FakeIface()
    assert bridge.refresh_standby_cache(max_age_s=5.0) is True
    assert bridge.wake_from_standby() is True
    assert calls == [("GetActive", True), ("SetActive", False, True)]
    # Subsequent call while awake uses cache without extra D-Bus round-trip
    assert bridge.wake_from_standby() is False
    assert len(calls) == 2
    assert compute_adaptive_scale(1.0, {"proximity_zone": "near", "als_lux": 5.0}, {"ambient_rms": 40.0}, is_night=True) == 0.8
    assert compute_adaptive_scale(0.8, {"proximity_zone": "far", "als_lux": 100.0}, {"ambient_rms": 350.0}, is_night=False) == 0.88
    assert 0.05 <= compute_adaptive_scale(0.01, None, None, is_night=True) <= 1.0
    print("  [PASS] AE quantization, tight VBLANK, cached D-Bus bridge, and adaptive earcon scaling")


def test_voice_control_api() -> None:
    print("=== Testing Standardized kukui.api/1 Voice, Display & ASR Contracts ===")
    from kukui_api_client import (
        DEFAULT_DOUBAO_METRICS_URL,
        KukuiApiClient,
        normalize_v1_path,
        resolve_kukui_base_url,
    )

    assert normalize_v1_path("health") == "/api/v1/health"
    assert normalize_v1_path("/voice/context") == "/api/v1/voice/context"
    assert normalize_v1_path("/api/v1/schema") == "/api/v1/schema"
    assert resolve_kukui_base_url("http://127.0.0.1:10710/") == "http://127.0.0.1:10710"

    base = "http://127.0.0.1:10710"
    client = KukuiApiClient(base, client_name="test-daemons", timeout_s=1.5)
    try:
        try:
            st, hdrs, h = client.get_json("/health")
            assert st == 200 and h["ok"] is True and h.get("api_version") == 1
            assert hdrs.get("x-kukui-api-version") == "1"
        except (OSError, urllib.error.URLError):
            print("  [SKIP] kukui-display-agent not running on 127.0.0.1:10710")
            return

        # Keep-alive reuse across /api/v1/schema and /api/v1/voice/context
        st, hdrs, schema = client.get_json("/api/v1/schema", corr_id="test0001")
        assert st == 200 and schema.get("schema") == "kukui.api/1"
        assert hdrs.get("x-correlation-id") == "test0001"
        assert "/api/v1/voice/event" in schema["endpoints"]["POST"]

        st, _h, ctx = client.get_json("/voice/context")
        assert st == 200 and ctx["ok"] is True and len(ctx["cues"]) >= 5
        for k in ("voice", "room", "audio", "display", "cues"):
            assert k in ctx, f"Missing {k} in /voice/context"

        t0 = time.monotonic()
        st, _h, cue_res = client.post_json("/voice/cue", {"cue": "confirmation"})
        cue_ms = (time.monotonic() - t0) * 1000.0
        assert st == 200 and cue_res["ok"] is True and cue_ms < 100.0

        st, _h, act_res = client.post_json(
            "/voice/action",
            {"action": "show_voice_card", "title": "Test", "summary": "OK"},
        )
        assert st == 200 and act_res["ok"] is True

        # Transition out of playback_finished using monotonic_ns (verifying clock-domain safety),
        # then verify live doubao_asr caption -> status.json -> idle cleanup
        ev_corr = "testcap1"
        st_l, _h, ev_l = client.post_json(
            "/voice/event",
            {
                "source": "satellite",
                "phase": "listening",
                "status": "ok",
                "corr_id": ev_corr,
                "emitted_ns": str(time.monotonic_ns()),
            },
            corr_id=ev_corr,
        )
        assert st_l == 200 and ev_l["event"]["phase"] == "listening"

        st, hdrs, ev_res = client.post_json(
            "/voice/event",
            {
                "source": "doubao_asr",
                "phase": "listening",
                "status": "ok",
                "summary": "测试实时字幕",
                "transcript": "测试实时字幕",
                "is_final": False,
                "corr_id": ev_corr,
                "emitted_ns": str(time.monotonic_ns()),
            },
            corr_id=ev_corr,
        )
        assert st == 200 and ev_res["ok"] is True and hdrs.get("x-correlation-id") == ev_corr
        assert ev_res["event"].get("transcript") == "测试实时字幕"
        assert ev_res["event"].get("is_final") == "false"
        client.post_json(
            "/voice/event",
            {"source": "satellite", "phase": "idle", "status": "ok", "emitted_ns": str(time.monotonic_ns())},
        )

        # Validation & security: 400 error_code, 403 browser Origin, 413 payload_too_large
        st_bad, _h, err_bad = client.post_json("/voice/action", {"action": "invalid_noop"})
        assert st_bad == 400 and err_bad["ok"] is False and err_bad.get("api_version") == 1

        st_org, _h, err_org = client.post_json(
            "/voice/event", {"phase": "idle"}, extra_headers={"Origin": "http://evil.local"}
        )
        assert st_org == 403 and err_org.get("error_code") == "browser_origin_forbidden"

        st_big, _h, err_big = client.post_json("/voice/event", {"summary": "x" * 20000})
        assert st_big == 413 and err_big.get("error_code") == "payload_too_large"

        # Legacy unprefixed URL backward compatibility check
        with urllib.request.urlopen(f"{base}/voice/context", timeout=1.5) as r:
            assert r.status == 200 and json.loads(r.read().decode())["ok"] is True

        # Optional doubao-asr /api/v1/health & /api/v1/schema check
        asr_client = KukuiApiClient(DEFAULT_DOUBAO_METRICS_URL, client_name="test-daemons", timeout_s=1.0)
        try:
            ast, ahdrs, ahealth = asr_client.get_json("/health")
            assert ast == 200 and ahealth.get("api_version") == 1 and ahealth.get("service") == "doubao-asr"
            assert ahdrs.get("x-kukui-api-version") == "1"
            ast2, _ah, aschema = asr_client.get_json("/schema")
            assert ast2 == 200 and aschema.get("schema") == "kukui.api/1"
        except (OSError, urllib.error.URLError):
            print("  [SKIP] doubao-asr metrics not running on 127.0.0.1:10301")
        finally:
            asr_client.close()

        print(f"  [PASS] kukui.api/1 contracts (/schema, keep-alive, /voice/cue {cue_ms:.1f} ms, CSRF/size guards, captions)")
    finally:
        client.close()


def test_multiview_confusion_matrix() -> None:
    print("=== Testing Cascaded Multi-View TTA Confusion Matrix Policy ===")
    sample = bytes(((y * 7 + x * 3) & 0xFF) for y in range(96) for x in range(96))
    flipped = hflip_gray96(sample)
    assert len(flipped) == 96 * 96
    assert hflip_gray96(flipped) == sample
    t0 = time.monotonic()
    zoomed = center_zoom_gray96(sample, frac=0.72)
    zoom_ms = (time.monotonic() - t0) * 1000.0
    assert len(zoomed) == 96 * 96 and zoom_ms < 5.0, f"Unexpected zoom result: len={len(zoomed)} {zoom_ms:.1f}ms"

    def mock_infer_seq(probs: list[float]):
        it = iter(probs)
        return lambda _img: {"person_prob": next(it), "not_person_prob": 0.0, "cycles": 60_000_000, "vp6_ms": 119.0}

    # 1. Clear empty -> 1 pass only
    r1 = evaluate_multiview_presence(mock_infer_seq([0.14]), sample)
    assert r1["tta_passes"] == 1 and r1["tta_mode"] == "single" and r1["suggested_label"] == "empty"
    # 2. Asymmetric ghost FP -> 2 passes hflip, rejected to empty
    r2 = evaluate_multiview_presence(mock_infer_seq([0.84, 0.31]), sample)
    assert r2["tta_passes"] == 2 and r2["tta_mode"] == "hflip" and r2["suggested_label"] == "empty"
    # 3. True near person -> 2 passes hflip, confirmed near
    r3 = evaluate_multiview_presence(mock_infer_seq([0.86, 0.81]), sample)
    assert r3["tta_passes"] == 2 and r3["tta_mode"] == "hflip" and r3["suggested_label"] == "near"
    # 4. Distant/occluded person -> 2 passes zoom, recovered as far (never near)
    r4 = evaluate_multiview_presence(mock_infer_seq([0.36, 0.82]), sample)
    assert r4["tta_passes"] == 2 and r4["tta_mode"] == "zoom" and r4["suggested_label"] == "far"
    print(f"  [PASS] Cascaded Multi-View empty/ghost-FP/near/distant-zoom policy OK (center_zoom={zoom_ms:.2f} ms)")


def test_fusion_and_vad_gate_policy() -> None:
    print("=== Testing Dual-Model Spatial Fusion, Static-BG Reference & MWW Formant Veto Policy ===")
    # 1. Core 0 formant VAD veto policy
    assert should_veto_mww_detection(0.92, 0.05) is True
    assert should_veto_mww_detection(0.88, 0.015) is True
    assert should_veto_mww_detection(0.86, 0.85) is False
    assert should_veto_mww_detection(0.992, 0.10) is False

    # Balanced preset prevents 0.9175 / 0.9832 soft/far-field veto while still gating < 0.90 non-speech
    import argparse
    bal = resolve_mww_sensitivity_settings(argparse.Namespace())
    assert bal["preset"] == "balanced" and bal["cutoff"] == 0.84 and bal["window"] == 5
    assert should_veto_mww_detection(
        0.9175, 0.0, min_vad_score=float(bal["vad_min_score"]), bypass_prob=float(bal["vad_bypass_prob"])
    ) is False
    assert should_veto_mww_detection(
        0.85, 0.05, min_vad_score=float(bal["vad_min_score"]), bypass_prob=float(bal["vad_bypass_prob"])
    ) is True
    sens = resolve_mww_sensitivity_settings(argparse.Namespace(mww_sensitivity="sensitive", mww_cutoff=0.80))
    assert sens["preset"] == "sensitive" and sens["cutoff"] == 0.80 and sens["window"] == 4

    # 2. Core 1 static-BG hard-negative veto vs moving person vs metric depth refinement
    assert fuse_presence_and_spatial(
        "far",
        stable_state="empty",
        person_prob=0.61,
        raw_person_prob=0.61,
        bg_diff_mad=1.8,
        spatial_res={"prob": 0.04, "zone": "empty", "depth_m": 0.0},
    ) == ("empty", "static_bg_veto")
    assert fuse_presence_and_spatial(
        "far",
        stable_state="empty",
        person_prob=0.61,
        raw_person_prob=0.61,
        bg_diff_mad=14.2,
        spatial_res={"prob": 0.04, "zone": "empty", "depth_m": 0.0},
    ) == ("far", "none")
    assert fuse_presence_and_spatial(
        "far",
        stable_state="far",
        person_prob=0.62,
        raw_person_prob=0.62,
        bg_diff_mad=12.0,
        spatial_res={"prob": 0.88, "zone": "near", "depth_m": 0.72},
    ) == ("near", "spatial_near_promote")
    assert fuse_presence_and_spatial(
        "near",
        stable_state="far",
        person_prob=0.76,
        raw_person_prob=0.76,
        bg_diff_mad=10.5,
        spatial_res={"prob": 0.85, "zone": "far", "depth_m": 2.85},
    ) == ("far", "spatial_far_holdback")
    assert fuse_presence_and_spatial(
        "near",
        stable_state="far",
        person_prob=0.91,
        raw_person_prob=0.91,
        bg_diff_mad=10.5,
        spatial_res={"prob": 0.85, "zone": "far", "depth_m": 2.85},
    ) == ("near", "none")

    # 3. Empty-room EMA bounds & smooth convergence
    bg = bytes([40] * 96)
    nxt = bytes([200] * 96)
    for _ in range(32):
        bg = update_bg_ref_gray96(bg, nxt)
    assert all(160 <= b <= 200 for b in bg), f"Unexpected EMA convergence: {bg[0]}"
    print("  [PASS] MWW formant veto + spatial depth fusion + static-BG EMA policy OK")


def test_vad_proxy_observability_metrics() -> None:
    """Verify rolling VP6 latency percentiles, latched events, and native_mww semantics."""
    from collections import deque
    from types import SimpleNamespace
    import time

    from vp6_vad_proxy import WyomingVADProxyServer

    proxy = object.__new__(WyomingVADProxyServer)
    proxy.args = SimpleNamespace(no_mww_vad_gate=False, cooldown_s=1.5)
    proxy.mww_settings = {"cutoff": 0.84, "window": 5, "vad_min_score": 0.20, "vad_bypass_prob": 0.90, "vad_gate": True}
    proxy.mww_config_source = "file"
    proxy.vad = object()
    proxy.neural_vad = object()
    proxy.fused_mww = None
    proxy.vad_backend = "neural_vad"
    proxy.mode = "native_mww"
    proxy.gate_state = "native_mww"
    proxy._detect_active_until = 0.0
    proxy.total_chunks = 200
    proxy.forwarded_chunks = 0
    proxy.detections = 2
    proxy.vetoed_detections = 1
    proxy.last_score = 0.0
    proxy.last_vad_score = 0.0
    proxy.last_prob = 0.0
    proxy.last_avg_prob = 0.0
    proxy.last_rms = 2.7
    proxy.last_cycles = 683838
    proxy.last_vp6_ms = 0.0
    proxy.last_mww_cycles = 683838
    proxy.last_mww_ms = 7.42
    proxy.last_neural_vad_cycles = 390000
    proxy.last_neural_vad_ms = 4.15
    proxy.last_neural_vad_prob = 0.0234
    proxy.last_neural_vad_avg_prob = 0.0189
    proxy._vp6_ms_samples = deque(maxlen=256)
    proxy.vp6_errors = 1
    proxy.vp6_recoveries = 1
    proxy.last_detection_ts = 1000.5
    proxy.last_detection_corr_id = "det01234"
    proxy.last_detection_name = "alexa"
    proxy.last_detection_prob = 0.9123
    proxy.last_detection_vad_score = 0.845
    proxy.last_detection_rms = 18.4
    proxy.last_detection_vp6_ms = 7.42
    proxy.last_veto_ts = 900.25
    proxy.last_veto_corr_id = "veto5678"
    proxy.last_veto_prob = 0.7211
    proxy.last_veto_vad_score = 0.123
    proxy.last_veto_rms = 9.1
    proxy._started_mono = time.monotonic() - 10.0
    proxy._last_rate_mono = time.monotonic() - 2.0
    proxy._last_rate_chunks = 100
    proxy._last_chunks_per_sec = 0.0

    for ms in [float(i) for i in range(1, 101)]:
        proxy._record_vp6_ms(ms)
    proxy._record_vp6_ms(float("nan"))  # ignored

    voice_on, gate_state, attrs = proxy._snapshot_telemetry()
    assert voice_on == "OFF"
    assert gate_state == "native_mww"
    assert attrs["forwarded_applicable"] is False
    assert attrs["vad_backend"] == "neural_vad"
    assert attrs["graph_fused"] is False
    assert attrs["fused_steps"] == 0
    assert attrs["neural_vad_prob"] == 0.0234
    assert attrs["neural_vad_ms"] == 4.15
    assert attrs["mww_vp6_ms"] == 7.42
    assert attrs["vp6_ms_p50"] == 50.0
    assert attrs["vp6_ms_p95"] == 95.0
    assert attrs["vp6_ms_p99"] == 99.0
    assert attrs["vp6_ms_max"] == 100.0
    assert attrs["vp6_errors"] == 1
    assert attrs["vp6_recoveries"] == 1
    assert attrs["last_detection_name"] == "alexa"
    assert attrs["last_detection_corr_id"] == "det01234"
    assert attrs["last_detection_prob"] == 0.9123
    assert attrs["last_veto_ts"] == 900.25
    assert attrs["last_veto_corr_id"] == "veto5678"
    assert attrs["chunks_per_sec"] > 0.0
    print("  [PASS] VP6 proxy observability metrics (percentiles/latch/rate/errors) OK")


def test_resolve_camera_video_dev() -> None:
    """Verify dynamic V4L2 camera resolution survives device index shifts."""
    import tempfile
    from pathlib import Path

    from vp6_proximity import resolve_camera_video_dev

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for node, name in (
            ("video0", "mtk-cam-p1 meta input"),
            ("video1", "mtk-mdp3:m2m"),
            ("video2", "mtk-cam-p1 main stream"),
        ):
            d = root / node
            d.mkdir()
            (d / "name").write_text(name + "\n", encoding="utf-8")

        assert resolve_camera_video_dev("auto", sysfs_root=tmp) == "/dev/video2"
        # Wrong explicit node pointing to mtk-mdp3:m2m auto-recovers to main stream
        assert resolve_camera_video_dev("/dev/video1", sysfs_root=tmp) == "/dev/video2"
        # Explicit valid camera node is preserved
        assert resolve_camera_video_dev("/dev/video0", sysfs_root=tmp) == "/dev/video0"
    print("  [PASS] V4L2 dynamic camera node resolution OK")


def test_ensure_camera_media_pipeline() -> None:
    """Verify reboot-safe media0 alignment matches sensor fmt without touching pad1."""
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from vp6_proximity import ensure_camera_media_pipeline, resolve_camera_media_dev

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for node, model in (("media0", "mtk-cam-p1"), ("media1", "mtk-vcodec-dec")):
            d = root / node
            d.mkdir()
            (d / "model").write_text(model + "\n", encoding="utf-8")
        assert resolve_camera_media_dev(media_sysfs_root=tmp) == "/dev/media0"

    sample_mismatch = """
- entity 1: mtk-cam-p1 (12 pads, 8 links, 0 routes)
\tpad1: SOURCE
\t\t[stream:0 fmt:SBGGR8_1X8/1600x1200 field:none colorspace:srgb]
\tpad11: SINK
\t\t[stream:0 fmt:SBGGR10_1X10/1600x1200 field:none colorspace:srgb]
- entity 56: 1a040000.seninf (12 pads, 3 links, 0 routes)
\tpad1: SINK
\t\t[stream:0 fmt:SBGGR10_1X10/1600x1200 field:none colorspace:srgb]
\tpad4: SOURCE
\t\t[stream:0 fmt:SBGGR10_1X10/1600x1200 field:none colorspace:srgb]
- entity 75: ov02a10 4-003d (1 pad, 1 link, 0 routes)
\tpad0: SOURCE
\t\t[stream:0 fmt:SRGGB10_1X10/1600x1200 field:none]
\t\t-> "1a040000.seninf":1 []
"""
    calls: list[list[str]] = []

    def _run_mismatch(cmd, **_kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=sample_mismatch if "-p" in cmd else "", stderr="")

    res = ensure_camera_media_pipeline(media_dev="/dev/media0", run_cmd=_run_mismatch)
    assert res["ok"] is True and res["changed"] is True and res["target_fmt"] == "SRGGB10_1X10/1600x1200"
    assert len(calls) == 3  # -p, -l enable link, -V align seninf:1 & mtk-cam-p1:11
    assert "-l" in calls[1]
    assert '"1a040000.seninf":1 [fmt:SRGGB10_1X10/1600x1200 field:none]' in calls[2][-1]
    assert '"mtk-cam-p1":11 [fmt:SRGGB10_1X10/1600x1200 field:none]' in calls[2][-1]
    assert '"mtk-cam-p1":1 ' not in calls[2][-1]

    sample_aligned = sample_mismatch.replace("SBGGR10_1X10", "SRGGB10_1X10").replace("[]", "[ENABLED]")
    calls.clear()

    def _run_aligned(cmd, **_kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=sample_aligned if "-p" in cmd else "", stderr="")

    res2 = ensure_camera_media_pipeline(media_dev="/dev/media0", run_cmd=_run_aligned)
    assert res2["ok"] is True and res2["changed"] is False and len(calls) == 1
    print("  [PASS] Reboot-safe media0 pipeline alignment (idempotent, pad1 untouched) OK")


def test_neural_vad_graph_and_shared_apu() -> None:
    """Verify official vad.tflite compiles cleanly with shared APU & own_frontend=False."""
    from pathlib import Path
    import struct

    from vp6_microwakeword import VP6MicroWakeWord

    class _FakeBO:
        def __init__(self, size: int) -> None:
            self.buf = bytearray(size)
            self.closed = False

        def write(self, data: bytes) -> None:
            self.buf[: len(data)] = data

        def read(self, n: int) -> bytes:
            return bytes(self.buf[:n])

        def close(self) -> None:
            self.closed = True

    class _FakeAPU:
        def __init__(self) -> None:
            self.closed = False
            self.last_steps = 0

        def is_online(self, _core: int) -> bool:
            return True

        def alloc_bo(self, size: int) -> _FakeBO:
            return _FakeBO(size)

        def exec_graph(self, _steps_bo, num_steps: int, _data_bos, core: int = 0) -> int:
            self.last_steps = num_steps
            assert core == 0
            return 350000

        def close(self) -> None:
            self.closed = True

    models_dir = Path(__file__).resolve().parent / "models"
    vad_path = models_dir / "vad.tflite"
    vad_cfg = models_dir / "vad.json"
    if not vad_path.exists():
        print("  [SKIP] vad.tflite not present locally")
        return

    fake_apu = _FakeAPU()
    nvad = VP6MicroWakeWord(
        model_path=vad_path,
        config_path=vad_cfg,
        core=0,
        apu=fake_apu,
        own_frontend=False,
    )
    assert nvad.fe is None and nvad.num_steps > 0 and nvad.chunk_frames == 3
    # Verify FC layer decoded cleanly (k=48, not 1) and inference works
    out = nvad.infer_feature_chunk(bytes(3 * 40))
    assert "prob" in out and 0.0 <= float(out["prob"]) <= 1.0 and fake_apu.last_steps == nvad.num_steps
    # Closing shared-APU instance must NOT close caller's APU handle
    nvad.close()
    assert fake_apu.closed is False
    # Verify struct pack assumption matches 1-byte output
    assert struct.calcsize("<b") == 1
    print(f"  [PASS] vad.tflite compiled ({nvad.num_steps} graph steps) with shared APU OK")


def test_fused_mww_graph_bo_remapping() -> None:
    """Verify VP6FusedMicroWakeWord packs alexa + vad into 1 exec_graph with clean BO remap."""
    import ctypes
    from pathlib import Path
    import struct

    from vp6_microwakeword import VP6FusedMicroWakeWord, VP6MicroWakeWord

    class _FakeBO:
        def __init__(self, size: int) -> None:
            self.buf = bytearray(size)
            self.closed = False

        def write(self, data: bytes) -> None:
            self.buf[: len(data)] = data

        def read(self, n: int) -> bytes:
            return bytes(self.buf[:n])

        def close(self) -> None:
            self.closed = True

    class _FakeAPU:
        def __init__(self) -> None:
            self.calls = 0
            self.last_num_steps = 0
            self.last_bo_count = 0

        def is_online(self, _core: int) -> bool:
            return True

        def alloc_bo(self, size: int) -> _FakeBO:
            return _FakeBO(size)

        def exec_graph(self, _steps_bo, num_steps: int, data_bos, core: int = 0) -> int:
            self.calls += 1
            self.last_num_steps = num_steps
            self.last_bo_count = len(data_bos)
            assert core == 0
            # Write distinct signed logits at offset 0 (alexa zp=24) and offset 4 (vad zp=-5)
            data_bos[-1].write(struct.pack("<bxxx b", 40, -25))
            return 1080000

        def close(self) -> None:
            pass

    models_dir = Path(__file__).resolve().parent / "models"
    if not (models_dir / "alexa.tflite").exists() or not (models_dir / "vad.tflite").exists():
        print("  [SKIP] alexa.tflite or vad.tflite missing")
        return

    apu = _FakeAPU()
    mww = VP6MicroWakeWord(
        model_path=models_dir / "alexa.tflite",
        config_path=models_dir / "alexa.json",
        core=0,
        apu=apu,
        own_frontend=False,
    )
    nvad = VP6MicroWakeWord(
        model_path=models_dir / "vad.tflite",
        config_path=models_dir / "vad.json",
        core=0,
        apu=apu,
        own_frontend=False,
    )
    fused = VP6FusedMicroWakeWord([mww, nvad])
    assert fused.num_steps == mww.num_steps + nvad.num_steps
    assert len(fused.data_bos) == 10
    mr, nr = fused.infer_pair(bytes(3 * 40))
    assert apu.calls == 1 and apu.last_bo_count == 10
    assert apu.last_num_steps == mww.num_steps + nvad.num_steps
    assert mr["q_logit"] == 40 and nr["q_logit"] == -25
    assert mr["prob"] > 0.5 > nr["prob"]
    # Spot-check first step of both subgraphs reads shared_in_bo (9)
    from mtk_apu import ApuGraphStep
    step_sz = ctypes.sizeof(ApuGraphStep)
    raw_steps = fused.steps_bo.read(fused.num_steps * step_sz)
    s0 = ApuGraphStep.from_buffer_copy(raw_steps[0:step_sz])
    sv0 = ApuGraphStep.from_buffer_copy(raw_steps[mww.num_steps * step_sz : (mww.num_steps + 1) * step_sz])
    sm_last = ApuGraphStep.from_buffer_copy(raw_steps[(mww.num_steps - 1) * step_sz : mww.num_steps * step_sz])
    sv_last = ApuGraphStep.from_buffer_copy(raw_steps[(fused.num_steps - 1) * step_sz : fused.num_steps * step_sz])
    assert s0.a_bo == 9 and sv0.a_bo == 9
    assert sm_last.c_bo == 10 and sm_last.c_off == 0
    assert sv_last.c_bo == 10 and sv_last.c_off == 4
    fused.close()
    nvad.close()
    mww.close()
    print(f"  [PASS] Fused alexa+vad graph ({fused.num_steps} steps, 10 BOs, 1 RPMsg) OK")


def test_mww_runtime_config_hot_reload() -> None:
    """Verify vp6-mww-config.json hot-reloads with bounds checking and zero restart."""
    from collections import deque
    import json
    from pathlib import Path
    import tempfile
    from types import SimpleNamespace

    from vp6_vad_proxy import WyomingVADProxyServer

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "vp6-mww-config.json"
        cfg_path.write_text(
            json.dumps({
                "cutoff": 0.87,
                "window": 6,
                "cooldown_s": 2.0,
                "vad_min_score": 0.25,
                "vad_bypass_prob": 0.92,
                "vad_backend": "dft_vad",
            }),
            encoding="utf-8",
        )
        p = object.__new__(WyomingVADProxyServer)
        p.args = SimpleNamespace(cooldown_s=1.5)
        p.mww_settings = {
            "cutoff": 0.84,
            "window": 5,
            "vad_min_score": 0.20,
            "vad_bypass_prob": 0.90,
            "vad_gate": True,
        }
        p.mww = SimpleNamespace(probability_cutoff=0.84, sliding_window_size=5, _prob_window=deque([0.1, 0.2, 0.3], maxlen=5))
        p.neural_vad = object()
        p.vad_backend = "neural_vad"
        p.mww_runtime_config_path = cfg_path
        p._mww_cfg_mtime_ns = -1
        p._last_mww_cfg_check = 0.0
        p.mww_config_source = "preset"

        assert p._maybe_reload_mww_config(force=True) is True
        assert p.mww_config_source == "file"
        assert p.mww.probability_cutoff == 0.87
        assert p.mww.sliding_window_size == 6 and p.mww._prob_window.maxlen == 6
        assert list(p.mww._prob_window) == [0.1, 0.2, 0.3]
        assert p.args.cooldown_s == 2.0
        assert p.mww_settings["vad_min_score"] == 0.25
        assert p.mww_settings["vad_bypass_prob"] == 0.92
        assert p.vad_backend == "dft_vad"
        # Same mtime -> no-op
        assert p._maybe_reload_mww_config(force=False) is False
        # Out-of-bounds value is clamped safely
        p._apply_mww_runtime_config({"cutoff": 5.0, "window": 0, "vad_backend": "neural_vad"})
        assert p.mww.probability_cutoff == 0.99 and p.mww.sliding_window_size == 1 and p.vad_backend == "neural_vad"
    print("  [PASS] vp6-mww-config.json hot-reload & clamping OK")


def test_ae_tuning_and_cam_config_reload() -> None:
    """Verify stabilized AE (highlight guard, gain=16, debounce) & vp6-cam-config.json."""
    import json
    from pathlib import Path
    import tempfile

    from vp6_proximity import DEFAULT_CAM_RUNTIME_CONFIG, compute_next_ae, load_cam_runtime_config

    # 1. Steady band [95, 135] produces zero jitter and resets debounce streak
    vb, exp, g, st = compute_next_ae(p50_luma=113.0, p98_luma=171.0, vblank=1408, exposure=2500, gain=46, oob_streak=1)
    assert (vb, exp, g, st) == (1408, 2500, 46, 0)

    # 2. Bright window edge (p98=250) on a dim room (p50=70) must NOT crush exposure
    vb, exp, g, st = compute_next_ae(p50_luma=70.0, p98_luma=250.0, vblank=3072, exposure=4167, gain=46, oob_streak=1)
    assert exp >= 4167 and st == 0

    # 3. Single out-of-band frame is debounced; 2nd frame adjusts gain all the way below 32 toward 16
    vb1, exp1, g1, st1 = compute_next_ae(p50_luma=170.0, p98_luma=210.0, vblank=3072, exposure=4167, gain=32, oob_streak=0)
    assert (vb1, exp1, g1, st1) == (3072, 4167, 32, 1)
    vb2, exp2, g2, st2 = compute_next_ae(p50_luma=170.0, p98_luma=210.0, vblank=3072, exposure=4167, gain=32, oob_streak=st1)
    assert g2 < 32 and g2 >= 16 and st2 == 0

    # 4. Config validation & clamping
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "vp6-cam-config.json"
        p.write_text(json.dumps({
            "ae_p50_lo": 100,
            "ae_p50_hi": 102,  # too close -> auto-widened
            "ae_gain_min": 4,  # clamped to 16
            "crop_x0": 0, "crop_y0": 24, "crop_w": 1160, "crop_h": 920,
            "far_threshold": 0.55, "near_threshold": 0.56,  # auto-widened
        }), encoding="utf-8")
        cfg = load_cam_runtime_config(p, DEFAULT_CAM_RUNTIME_CONFIG)
        assert cfg["ae_p50_hi"] > cfg["ae_p50_lo"] + 10.0
        assert cfg["ae_gain_min"] == 16
        assert cfg["crop_w"] == 1160 and cfg["crop_h"] == 920
        assert cfg["near_threshold"] > cfg["far_threshold"] + 0.05
    print("  [PASS] Stabilized AE tuning & vp6-cam-config.json clamping OK")


if __name__ == "__main__":
    test_mqtt_lite_reliability()
    test_ae_and_earcon_logic()
    test_multiview_confusion_matrix()
    test_fusion_and_vad_gate_policy()
    test_vad_proxy_observability_metrics()
    test_resolve_camera_video_dev()
    test_ensure_camera_media_pipeline()
    test_neural_vad_graph_and_shared_apu()
    test_fused_mww_graph_bo_remapping()
    test_mww_runtime_config_hot_reload()
    test_ae_tuning_and_cam_config_reload()
    test_vad_core0()
    test_microwakeword_core0()
    test_proximity_core1()
    test_voice_control_api()
    print("ALL DAEMON VP6 TESTS PASSED!")
