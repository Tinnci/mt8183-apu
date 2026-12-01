# MT8183 Dual-Core Vision P6 NPU/APU Stack

Open-source bare-metal Xtensa LX7 Vision P6 (`MVPU6_0226`) firmware, Linux 6.18 kernel drivers (`mtk_apu_rproc`, `drm_apu`, M4U/power-domain integration), `libmtk_apu.so` userspace runtime, and production Home Assistant Edge-AI daemons for **MediaTek MT8183** on the **Lenovo Chromebook Duet (`google,krane-sku0`)** running **Nura / postmarketOS**.

> **AI Assistance & Upstream Policy Notice**
>
> This project, kernel forward-port, firmware, and documentation were developed with **generative AI assistance**.
> - **Do NOT submit these patches to Nura (`gitlab.nura.eco/nura/pmaports`)**: Nura strictly prohibits contributions created in full or in part with generative AI (see Nura's [AI Policy](https://docs.nura.eco/policies-and-processes/development/ai-policy.html)). Keep kernel packages strictly for **local / personal builds**.
> - Linux mainline (`Documentation/process/coding-assistants.rst`) permits AI-assisted code only when a human submitter personally reviews, understands, tests, certifies real-name DCO `Signed-off-by:`, and takes full responsibility for maintainer review.

---

## Verified Hardware Architecture (`MVPU6_0226` on `google,krane-sku0`)

- **Dual 525 MHz Cadence Tensilica Vision P6 DSP Cores**:
  - Core 0: `19180000.apu` (`remoteproc1`, SRAM `0x60000000`, `apu0.elf`, `rpmsg-mt8183-apu0`)
  - Core 1: `19280000.apu` (`remoteproc2`, SRAM `0x68000000`, `apu1.elf`, `rpmsg-mt8183-apu1`)
- **Xtensa LX7 MPU + L1 I-Cache**:
  - 16-entry foreground MPU (`MPUENB = 0x0000f000`) programmed monotonically with `MEMCTL = 0x00fc0000` (L1 I-Cache ways enabled on `[SRAM_BASE + 0x1000, SRAM_BASE + 0x200000)`; D-Cache ways disabled so `.resource_table`, vrings, `vdev0buffer`, `trace0`, GEM buffers, and local TCM stay 100% coherent without manual D-Cache maintenance).
- **256 KiB 1-Cycle Local TCM (`0x7ff00000..0x7ff3ffff`)**:
  - Verified on live silicon (`TCM 256rd_cyc`: `61,332` uncached -> `2,303` cycles with L1 I-Cache active).
  - Lower 120 KiB (`0x7ff00000..0x7ff1dfff`) holds operand/accumulator tiles for `GEMM_I8` (`TM=32, TN=32, TK=256`, unroll-4 `tcm_dot_2x2`, outlined register-only `requant_one_i8_clamp`), `CONV2D_I8`, `DEPTHWISE_CONV2D_I8` (with interior `3×3` channel fast path), and `GEMM_F32`; `0x7ff1e000..0x7ff1ffff` provides an 8 KiB **1-cycle TCM stack** (`apu_call_on_stack`); upper 128 KiB (`0x7ff20000..0x7ff3ffff`) hosts `APU_GRAPH_FLAG_TCM_PINGPONG` activation buffers (`<= 64 KiB`).
- **Batched Graph Engine (`APU_CMD_EXEC_GRAPH` `0x15U`)**:
  - Executes multi-layer INT8 neural networks in a single Virtio RPMsg round-trip (`GEMM_I8`, `CONV2D_I8`, `DEPTHWISE_CONV2D_I8`, `AVGPOOL_I8`, `SHIFT_CONCAT_I8`) using persistent IOMMU-mapped DMA buffers (`APUBuffer` / `mtk_apu_bo_t`) with optional TCM ping-pong.
  - Supports exact TFLite per-channel Q31 fixed-point requantization (`APU_GEMM_FLAG_PER_CHANNEL`) and in-place streaming ring-buffer updates (`SHIFT_CONCAT_I8`).
- **Linux DRM / IOMMU Integration (`/dev/dri/renderD129`)**:
  - Forward-ported BayLibre `drm/apu` (`apu-drm`, GEM DMA allocations mapped into shared M4U IOVA range `0x70000000..0x7effffff`) and `mtk_apu_rproc`.
  - Paired kernel patchset `0005`–`0009` + `APKBUILD` (`linux-postmarketos-mediatek-mt81` `6.18.36-r9`) lives in [`Tinnci/mt8183-isp50-port`](https://github.com/Tinnci/mt8183-isp50-port).

---

## Live Silicon Benchmarks (`google,krane-sku0`, Linux `6.18.36-mt81`)

| Workload | Baseline (`mull`, uncached I-fetch) | Optimized (`I-Cache` + `TCM` + `EXEC_GRAPH`) | Accuracy vs Reference |
| --- | --- | --- | --- |
| `GEMM_I8` 64x64x64 | ~196M cyc / ~376 ms | **~8.3M cyc / 17–26 ms** | Bit-exact |
| `CONV2D_I8` 16x16x8 -> 16x16x16 (3x3) | ~295M cyc / ~567 ms | **~11.2M cyc / 23–30 ms** | Bit-exact |
| `GEMM_F32` 32x32x32 | ~475M cyc / ~912 ms | **~25.6M cyc / 55–56 ms** | `max_err = 0` |
| `mtk-apu-test` concurrent dual-core batch | 1,936.44 ms *(3,660 ms w/o `mull`)* | **96–112 ms** | All checks pass |
| `bench_nn.py` 8x 3-layer CNN+MLP (406k MACs/frame) | — | **639.79 ms (1C) -> 333.29 ms (2C), 9.75 MOPS (1.92x)** | Bit-exact INT8, `softmax max_err = 1.49e-09` |
| **VP6 Core 0 `microWakeWord` (`alexa.tflite`, 30 ms chunk)** | — (host `openWakeWord`: `34.5%` CPU) | **~3.1M cyc / 9.1–11.6 ms/chunk (~0.33x RT), `wakeword` container `0.00%` CPU** | Bit-exact (`max_abs_qdiff = 0`), Alexa `0.9998–1.0000` vs neg `0.0003–0.0013` |
| **VP6 Core 1 `person_detect.tflite` (MobileNetV1 INT8 96x96)** | `~395M cyc / ~755 ms` *(prior DRAM-stack graph)* | **82.1M cyc / 156.3 ms** (`TCM_PINGPONG` + TCM stack, **`4.81x`**) | Bit-exact TFLite: `person.bmp = 0.9408`, `no_person.bmp = 0.2711` |
| **VP6 Core 1 `VP6SpatialDepthNetRGB` (`96x96x3 -> 12x12x5` INT8)** | — | **45.8M cyc / 87.2 ms (`10.78 FPS`)** (`TCM_PINGPONG`) | Bit-exact (`max_abs_qdiff = 0`), `F1 = 0.9825`, `zone_acc = 94.5%` |

---

## Repository Layout

- `firmware/` — Bare-metal Xtensa LX7 firmware (`start.S`, `linker.ld.in`, `mpu.c`, `virtio_rpmsg.c`, `rsc_table.c`, `ops.c`, `trace.c`, `main.c`) producing `apu0.elf` and `apu1.elf`.
- `kernel/` — Linux 6.18 `mtk_apu_rproc.c`, `drm_apu/`, and `gen_patches.py` (which exports patches `0006`–`0009` into `mt8183-isp50-port/patches/`).
- `userspace/` — C library `libmtk_apu.so`, `mtk-apu-test`, Python `ctypes` wrapper (`mtk_apu.py`), and 3-layer INT8 CNN+MLP benchmark (`bench_nn.py`).
- `daemons/` — Production Home Assistant Edge-AI & Voice-First stack:
  - `vp6_microwakeword.py` & `micro_fe_wrap.c` — Native ESPHome `microWakeWord` v2 (`alexa.tflite`) on VP6 Core 0 + TFLM `libmicro_frontend.so` (`rhasspy/pymicro-features`).
  - `vp6_vad_proxy.py` — Wyoming wake/VAD server on `:10401` running native VP6 Core 0 `microWakeWord` by default (`--mode auto|mww|vad-proxy`), with automatic hot-standby failover to `:10400` (`wyoming-openwakeword`), atomic `/run/user/10000/vp6-vad.json` state, and MQTT LWT/Discovery.
  - `vp6_tflite_runner.py`, `v4l2_cam.c`, & `vp6_proximity.py` — Persistent `V4L2Cam` (`/dev/video1` `ov02a10` **10-bit `MBRA` `RGGB`** + ARM64 NEON + highlight-excluded ALS-anchored AWB + sRGB/LSC/CLAHE + adaptive `VBLANK`/50–60 Hz anti-banding + upright `0°` / accelerometer auto-rotation), event-driven burst confirmation (`~463 ms`), `/run/user/10000/vp6-sensors.json` snapshot, optional `--spatial-model`, and `ha-shell` Far StandBy <-> Interactive Bento D-Bus control.
  - `earcon_engine.py` — Preloaded RAM WAV player & PID-targeted `< 15 ms` barge-in helper powering `kukui-display-agent` (`GET /voice/context`, `POST /voice/cue`, `POST /voice/action`).
  - `mqtt_lite.py` — Zero-dependency MQTT 3.1.1 client with LWT, keepalive, and reconnect callbacks.
  - `ha_health.py` — Unified appliance health checker (`--json`, systemd system/user failed units, 5 Docker containers `RestartPolicy=always`, VP6 remoteproc + `iommu` fault check, TCP ports, EC CV AC-bypass / sustain charge limit, `/boot` `ro` mount, HA HTTP `200`).
  - `test_daemons.py` & `Makefile` — Automated acceptance suite and shared-library build rules (`libv4l2_cam.so`, `libmicro_frontend.so`).
  - `models/` — `alexa.tflite`, `alexa.json`, `person_detect.tflite`, `person.bmp`, `no_person.bmp`, `vp6_multitask_rgb_model.json`, `vp6_multitask_rgb_weights.bin`.
- `tools/presence_eval/` — Apple Silicon MPS multi-task training & live silicon benchmarking scripts (`train_multitask_vp6.py`, `train_multitask_rgb_vp6.py`, `bench_multitask_vp6.py`, `bench_multitask_rgb_vp6.py`, `gen_synth_dataset.py`, `eval_presence.py`, `tflite_int8_sim.py`).
- `systemd/` — System units/scripts (`mtk-apu-ctl`, `mtk-apu.service`, `kukui-charge-limit`, `kukui-charge-limit.service`, `kukui-charge-limit-enforce.{service,timer}`, `nftables-inet-filter.nft`, `nftables-no-global-flush.conf`) and user units/drop-ins (`vp6-vad-proxy.service`, `vp6-proximity.service`, `wyoming-satellite-vp6-vad.conf`, `kukui-display-agent-reliability.conf`).

---

## Live Home Assistant Integration (`daemons/`)

1. **VP6 Core 0 Native `microWakeWord` & Hot-Standby Wyoming Proxy (`daemons/vp6_vad_proxy.py`, `daemons/vp6_microwakeword.py`)**:
   - Processes 16 kHz mono audio directly via `libmicro_frontend.so` -> single-call `APU_CMD_EXEC_GRAPH` (`alexa.tflite`, `cutoff = 0.90`, `sliding_window_size = 5`) on VP6 Core 0, emitting Wyoming `detection` events directly to `wyoming-satellite`.
   - Cuts `wyoming-openwakeword` (`wakeword` container) CPU from `34.46%` to **`0.00%`** while keeping `:10400` online for instant automatic hot-standby failover.
2. **VP6 Core 1 2-FPS Front-Camera `MobileNetV1` Person Proximity (`daemons/vp6_proximity.py`, `daemons/vp6_tflite_runner.py`)**:
   - Captures persistent `ov02a10` frames via `libv4l2_cam.so` (`v4l2_cam.c`) with ambient-light-sensor closed-loop exposure control and classifies room occupancy (`empty` / `far` / `near`) via batched `person_detect.tflite` on VP6 Core 1.
   - Controls `ha-shell` Far StandBy <-> Interactive Bento over `org.gnome.ScreenSaver` session D-Bus and publishes MQTT Discovery entities (`binary_sensor.kukui_mt8183_vp6_npu_kukui_vp6_visual_presence`, `sensor.kukui_mt8183_vp6_npu_kukui_vp6_proximity`, `binary_sensor.kukui_mt8183_vp6_npu_kukui_vp6_voice_activity`, `sensor.kukui_mt8183_vp6_npu_kukui_vp6_vad_gate`).

---

## Building & Deploying

### 1. Kernel Patches (`0005`–`0009`)

Apply `patches/0005`–`0009` and `config/krane-apu.config` from [`Tinnci/mt8183-isp50-port`](https://github.com/Tinnci/mt8183-isp50-port), or regenerate `0006`–`0009` from `kernel/`:

```bash
PATCH_DIR=/path/to/mt8183-isp50-port/patches python3 kernel/gen_patches.py
```

### 2. Xtensa VP6 Firmware (`apu0.elf`, `apu1.elf`)

Using Zephyr's `xtensa-sample_controller_zephyr-elf` toolchain (or override `TOOLCHAIN=...`):

```bash
make -C firmware clean verify TOOLCHAIN=/path/to/xtensa-sample_controller_zephyr-elf-
sudo mkdir -p /lib/firmware/mediatek/mt8183
sudo cp firmware/build/apu0.elf firmware/build/apu1.elf /lib/firmware/mediatek/mt8183/
```

### 3. Userspace Library, Daemon Shared Libraries & Tests

On the target MT8183 Linux device (requires `libdrm` headers and `g++` for `libmicro_frontend.so`):

```bash
make -C userspace
git clone --depth 1 https://github.com/rhasspy/pymicro-features.git /tmp/pymicro-features
make -C daemons libv4l2_cam.so libmicro_frontend.so PYMICRO_DIR=/tmp/pymicro-features

# Install runtime & verify
sudo mkdir -p /opt/mtk-apu/models
sudo cp userspace/libmtk_apu.so userspace/mtk_apu.py daemons/*.py daemons/*.so /opt/mtk-apu/
sudo cp daemons/models/* /opt/mtk-apu/models/
python3 /opt/mtk-apu/test_daemons.py   # pause vp6-proximity.service briefly if /dev/video1 is busy
python3 /opt/mtk-apu/ha_health.py
```

### 4. Systemd Auto-Boot & Appliance Hardening

```bash
# Core VP6 boot + EC 3960 mV CV AC-bypass limit (with 20–75% sustain backstop + 5m enforce timer)
sudo install -Dm755 systemd/mtk-apu-ctl /usr/local/sbin/mtk-apu-ctl
sudo install -Dm644 systemd/mtk-apu.service /etc/systemd/system/mtk-apu.service
sudo install -Dm755 systemd/kukui-charge-limit /usr/local/sbin/kukui-charge-limit
sudo install -Dm644 systemd/kukui-charge-limit.service /etc/systemd/system/kukui-charge-limit.service
sudo install -Dm644 systemd/kukui-charge-limit-enforce.service /etc/systemd/system/kukui-charge-limit-enforce.service
sudo install -Dm644 systemd/kukui-charge-limit-enforce.timer /etc/systemd/system/kukui-charge-limit-enforce.timer

# Non-global-flush nftables firewall (preserves Docker ip/ip6 iptables chains)
sudo install -Dm644 systemd/nftables-inet-filter.nft /etc/nftables.nft
sudo install -Dm644 systemd/nftables-no-global-flush.conf /etc/systemd/system/nftables.service.d/10-no-global-flush.conf

sudo systemctl daemon-reload
sudo systemctl enable --now mtk-apu.service kukui-charge-limit.service kukui-charge-limit-enforce.timer nftables.service

# User services
mkdir -p ~/.config/systemd/user/wyoming-satellite.service.d ~/.config/systemd/user/kukui-display-agent.service.d
cp systemd/vp6-vad-proxy.service systemd/vp6-proximity.service ~/.config/systemd/user/
cp systemd/wyoming-satellite-vp6-vad.conf ~/.config/systemd/user/wyoming-satellite.service.d/10-vp6-vad.conf
cp systemd/kukui-display-agent-reliability.conf ~/.config/systemd/user/kukui-display-agent.service.d/80-reliability.conf
systemctl --user daemon-reload
systemctl --user enable --now vp6-vad-proxy.service vp6-proximity.service
```

---

## Known Limitations

- **No Vision P6 512-bit Vector SIMD**: Without Cadence's proprietary `MVPU6_0226` TIE SDK/`xt-clang` license, open-source builds target the base Xtensa LX7 scalar ALU + hardware `mull`/`mul16s`/`mul16u`/`min`/`max` + L1 I-Cache + 256 KiB 1-cycle TCM.
- **RPMsg `poll_fallback=1`**: On MT8183, VP6 writes to `0x19180000`/`0x19280000` control registers traverse the M4U IOMMU (`larb=2/3 port=0`) rather than a bypass APB bus, so `mtk_apu_rproc` drives Virtio RPMsg completion via `poll_fallback=1`. Because `APU_CMD_EXEC_GRAPH` batches entire neural networks into a single RPMsg round-trip per inference, polling overhead stays negligible across reboots and `stop`/`start` cycles.

---

## License & Credits

- **License**: `GPL-2.0-only` (see [`LICENSE`](LICENSE)).
- **Original kernel drivers**: BayLibre SAS (`drm/apu` & `mtk_apu_rproc`, `Copyright (C) 2020 BayLibre SAS`).
