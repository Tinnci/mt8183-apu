# MT8183 Dual-Core Vision P6 NPU/APU Stack

Open-source bare-metal Xtensa LX7 Vision P6 (`MVPU6_0226`) firmware, Linux 6.18 kernel drivers (`mtk_apu_rproc`, `drm_apu`, M4U/power-domain integration), `libmtk_apu.so` userspace runtime, and Python neural-network benchmark suite for **MediaTek MT8183** on the **Lenovo Chromebook Duet (`google,krane-sku0`)** running **Nura / postmarketOS**.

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
  - Verified on live silicon (`TCM 256rd_cyc`: `61,332` uncached → `2,303` cycles with L1 I-Cache active).
  - Used for `GEMM_I8`, `CONV2D_I8`, and `GEMM_F32` scratchpad tiling alongside a zero-spill 2×2 `mul16s` micro-kernel (`tcm_dot_2x2`), 4-`mul16u` `umul64_32x32`, hardware `min`/`max`, and 32-bit packed DRAM access.
- **Linux DRM / IOMMU Integration (`/dev/dri/renderD129`)**:
  - Forward-ported BayLibre `drm/apu` (`apu-drm`, GEM DMA allocations mapped into shared M4U IOVA range `0x70000000..0x7effffff`) and `mtk_apu_rproc`.
  - Paired kernel patchset `0005`–`0009` + `APKBUILD` (`linux-postmarketos-mediatek-mt81` `6.18.36-r9`) lives in [`Tinnci/mt8183-isp50-port`](https://github.com/Tinnci/mt8183-isp50-port).

---

## Live Silicon Benchmarks (`google,krane-sku0`, Linux `6.18.36-mt81`)

| Workload | Baseline (`mull`, uncached I-fetch) | Optimized (`I-Cache` + `TCM` + `mul16s` + 32-bit pack) | Accuracy vs Reference |
| --- | --- | --- | --- |
| `GEMM_I8` 64×64×64 | ~196M cyc / ~376 ms | **~8.3M cyc / 17–26 ms** | Bit-exact |
| `CONV2D_I8` 16×16×8 → 16×16×16 (3×3) | ~295M cyc / ~567 ms | **~11.2M cyc / 23–30 ms** | Bit-exact |
| `GEMM_F32` 32×32×32 | ~475M cyc / ~912 ms | **~25.6M cyc / 55–56 ms** | `max_err = 0` |
| `mtk-apu-test` concurrent dual-core batch | 1,936.44 ms *(3,660 ms w/o `mull`)* | **96–112 ms** | All checks pass |
| `bench_nn.py` 8× 3-layer CNN+MLP (406k MACs/frame) | — | **639.79 ms (1C) → 333.29 ms (2C), 9.75 MOPS (1.92×)** | Bit-exact INT8, `softmax max_err = 1.49e-09` |

---

## Repository Layout

- `firmware/` — Bare-metal Xtensa LX7 firmware (`start.S`, `linker.ld.in`, `mpu.c`, `virtio_rpmsg.c`, `rsc_table.c`, `ops.c`, `trace.c`, `main.c`) producing `apu0.elf` and `apu1.elf`.
- `kernel/` — Linux 6.18 `mtk_apu_rproc.c`, `drm_apu/`, and `gen_patches.py` (which exports patches `0006`–`0009` into `mt8183-isp50-port/patches/`).
- `userspace/` — C library `libmtk_apu.so`, `mtk-apu-test`, Python `ctypes` wrapper (`mtk_apu.py`), and 3-layer INT8 CNN+MLP benchmark (`bench_nn.py`).
- `daemons/` — Live Home Assistant NPU daemons (`vp6_vad_proxy.py` on VP6 Core 0, `vp6_proximity.py` on VP6 Core 1, pure-Python `mqtt_lite.py`, and `test_daemons.py`).
- `systemd/` — System boot service (`mtk-apu-ctl`, `mtk-apu.service`) plus user units (`vp6-vad-proxy.service`, `vp6-proximity.service`, `wyoming-satellite-vp6-vad.conf`).

---

## Live Home Assistant NPU Daemons (`daemons/`)

1. **VP6 Core 0 Audio VAD Wyoming Proxy (`daemons/vp6_vad_proxy.py`)**:
   - Sits between `wyoming-satellite` (`:10401`) and `wyoming-openwakeword` (`:10400`), computing 3 quantized `GEMM_I8` layers (Hann DFT basis + 2-layer speech-vs-noise MLP, `~1.3M` VP6 cycles / `~25–40 ms` per 160 ms window) with a 0.8 s pre-roll ring buffer and 2.5 s hangover.
   - Verified on `google,krane-sku0`: cuts `wyoming-openwakeword` container CPU from **`34.46%` → `0.00%`** idle while forwarding `0%` of quiet frames after initial priming (`~3%` of one core for the proxy).
2. **VP6 Core 1 2-FPS Front-Camera Proximity TinyCNN (`daemons/vp6_proximity.py`)**:
   - Captures single-shot `64×48 RGB888` reset-exposure frames from `ov02a10` at 1–2 FPS, runs a 3-layer zero-mean contrast quantized INT8 CNN + FP32 Softmax (`32×32×3 → 16×16×8 → 8×8×16 → pooled 32 → 16 → 3`, `~9.4M` VP6 cycles / `~58–69 ms/frame`) to classify `empty` / `far` / `near`.
   - Drives `ha-shell` Far StandBy ↔ Interactive Bento over `org.gnome.ScreenSaver` session D-Bus and publishes 4 HA MQTT Discovery entities (`binary_sensor.kukui_mt8183_vp6_npu_kukui_vp6_visual_presence`, `sensor.kukui_mt8183_vp6_npu_kukui_vp6_proximity`, `binary_sensor.kukui_mt8183_vp6_npu_kukui_vp6_voice_activity`, `sensor.kukui_mt8183_vp6_npu_kukui_vp6_vad_gate`).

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
make -C firmware clean all TOOLCHAIN=/path/to/xtensa-sample_controller_zephyr-elf-
sudo mkdir -p /lib/firmware/mediatek/mt8183
sudo cp firmware/build/apu0.elf firmware/build/apu1.elf /lib/firmware/mediatek/mt8183/
```

### 3. Systemd Auto-Boot

```bash
sudo install -Dm755 systemd/mtk-apu-ctl /usr/local/sbin/mtk-apu-ctl
sudo install -Dm644 systemd/mtk-apu.service /etc/systemd/system/mtk-apu.service
sudo systemctl daemon-reload
sudo systemctl enable --now mtk-apu.service
```

### 4. Userspace Library, C Test Suite & Python CNN+MLP Benchmark

On the target MT8183 Linux device (requires `libdrm` headers):

```bash
make -C userspace
sudo ./userspace/mtk-apu-test
sudo python3 ./userspace/bench_nn.py
```

---

## Known Limitations

- **No Vision P6 512-bit Vector SIMD**: Without Cadence's proprietary `MVPU6_0226` TIE SDK/`xt-clang` license, open-source builds target the base Xtensa LX7 scalar ALU + hardware `mull`/`mul16s`/`mul16u`/`min`/`max` + L1 I-Cache + 256 KiB 1-cycle TCM.
- **Boot IRQ fallback message**: On first core power-on, Linux logs one-time `irq 275: nobody cared` / `irq 276: nobody cared` (`GIC_SPI 292/293`) and masks the raw lines while `poll_fallback=1` drives Virtio RPMsg reliably across reboots and `stop`/`start` cycles.

---

## License & Credits

- **License**: `GPL-2.0-only` (see [`LICENSE`](LICENSE)).
- **Original kernel drivers**: BayLibre SAS (`drm/apu` & `mtk_apu_rproc`, `Copyright (C) 2020 BayLibre SAS`).
