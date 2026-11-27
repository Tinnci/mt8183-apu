#!/usr/bin/env python3
import os
from pathlib import Path

APU_KERNEL = Path(__file__).resolve().parent
PATCH_DIR = Path(
    os.environ.get("PATCH_DIR", str(APU_KERNEL.parent.parent / "mt8183-isp50-port" / "patches"))
)


def new_file_diff(repo_path: str, content: str, mode: str = "100644") -> str:
    lines = content.splitlines()
    out = [
        f"diff --git a/{repo_path} b/{repo_path}",
        f"new file mode {mode}",
        "--- /dev/null",
        f"+++ b/{repo_path}",
        f"@@ -0,0 +1,{len(lines)} @@",
    ]
    out.extend("+" + l for l in lines)
    return "\n".join(out) + "\n"


def edit_file_diff(repo_path: str, hunks: list[tuple[int, str, list[str]]]) -> str:
    """
    Build a unified diff against an existing file with exact auto-computed
    hunk line counts and NO `diff --git` / `index` lines (matching GNU patch).
    Each hunk is (old_start, func_ctx, body_lines).
    """
    out = [
        f"--- a/{repo_path}",
        f"+++ b/{repo_path}",
    ]
    delta = 0
    for old_start, func_ctx, body in hunks:
        old_cnt = sum(1 for l in body if l.startswith(" ") or l.startswith("-"))
        new_cnt = sum(1 for l in body if l.startswith(" ") or l.startswith("+"))
        new_start = old_start + delta
        hdr = f"@@ -{old_start},{old_cnt} +{new_start},{new_cnt} @@"
        if func_ctx:
            hdr += f" {func_ctx}"
        out.append(hdr)
        out.extend(body)
        delta += new_cnt - old_cnt
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Patch 0006: remoteproc: mtk_apu_rproc
# ---------------------------------------------------------------------------
p6 = [
    """From: Local MT8183 APU Port <local@mt8183-apu>
Subject: [PATCH] remoteproc: add MediaTek MT8183 APU (Vision P6) driver

Add mtk_apu_rproc remoteproc driver to manage the dual Cadence Tensilica
Vision P6 DSP cores on MT8183, with runtime PM sequencing around IOMMU
carveout mapping, debugfs register dump, and adaptive virtqueue poll
fallback.
---
 drivers/remoteproc/Kconfig         |  11 ++
 drivers/remoteproc/Makefile        |   1 +
 drivers/remoteproc/mtk_apu_rproc.c | 553 +++++++++++++++++++++++++++++++++
 3 files changed, 565 insertions(+)
""",
    edit_file_diff(
        "drivers/remoteproc/Kconfig",
        [
            (
                377,
                "config XLNX_R5_REMOTEPROC",
                [
                    " ",
                    " \t  It's safe to say N if not interested in using RPU r5f cores.",
                    " ",
                    "+config MTK_APU",
                    "+\ttristate \"MediaTek MT8183 APU remoteproc support\"",
                    "+\tdepends on ARCH_MEDIATEK || COMPILE_TEST",
                    "+\tselect RPMSG_VIRTIO",
                    "+\thelp",
                    "+\t  Say y or m here to support MediaTek MT8183 dual-core Vision P6",
                    "+\t  AI Processing Unit (APU) via the remoteproc framework.",
                    "+",
                    "+\t  This allows loading and executing Xtensa ELF firmware on vpu0",
                    "+\t  and vpu1 with M4U IOMMU translation and virtio-rpmsg IPC.",
                    "+",
                    " endif # REMOTEPROC",
                    " ",
                    " endmenu",
                ],
            )
        ],
    ),
    edit_file_diff(
        "drivers/remoteproc/Makefile",
        [
            (
                15,
                "",
                [
                    " obj-$(CONFIG_IMX_REMOTEPROC)\t\t+= imx_rproc.o",
                    " obj-$(CONFIG_IMX_DSP_REMOTEPROC)\t+= imx_dsp_rproc.o",
                    " obj-$(CONFIG_INGENIC_VPU_RPROC)\t\t+= ingenic_rproc.o",
                    " obj-$(CONFIG_MTK_SCP)\t\t\t+= mtk_scp.o mtk_scp_ipi.o",
                    "+obj-$(CONFIG_MTK_APU)\t\t\t+= mtk_apu_rproc.o",
                    " obj-$(CONFIG_OMAP_REMOTEPROC)\t\t+= omap_remoteproc.o",
                    " obj-$(CONFIG_WKUP_M3_RPROC)\t\t+= wkup_m3_rproc.o",
                    " obj-$(CONFIG_DA8XX_REMOTEPROC)\t\t+= da8xx_remoteproc.o",
                ],
            )
        ],
    ),
    new_file_diff(
        "drivers/remoteproc/mtk_apu_rproc.c",
        (APU_KERNEL / "mtk_apu_rproc.c").read_text(),
    ),
]
(PATCH_DIR / "0006-remoteproc-add-mtk-apu-rproc.patch").write_text("".join(p6))

# ---------------------------------------------------------------------------
# Patch 0007: drm/apu + mtk_apu
# ---------------------------------------------------------------------------
p7 = [
    """From: Local MT8183 APU Port <local@mt8183-apu>
Subject: [PATCH] drm/apu: add APU DRM subsystem and MediaTek MT8183 VP6 glue

Add drivers/gpu/drm/apu (GEM DMA + M4U IOMMU mapping + drm_sched job
queueing via RPMsg) forward-ported to Linux 6.18 with slab/refcount/race
fixes and dual-core MT8183 RPMsg channel support (rpmsg-mt8183-apu0/1).
---
""",
    edit_file_diff(
        "drivers/gpu/drm/Kconfig",
        [
            (
                397,
                "",
                [
                    ' source "drivers/gpu/drm/imagination/Kconfig"',
                    " ",
                    ' source "drivers/gpu/drm/tyr/Kconfig"',
                    " ",
                    '+source "drivers/gpu/drm/apu/Kconfig"',
                    "+",
                    " config DRM_HYPERV",
                    ' \ttristate "DRM Support for Hyper-V synthetic video device"',
                    " \tdepends on DRM && PCI && HYPERV_VMBUS",
                ],
            )
        ],
    ),
    edit_file_diff(
        "drivers/gpu/drm/Makefile",
        [
            (
                232,
                "",
                [
                    " obj-$(CONFIG_DRM_MCDE) += mcde/",
                    " obj-$(CONFIG_DRM_SPRD) += sprd/",
                    " obj-$(CONFIG_DRM_LOONGSON) += loongson/",
                    " obj-$(CONFIG_DRM_POWERVR) += imagination/",
                    "+obj-$(CONFIG_DRM_APU) += apu/",
                    " ",
                    " # Ensure drm headers are self-contained and pass kernel-doc",
                    " hdrtest-files := \\",
                ],
            )
        ],
    ),
    new_file_diff(
        "include/uapi/drm/apu_drm.h",
        (APU_KERNEL / "drm_apu/apu_drm_uapi.h").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/Kconfig",
        (APU_KERNEL / "drm_apu/Kconfig").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/Makefile",
        (APU_KERNEL / "drm_apu/Makefile").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/apu_internal.h",
        (APU_KERNEL / "drm_apu/apu_internal.h").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/apu_drv.c",
        (APU_KERNEL / "drm_apu/apu_drv.c").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/apu_gem.c",
        (APU_KERNEL / "drm_apu/apu_gem.c").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/apu_sched.c",
        (APU_KERNEL / "drm_apu/apu_sched.c").read_text(),
    ),
    new_file_diff(
        "drivers/gpu/drm/apu/mtk_apu.c",
        (APU_KERNEL / "drm_apu/mtk_apu.c").read_text(),
    ),
]
(PATCH_DIR / "0007-drm-apu-add-apu-drm-and-mtk-vp6-driver.patch").write_text("".join(p7))

# ---------------------------------------------------------------------------
# Patch 0008: DTS for mt8183.dtsi & mt8183-kukui.dtsi
# ---------------------------------------------------------------------------
p8 = [
    """From: Local MT8183 APU Port <local@mt8183-apu>
Subject: [PATCH] arm64: dts: mediatek: mt8183-kukui: enable dual-core VP6 APU

Add vpu0 and vpu1 remoteproc nodes to mt8183.dtsi and enable dedicated
disjoint reserved DMA pools plus the shared apu-drm node on kukui/krane.
---
""",
    edit_file_diff(
        "arch/arm64/boot/dts/mediatek/mt8183.dtsi",
        [
            (
                2267,
                "ipu_core1: syscon@19280000 {",
                [
                    " \t\t\t#clock-cells = <1>;",
                    " \t\t};",
                    " ",
                    "+\t\tvpu0: apu@19180000 {",
                    "+\t\t\tcompatible = \"mediatek,mt8183-apu\";",
                    "+\t\t\treg = <0 0x19180000 0 0x1000>,",
                    "+\t\t\t      <0 0x19100000 0 0x80000>;",
                    "+\t\t\treg-names = \"ctrl\", \"tcm\";",
                    "+\t\t\tinterrupts = <GIC_SPI 292 IRQ_TYPE_LEVEL_LOW>;",
                    "+\t\t\tiommus = <&iommu M4U_PORT_IMG_IPUO>,",
                    "+\t\t\t\t <&iommu M4U_PORT_IMG_IPU3O>,",
                    "+\t\t\t\t <&iommu M4U_PORT_IMG_IPUI>;",
                    "+\t\t\tclocks = <&ipu_core0 CLK_IPU_CORE0_IPU>,",
                    "+\t\t\t\t <&ipu_core0 CLK_IPU_CORE0_AXI>,",
                    "+\t\t\t\t <&ipu_core0 CLK_IPU_CORE0_JTAG>;",
                    "+\t\t\tclock-names = \"ipu\", \"axi\", \"jtag\";",
                    "+\t\t\tpower-domains = <&spm MT8183_POWER_DOMAIN_VPU_CORE0>;",
                    "+\t\t\tfirmware-name = \"mediatek/mt8183/apu0.elf\";",
                    "+\t\t\tstatus = \"disabled\";",
                    "+\t\t};",
                    "+",
                    "+\t\tvpu1: apu@19280000 {",
                    "+\t\t\tcompatible = \"mediatek,mt8183-apu\";",
                    "+\t\t\treg = <0 0x19280000 0 0x1000>,",
                    "+\t\t\t      <0 0x19200000 0 0x80000>;",
                    "+\t\t\treg-names = \"ctrl\", \"tcm\";",
                    "+\t\t\tinterrupts = <GIC_SPI 293 IRQ_TYPE_LEVEL_LOW>;",
                    "+\t\t\tiommus = <&iommu M4U_PORT_CAM_IPUO>,",
                    "+\t\t\t\t <&iommu M4U_PORT_CAM_IPU2O>,",
                    "+\t\t\t\t <&iommu M4U_PORT_CAM_IPU3O>,",
                    "+\t\t\t\t <&iommu M4U_PORT_CAM_IPUI>,",
                    "+\t\t\t\t <&iommu M4U_PORT_CAM_IPU2I>;",
                    "+\t\t\tclocks = <&ipu_core1 CLK_IPU_CORE1_IPU>,",
                    "+\t\t\t\t <&ipu_core1 CLK_IPU_CORE1_AXI>,",
                    "+\t\t\t\t <&ipu_core1 CLK_IPU_CORE1_JTAG>;",
                    "+\t\t\tclock-names = \"ipu\", \"axi\", \"jtag\";",
                    "+\t\t\tpower-domains = <&spm MT8183_POWER_DOMAIN_VPU_CORE1>;",
                    "+\t\t\tfirmware-name = \"mediatek/mt8183/apu1.elf\";",
                    "+\t\t\tstatus = \"disabled\";",
                    "+\t\t};",
                    "+",
                    " \t\tcamsys: syscon@1a000000 {",
                    " \t\t\tcompatible = \"mediatek,mt8183-camsys\", \"syscon\";",
                    " \t\t\treg = <0 0x1a000000 0 0x1000>;",
                ],
            )
        ],
    ),
    edit_file_diff(
        "arch/arm64/boot/dts/mediatek/mt8183-kukui.dtsi",
        [
            (
                96,
                "scp_mem_reserved: memory@50000000 {",
                [
                    " \t\t\tcompatible = \"shared-dma-pool\";",
                    " \t\t\treg = <0 0x50000000 0 0x2900000>;",
                    " \t\t\tno-map;",
                    " \t\t};",
                    "+",
                    "+\t\tvpu0_mem: vpu0-dma-pool {",
                    "+\t\t\tcompatible = \"shared-dma-pool\";",
                    "+\t\t\tsize = <0 0x01000000>;",
                    "+\t\t\talignment = <0 0x00100000>;",
                    "+\t\t\tno-map;",
                    "+\t\t};",
                    "+",
                    "+\t\tvpu1_mem: vpu1-dma-pool {",
                    "+\t\t\tcompatible = \"shared-dma-pool\";",
                    "+\t\t\tsize = <0 0x01000000>;",
                    "+\t\t\talignment = <0 0x00100000>;",
                    "+\t\t\tno-map;",
                    "+\t\t};",
                    " \t};",
                    " ",
                    "+\tapu_drm: apu-drm {",
                    "+\t\tcompatible = \"mediatek,apu-drm\";",
                    "+\t\tremoteproc = <&vpu0>, <&vpu1>;",
                    "+\t\tiova = <0 0x70000000 0 0x0f000000>;",
                    "+\t};",
                    "+",
                    " \tsound: mt8183-sound {",
                    " \t\tmediatek,platform = <&afe>;",
                    " \t\tpinctrl-names = \"default\",",
                ],
            ),
            (
                979,
                "hub@1 {",
                [
                    " \t};",
                    " };",
                    " ",
                    "+&vpu0 {",
                    "+\tmemory-region = <&vpu0_mem>;",
                    "+\tstatus = \"okay\";",
                    "+};",
                    "+",
                    "+&vpu1 {",
                    "+\tmemory-region = <&vpu1_mem>;",
                    "+\tstatus = \"okay\";",
                    "+};",
                    "+",
                    " #include <arm/cros-ec-sbs.dtsi>",
                ],
            ),
        ],
    ),
]
(PATCH_DIR / "0008-arm64-dts-mediatek-mt8183-krane-apu.patch").write_text("".join(p8))

# ---------------------------------------------------------------------------
# Patch 0009: pmdomain: mt8183 vpu_top cross-domain ISP/CAM bus-prot ignore ack
# ---------------------------------------------------------------------------
p9 = [
    """From: Local MT8183 APU Port <local@mt8183-apu>
Subject: [PATCH] pmdomain: mediatek: mt8183: ignore ISP/CAM ack bits on vpu_top

MT8183_TOP_AXI_PROT_EN_MM_VPU_TOP includes cross-domain bridge bits for
both ISP (BIT(8)) and CAM (BIT(9)). When powering on a single VPU core
with only one of ISP or CAM active, the inactive side's ack bit in
MT8183_TOP_AXI_PROT_EN_MM_STA1 remains set and causes a 1s -ETIMEDOUT.
Split BIT(8)|BIT(9) out as BUS_PROT_WR_IGN, matching ISP_2ND and CAM_2ND.
---
""",
    edit_file_diff(
        "drivers/pmdomain/mediatek/mt8183-pm-domains.h",
        [
            (
                222,
                "[MT8183_POWER_DOMAIN_VPU_TOP] = {",
                [
                    " \t\t.sram_pdn_bits = GENMASK(8, 8),",
                    " \t\t.sram_pdn_ack_bits = GENMASK(12, 12),",
                    " \t\t.bp_cfg = {",
                    "-\t\t\tBUS_PROT_WR(INFRA,",
                    "-\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_VPU_TOP,",
                    "-\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_SET,",
                    "-\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_CLR,",
                    "-\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_STA1),",
                    "+\t\t\tBUS_PROT_WR(INFRA,",
                    "+\t\t\t\t    BIT(6) | BIT(7) | BIT(12),",
                    "+\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_SET,",
                    "+\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_CLR,",
                    "+\t\t\t\t    MT8183_TOP_AXI_PROT_EN_MM_STA1),",
                    "+\t\t\tBUS_PROT_WR_IGN(INFRA,",
                    "+\t\t\t\t\tBIT(8) | BIT(9),",
                    "+\t\t\t\t\tMT8183_TOP_AXI_PROT_EN_MM_SET,",
                    "+\t\t\t\t\tMT8183_TOP_AXI_PROT_EN_MM_CLR,",
                    "+\t\t\t\t\tMT8183_TOP_AXI_PROT_EN_MM_STA1),",
                    " \t\t\tBUS_PROT_WR(INFRA,",
                    " \t\t\t\t    MT8183_TOP_AXI_PROT_EN_VPU_TOP,",
                    " \t\t\t\t    MT8183_TOP_AXI_PROT_EN_SET,",
                ],
            )
        ],
    ),
]
(PATCH_DIR / "0009-pmdomain-mediatek-mt8183-vpu-top-bus-prot-ign.patch").write_text("".join(p9))
print("Generated 0006, 0007, 0008, 0009 cleanly!")
