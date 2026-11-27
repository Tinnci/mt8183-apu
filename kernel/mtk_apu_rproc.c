// SPDX-License-Identifier: GPL-2.0
/*
 * Copyright (C) 2020 BayLibre SAS
 * Forward-ported & adapted for MT8183 on Linux 6.18.
 */

#include <linux/bitfield.h>
#include <linux/bitops.h>
#include <linux/clk.h>
#include <linux/debugfs.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/jiffies.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/of_reserved_mem.h>
#include <linux/platform_device.h>
#include <linux/pm_runtime.h>
#include <linux/remoteproc.h>
#include <linux/seq_file.h>
#include <linux/workqueue.h>

#include "remoteproc_internal.h"

/* MT8183 VPU (Vision P6) control registers */
#define SW_RST					0x000c
#define  SW_RST_OCD_HALT_ON_RST			BIT(12)
#define  SW_RST_IPU_D_RST			BIT(8)
#define  SW_RST_IPU_B_RST			BIT(4)

#define DONE_ST					0x010c
#define  DONE_ST_PWAITMODE			BIT(7)

#define CORE_CTRL				0x0110
#define  CORE_CTRL_PDEBUG_ENABLE		BIT(31)
#define  CORE_CTRL_SRAM_CONFIGURE_MASK		GENMASK(29, 27)
#define  CORE_CTRL_PBCLK_ENABLE			BIT(26)
#define  CORE_CTRL_RUN_STALL			BIT(23)
#define  CORE_CTRL_STATE_VECTOR_SELECT		BIT(19)
#define  CORE_CTRL_PIF_GATED			BIT(17)
#define  CORE_CTRL_NMI				BIT(0)

#define CORE_XTENSA_INT				0x0114
#define CORE_CTL_XTENSA_INT			0x0118
#define CORE_CTL_XTENSA_INT_CLR			0x011c
#define CORE_INT_MASK				0x012c

#define CORE_DEFAULT0				0x013c
#define  CORE_DEFAULT0_QOS_SWAP_1		BIT(28)
#define CORE_DEFAULT1				0x0140
#define CORE_DEFAULT2				0x0144

#define CORE_XTENSA_INFO(n)			(0x0150 + ((n) * 4))
#define CORE_DEBUG_INFO(n)			(0x01d0 + ((n) * 4))
#define CORE_XTENSA_ALTRESETVEC			0x01f8

static bool poll_fallback = true;
module_param(poll_fallback, bool, 0644);
MODULE_PARM_DESC(poll_fallback,
		 "Poll virtqueues periodically if VP6->ARM IRQ is not observed (default: true)");

struct mtk_vpu_conf {
	u32 core_default0;
	u32 core_default1;
	u32 num_clks;
	const char * const *clk_names;
};

static const char * const mt8183_clk_names[] = {
	"ipu",
	"axi",
	"jtag",
};

static const struct mtk_vpu_conf mt8183_conf = {
	/* Enable M4U AXI accesses + pre-ultra QoS */
	.core_default0 = (0x10U << 23) | (0x10U << 18) | CORE_DEFAULT0_QOS_SWAP_1,
	.core_default1 = (0x10U << 0) | (0x10U << 5),
	.num_clks = ARRAY_SIZE(mt8183_clk_names),
	.clk_names = mt8183_clk_names,
};

struct mtk_vpu_rproc {
	struct device *dev;
	struct rproc *rproc;

	void __iomem *base;
	void __iomem *tcm;
	phys_addr_t ctrl_phys;
	int irq;
	unsigned int num_clks;
	struct clk_bulk_data *clks;
	const struct mtk_vpu_conf *conf;

	struct delayed_work poll_work;
	unsigned long fast_poll_until;
	atomic64_t irq_count;
	atomic64_t kick_count;
	atomic64_t poll_count;
	bool irq_seen;
	bool running;
};

static u32 vpu_read32(struct mtk_vpu_rproc *vpu_rproc, u32 off)
{
	return readl(vpu_rproc->base + off);
}

static void vpu_write32(struct mtk_vpu_rproc *vpu_rproc, u32 off, u32 value)
{
	writel(value, vpu_rproc->base + off);
}

static void mtk_vpu_schedule_poll(struct mtk_vpu_rproc *vpu_rproc,
				  unsigned int delay_ms)
{
	if (!poll_fallback || READ_ONCE(vpu_rproc->irq_seen))
		return;
	if (!READ_ONCE(vpu_rproc->running))
		return;

	mod_delayed_work(system_wq, &vpu_rproc->poll_work,
			 msecs_to_jiffies(delay_ms));
}

static void mtk_vpu_poll_work(struct work_struct *work)
{
	struct mtk_vpu_rproc *vpu_rproc =
		container_of(work, struct mtk_vpu_rproc, poll_work.work);
	struct rproc *rproc = vpu_rproc->rproc;
	irqreturn_t r0, r1;
	unsigned int next_ms;

	if (!poll_fallback || READ_ONCE(vpu_rproc->irq_seen))
		return;
	if (!READ_ONCE(vpu_rproc->running))
		return;

	atomic64_inc(&vpu_rproc->poll_count);
	r0 = rproc_vq_interrupt(rproc, 0);
	r1 = rproc_vq_interrupt(rproc, 1);

	if (r0 == IRQ_HANDLED || r1 == IRQ_HANDLED)
		WRITE_ONCE(vpu_rproc->fast_poll_until,
			   jiffies + msecs_to_jiffies(250));

	if (time_before(jiffies, READ_ONCE(vpu_rproc->fast_poll_until)))
		next_ms = 1;
	else
		next_ms = 20;

	mtk_vpu_schedule_poll(vpu_rproc, next_ms);
}

static int mtk_vpu_rproc_prepare(struct rproc *rproc)
{
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;
	int ret;

	ret = pm_runtime_resume_and_get(vpu_rproc->dev);
	if (ret < 0) {
		dev_err(vpu_rproc->dev, "pm_runtime_resume_and_get failed: %d\n", ret);
		return ret;
	}

	usleep_range(500, 600);

	ret = clk_bulk_prepare_enable(vpu_rproc->num_clks, vpu_rproc->clks);
	if (ret) {
		dev_err(vpu_rproc->dev, "clk_bulk_prepare_enable failed: %d\n", ret);
		pm_runtime_put_sync(vpu_rproc->dev);
		return ret;
	}

	return 0;
}

static int mtk_vpu_rproc_unprepare(struct rproc *rproc)
{
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;

	clk_bulk_disable_unprepare(vpu_rproc->num_clks, vpu_rproc->clks);
	pm_runtime_put_sync(vpu_rproc->dev);

	return 0;
}

static int mtk_vpu_rproc_start(struct rproc *rproc)
{
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;
	u32 core_ctrl;

	vpu_rproc->irq_seen = false;
	atomic64_set(&vpu_rproc->irq_count, 0);
	atomic64_set(&vpu_rproc->kick_count, 0);
	atomic64_set(&vpu_rproc->poll_count, 0);

	vpu_write32(vpu_rproc, CORE_XTENSA_ALTRESETVEC, (u32)rproc->bootaddr);

	core_ctrl = vpu_read32(vpu_rproc, CORE_CTRL);
	core_ctrl &= ~CORE_CTRL_SRAM_CONFIGURE_MASK;
	core_ctrl |= CORE_CTRL_PDEBUG_ENABLE | CORE_CTRL_PBCLK_ENABLE |
		     CORE_CTRL_STATE_VECTOR_SELECT | CORE_CTRL_RUN_STALL |
		     CORE_CTRL_PIF_GATED;
	vpu_write32(vpu_rproc, CORE_CTRL, core_ctrl);

	/* Pulse OCD halt-on-reset then B/D core resets (per MT8183 sequence) */
	vpu_write32(vpu_rproc, SW_RST, SW_RST_OCD_HALT_ON_RST);
	ndelay(27);
	vpu_write32(vpu_rproc, SW_RST, 0);

	vpu_write32(vpu_rproc, SW_RST, SW_RST_IPU_B_RST | SW_RST_IPU_D_RST);
	ndelay(27);
	vpu_write32(vpu_rproc, SW_RST, 0);
	ndelay(27);

	core_ctrl &= ~CORE_CTRL_PIF_GATED;
	vpu_write32(vpu_rproc, CORE_CTRL, core_ctrl);

	vpu_write32(vpu_rproc, CORE_DEFAULT0, vpu_rproc->conf->core_default0);
	vpu_write32(vpu_rproc, CORE_DEFAULT1, vpu_rproc->conf->core_default1);

	/* Clear pending interrupts and unmask all */
	vpu_write32(vpu_rproc, CORE_XTENSA_INT, 0);
	vpu_write32(vpu_rproc, CORE_CTL_XTENSA_INT, 0);
	vpu_write32(vpu_rproc, CORE_CTL_XTENSA_INT_CLR, 0xffffffffU);
	vpu_write32(vpu_rproc, CORE_INT_MASK, 0);

	/* Release run stall */
	core_ctrl &= ~CORE_CTRL_RUN_STALL;
	vpu_write32(vpu_rproc, CORE_CTRL, core_ctrl);

	/* Poll rapidly during initial virtio handshake if IRQ line is silent */
	WRITE_ONCE(vpu_rproc->running, true);
	WRITE_ONCE(vpu_rproc->fast_poll_until,
		   jiffies + msecs_to_jiffies(1000));
	if (poll_fallback)
		mod_delayed_work(system_wq, &vpu_rproc->poll_work,
				 msecs_to_jiffies(1));

	return 0;
}

static int mtk_vpu_rproc_stop(struct rproc *rproc)
{
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;
	u32 core_ctrl;

	WRITE_ONCE(vpu_rproc->running, false);
	cancel_delayed_work_sync(&vpu_rproc->poll_work);

	core_ctrl = vpu_read32(vpu_rproc, CORE_CTRL);
	vpu_write32(vpu_rproc, CORE_CTRL, core_ctrl | CORE_CTRL_RUN_STALL);
	udelay(50);

	vpu_write32(vpu_rproc, SW_RST, SW_RST_IPU_B_RST | SW_RST_IPU_D_RST);
	ndelay(50);
	vpu_write32(vpu_rproc, SW_RST, 0);

	return 0;
}

static void mtk_vpu_rproc_kick(struct rproc *rproc, int vqid)
{
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;

	(void)vqid;
	atomic64_inc(&vpu_rproc->kick_count);
	vpu_write32(vpu_rproc, CORE_XTENSA_INT, BIT(0));

	WRITE_ONCE(vpu_rproc->fast_poll_until,
		   jiffies + msecs_to_jiffies(500));
	mtk_vpu_schedule_poll(vpu_rproc, 1);
}

static const struct rproc_ops mtk_vpu_rproc_ops = {
	.prepare		= mtk_vpu_rproc_prepare,
	.unprepare		= mtk_vpu_rproc_unprepare,
	.start			= mtk_vpu_rproc_start,
	.stop			= mtk_vpu_rproc_stop,
	.kick			= mtk_vpu_rproc_kick,
	.load			= rproc_elf_load_segments,
	.parse_fw		= rproc_elf_load_rsc_table,
	.find_loaded_rsc_table	= rproc_elf_find_loaded_rsc_table,
	.sanity_check		= rproc_elf_sanity_check,
	.get_boot_addr		= rproc_elf_get_boot_addr,
};

static irqreturn_t mtk_vpu_rproc_callback(int irq, void *data)
{
	struct rproc *rproc = data;
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;
	u32 int_st;

	int_st = vpu_read32(vpu_rproc, CORE_CTL_XTENSA_INT);
	if (!int_st)
		return IRQ_NONE;

	vpu_write32(vpu_rproc, CORE_CTL_XTENSA_INT_CLR, int_st);
	vpu_write32(vpu_rproc, CORE_CTL_XTENSA_INT, 0);
	WRITE_ONCE(vpu_rproc->irq_seen, true);
	atomic64_inc(&vpu_rproc->irq_count);

	return IRQ_WAKE_THREAD;
}

static irqreturn_t mtk_vpu_rproc_isr_thread(int irq, void *data)
{
	struct rproc *rproc = data;

	rproc_vq_interrupt(rproc, 0);
	rproc_vq_interrupt(rproc, 1);

	return IRQ_HANDLED;
}

static int vpu_regs_show(struct seq_file *s, void *unused)
{
	struct rproc *rproc = s->private;
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;
	int i;

	if (pm_runtime_get_if_in_use(vpu_rproc->dev) <= 0) {
		seq_puts(s, "offline\n");
		return 0;
	}

	seq_printf(s, "state: %u (0=offline 1=suspended 2=running)\n", rproc->state);
	seq_printf(s, "irq_seen=%d irq_count=%lld kick_count=%lld poll_count=%lld\n",
		   READ_ONCE(vpu_rproc->irq_seen),
		   (long long)atomic64_read(&vpu_rproc->irq_count),
		   (long long)atomic64_read(&vpu_rproc->kick_count),
		   (long long)atomic64_read(&vpu_rproc->poll_count));
	seq_printf(s, "SW_RST          = 0x%08x\n", vpu_read32(vpu_rproc, SW_RST));
	seq_printf(s, "DONE_ST         = 0x%08x (pwait=%lu)\n",
		   vpu_read32(vpu_rproc, DONE_ST),
		   (unsigned long)!!(vpu_read32(vpu_rproc, DONE_ST) & DONE_ST_PWAITMODE));
	seq_printf(s, "CORE_CTRL       = 0x%08x\n", vpu_read32(vpu_rproc, CORE_CTRL));
	seq_printf(s, "XTENSA_INT      = 0x%08x\n", vpu_read32(vpu_rproc, CORE_XTENSA_INT));
	seq_printf(s, "CTL_XTENSA_INT  = 0x%08x\n", vpu_read32(vpu_rproc, CORE_CTL_XTENSA_INT));
	seq_printf(s, "INT_MASK        = 0x%08x\n", vpu_read32(vpu_rproc, CORE_INT_MASK));
	seq_printf(s, "AXI_DEFAULT0    = 0x%08x\n", vpu_read32(vpu_rproc, CORE_DEFAULT0));
	seq_printf(s, "AXI_DEFAULT1    = 0x%08x\n", vpu_read32(vpu_rproc, CORE_DEFAULT1));
	seq_printf(s, "ALTRESETVEC     = 0x%08x\n", vpu_read32(vpu_rproc, CORE_XTENSA_ALTRESETVEC));
	for (i = 0; i < 8; i++)
		seq_printf(s, "DEBUG_INFO%02d    = 0x%08x\n", i, vpu_read32(vpu_rproc, CORE_DEBUG_INFO(i)));
	for (i = 0; i < 8; i++)
		seq_printf(s, "XTENSA_INFO%02d   = 0x%08x\n", i, vpu_read32(vpu_rproc, CORE_XTENSA_INFO(i)));

	pm_runtime_put(vpu_rproc->dev);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(vpu_regs);

static int __maybe_unused mtk_vpu_rproc_suspend(struct device *dev)
{
	struct platform_device *pdev = to_platform_device(dev);
	struct rproc *rproc = platform_get_drvdata(pdev);
	int ret = 0;

	mutex_lock(&rproc->lock);
	if (rproc->state != RPROC_OFFLINE)
		ret = -EBUSY;
	mutex_unlock(&rproc->lock);

	return ret;
}

static int __maybe_unused mtk_vpu_rproc_resume(struct device *dev)
{
	return 0;
}

static int mtk_vpu_rproc_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct mtk_vpu_rproc *vpu_rproc;
	struct rproc *rproc;
	struct resource *res, *tcm_res;
	const char *fw_name = NULL;
	int ret;
	u32 i;

	res = platform_get_resource_byname(pdev, IORESOURCE_MEM, "ctrl");
	if (!res)
		res = platform_get_resource(pdev, IORESOURCE_MEM, 0);
	if (!res)
		return -ENODEV;

	if (of_property_read_string(dev->of_node, "firmware-name", &fw_name)) {
		if ((res->start & 0x00ffffff) == 0x00180000)
			fw_name = "mediatek/mt8183/apu0.elf";
		else
			fw_name = "mediatek/mt8183/apu1.elf";
	}

	rproc = rproc_alloc(dev, dev_name(dev), &mtk_vpu_rproc_ops,
			    fw_name, sizeof(*vpu_rproc));
	if (!rproc)
		return -ENOMEM;

	rproc->recovery_disabled = true;
	rproc->has_iommu = false;
	rproc->auto_boot = false;

	vpu_rproc = rproc->priv;
	vpu_rproc->rproc = rproc;
	vpu_rproc->dev = dev;
	vpu_rproc->ctrl_phys = res->start;
	INIT_DELAYED_WORK(&vpu_rproc->poll_work, mtk_vpu_poll_work);

	platform_set_drvdata(pdev, rproc);

	ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(34));
	if (ret) {
		ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32));
		if (ret) {
			dev_err(dev, "Failed to set DMA mask: %d\n", ret);
			goto free_rproc;
		}
	}

	rproc->domain = iommu_get_domain_for_dev(dev);
	if (!rproc->domain) {
		dev_err(dev, "Failed to get the IOMMU domain\n");
		ret = -EPROBE_DEFER;
		goto free_rproc;
	}

	/*
	 * Use devm_ioremap() for the control region because ipu_core0/1 syscon
	 * clock controller shares the same 0x1000 MMIO page (0x19180000 / 0x19280000).
	 */
	vpu_rproc->base = devm_ioremap(dev, res->start, resource_size(res));
	if (!vpu_rproc->base) {
		dev_err(dev, "Failed to map ctrl mmio\n");
		ret = -ENOMEM;
		goto free_rproc;
	}

	tcm_res = platform_get_resource_byname(pdev, IORESOURCE_MEM, "tcm");
	if (tcm_res) {
		vpu_rproc->tcm = devm_ioremap(dev, tcm_res->start,
					      resource_size(tcm_res));
		if (!vpu_rproc->tcm)
			dev_warn(dev, "Failed to map optional TCM region\n");
	}

	vpu_rproc->irq = platform_get_irq(pdev, 0);
	if (vpu_rproc->irq < 0) {
		ret = vpu_rproc->irq;
		goto free_rproc;
	}

	ret = devm_request_threaded_irq(dev, vpu_rproc->irq,
					mtk_vpu_rproc_callback,
					mtk_vpu_rproc_isr_thread,
					IRQF_SHARED | IRQF_ONESHOT,
					dev_name(dev), rproc);
	if (ret) {
		dev_err(dev, "devm_request_threaded_irq error: %d\n", ret);
		goto free_rproc;
	}

	vpu_rproc->conf = device_get_match_data(dev);
	if (!vpu_rproc->conf) {
		ret = -ENODEV;
		goto free_rproc;
	}

	vpu_rproc->num_clks = vpu_rproc->conf->num_clks;
	vpu_rproc->clks = devm_kcalloc(dev, vpu_rproc->num_clks,
				       sizeof(*vpu_rproc->clks), GFP_KERNEL);
	if (!vpu_rproc->clks) {
		ret = -ENOMEM;
		goto free_rproc;
	}

	for (i = 0; i < vpu_rproc->num_clks; ++i)
		vpu_rproc->clks[i].id = vpu_rproc->conf->clk_names[i];

	ret = devm_clk_bulk_get(dev, vpu_rproc->num_clks, vpu_rproc->clks);
	if (ret) {
		ret = dev_err_probe(dev, ret, "failed to get clocks\n");
		goto free_rproc;
	}

	ret = of_reserved_mem_device_init(dev);
	if (ret) {
		dev_err(dev, "device does not have specific DMA pool: %d\n", ret);
		goto free_rproc;
	}

	devm_pm_runtime_enable(dev);

	ret = rproc_add(rproc);
	if (ret) {
		dev_err(dev, "rproc_add failed: %d\n", ret);
		goto free_mem;
	}

	if (rproc->dbg_dir)
		debugfs_create_file("vpu_regs", 0400, rproc->dbg_dir,
				    rproc, &vpu_regs_fops);

	dev_info(dev, "MT8183 APU registered (fw=%s, irq=%d, poll_fallback=%d)\n",
		 fw_name, vpu_rproc->irq, poll_fallback);

	return 0;

free_mem:
	of_reserved_mem_device_release(dev);
free_rproc:
	rproc->domain = NULL;
	rproc_free(rproc);
	return ret;
}

static void mtk_vpu_rproc_remove(struct platform_device *pdev)
{
	struct rproc *rproc = platform_get_drvdata(pdev);
	struct mtk_vpu_rproc *vpu_rproc = rproc->priv;
	struct device *dev = &pdev->dev;

	cancel_delayed_work_sync(&vpu_rproc->poll_work);
	disable_irq(vpu_rproc->irq);

	rproc_del(rproc);
	of_reserved_mem_device_release(dev);
	rproc->domain = NULL;
	rproc_free(rproc);
}

static const struct of_device_id mtk_vpu_rproc_of_match[] = {
	{ .compatible = "mediatek,mt8183-apu", .data = &mt8183_conf },
	{ /* sentinel */ },
};
MODULE_DEVICE_TABLE(of, mtk_vpu_rproc_of_match);

static const struct dev_pm_ops mtk_vpu_rproc_pm_ops = {
	SET_SYSTEM_SLEEP_PM_OPS(mtk_vpu_rproc_suspend, mtk_vpu_rproc_resume)
};

static struct platform_driver mtk_vpu_rproc_driver = {
	.probe = mtk_vpu_rproc_probe,
	.remove = mtk_vpu_rproc_remove,
	.driver = {
		.name = "mtk_apu-rproc",
		.pm = &mtk_vpu_rproc_pm_ops,
		.of_match_table = mtk_vpu_rproc_of_match,
	},
};
module_platform_driver(mtk_vpu_rproc_driver);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Alexandre Bailon");
MODULE_DESCRIPTION("MediaTek MT8183 APU Remote Processor control driver");
