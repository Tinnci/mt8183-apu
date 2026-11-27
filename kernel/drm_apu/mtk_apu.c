// SPDX-License-Identifier: GPL-2.0
//
// Copyright 2020 BayLibre SAS
// Forward-ported & hardened for MT8183 on Linux 6.18.

#include <linux/dma-mapping.h>
#include <linux/iommu.h>
#include <linux/iova.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/remoteproc.h>
#include <linux/rpmsg.h>
#include <linux/slab.h>

#include <drm/apu_drm.h>

#include "apu_internal.h"

/*
 * Firmware request, must be aligned with the one defined in firmware.
 * @id: Request id, used in the case of reply, to find the pending request
 * @cmd: The command id to execute in the firmware
 * @result: The result of the command executed on the firmware
 * @size_in: Input inline payload byte size
 * @size_out: Max output inline payload byte size (request) / actual size (reply)
 * @count: The number of shared GEM buffers
 * @data: Inline input/output data followed by u32 device addresses and u32 sizes
 */
struct apu_dev_request {
	u16 id;
	u16 cmd;
	u16 result;
	u16 size_in;
	u16 size_out;
	u16 count;
	u8 data[];
} __packed;

struct rpmsg_apu {
	struct apu_core *core;
	struct rpmsg_device *rpdev;
};

static void apu_of_platform_remove(struct platform_device *pdev);

static int apu_rpmsg_callback(struct rpmsg_device *rpdev, void *data, int count,
			      void *priv, u32 addr)
{
	struct rpmsg_apu *apu = dev_get_drvdata(&rpdev->dev);
	struct apu_core *apu_core = apu->core;
	struct apu_dev_request *hdr = data;

	if (count < sizeof(*hdr))
		return -EINVAL;

	return apu_drm_callback(apu_core, hdr->id, data, count);
}

static int mtk_apu_register_core(struct apu_core *core)
{
	struct apu_drm *apu = core->apu;
	struct drm_device *drm = &apu->base;
	struct device *parent = core->dev->parent;

	if (!apu->domain)
		apu->domain = iommu_get_domain_for_dev(parent);
	if (!apu->domain)
		return -ENODEV;

	/*
	 * Do NOT attach drm->dev to parent's iommu_group or override its dma_ops:
	 * GEM BOs are allocated cleanly via dma_direct and explicitly mapped into
	 * apu->domain from the 0x70000000..0x7effffff IOVA window in apu_gem.c.
	 */
	return dma_coerce_mask_and_coherent(drm->dev, DMA_BIT_MASK(32));
}

static int mtk_apu_rpmsg_send(struct apu_job *job)
{
	struct apu_core *core = job->core;
	struct rpmsg_apu *apu = apu_drm_priv(core);
	struct rpmsg_device *rpdev;

	if (!apu || !apu->rpdev)
		return -ENODEV;
	rpdev = apu->rpdev;

	return rpmsg_send(rpdev->ept, job->request_data, job->request_len);
}

static int mtk_apu_handle_request(struct apu_job *job, void *data, int len)
{
	struct apu_dev_request *hdr = data;
	u16 copy_len;

	if (len < sizeof(*hdr))
		return -EINVAL;

	job->result = hdr->result;
	if (job->size_out && job->data_out) {
		copy_len = min(job->size_out, hdr->size_out);
		if (len >= sizeof(*hdr) + job->size_in + copy_len)
			memcpy(job->data_out, hdr->data + job->size_in, copy_len);
		else
			copy_len = 0;
		job->size_out = copy_len;
	} else {
		job->size_out = 0;
	}

	return 0;
}

static int mtk_apu_rpmsg_alloc(struct apu_job *job)
{
	struct apu_dev_request *dev_req;
	size_t size;
	u32 *dev_req_da;
	u32 *dev_req_buffer_size;
	u32 i;

	size = sizeof(*dev_req) + (sizeof(u32) * 2 * job->bo_count) +
	       job->size_in + job->size_out;
	dev_req = kzalloc(size, GFP_KERNEL);
	if (!dev_req)
		return -ENOMEM;

	dev_req->id = job->id;
	dev_req->cmd = job->cmd;
	dev_req->size_in = job->size_in;
	dev_req->size_out = job->size_out;
	dev_req->count = job->bo_count;

	if (job->size_in && job->data_in)
		memcpy(dev_req->data, job->data_in, job->size_in);

	if (job->bo_count) {
		dev_req_da = (u32 *)(dev_req->data + job->size_in + job->size_out);
		dev_req_buffer_size = dev_req_da + job->bo_count;

		for (i = 0; i < job->bo_count; i++) {
			struct apu_gem_object *obj = to_apu_bo(job->bos[i]);

			dev_req_da[i] = obj->iova + obj->offset;
			dev_req_buffer_size[i] = (u32)obj->size;
		}
	}

	job->request_data = dev_req;
	job->request_len = (int)size;

	return 0;
}

static int mtk_apu_is_ready(struct apu_core *core)
{
	struct rpmsg_apu *apu;
	struct rpmsg_device *rpdev;
	struct rproc *rproc;

	apu = apu_drm_priv(core);
	if (!apu)
		return 0;

	rpdev = apu->rpdev;
	if (!rpdev)
		return 0;

	rproc = rproc_get_by_child(&rpdev->dev);
	if (!rproc)
		return 0;

	return rproc->state == RPROC_RUNNING;
}

static const struct apu_core_ops mtk_apu_ops = {
	.register_core = mtk_apu_register_core,
	.alloc_prepare_request = mtk_apu_rpmsg_alloc,
	.send_request = mtk_apu_rpmsg_send,
	.handle_request = mtk_apu_handle_request,
	.is_ready = mtk_apu_is_ready,
};

static int apu_of_platform_probe(struct platform_device *pdev)
{
	struct apu_drm *apu;
	struct of_phandle_iterator it;
	u64 iova[2];
	int ret;

	apu = apu_dev_alloc(&pdev->dev);
	if (!apu)
		return -ENOMEM;

	of_phandle_iterator_init(&it, pdev->dev.of_node, "remoteproc", NULL, 0);
	while (of_phandle_iterator_next(&it) == 0) {
		struct rproc *rproc = rproc_get_by_phandle(it.phandle);
		struct apu_core *apu_core;

		if (!rproc) {
			of_node_put(it.node);
			ret = -EPROBE_DEFER;
			goto err_dev_remove;
		}

		apu_core = apu_core_alloc(apu, &mtk_apu_ops, rproc);
		if (!apu_core) {
			rproc_put(rproc);
			of_node_put(it.node);
			ret = -ENOMEM;
			goto err_dev_remove;
		}
	}

	ret = of_property_read_variable_u64_array(pdev->dev.of_node, "iova",
						  iova, ARRAY_SIZE(iova),
						  ARRAY_SIZE(iova));
	if (ret != ARRAY_SIZE(iova) || !iova[1]) {
		ret = -EINVAL;
		goto err_dev_remove;
	}

	init_iova_domain(&apu->iovad, PAGE_SIZE, PHYS_PFN(iova[0]));
	iova_domain_init_rcaches(&apu->iovad);
	apu->iova_limit_pfn = PHYS_PFN(iova[0] + iova[1]) - 1;

	ret = apu_dev_register(apu);
	if (ret)
		goto err_put_iovad;

	dev_info(&pdev->dev, "MT8183 APU DRM initialized (iova=0x%llx..0x%llx)\n",
		 iova[0], iova[0] + iova[1] - 1);

	return 0;

err_put_iovad:
	put_iova_domain(&apu->iovad);
err_dev_remove:
	apu_of_platform_remove(pdev);
	return ret;
}

static void apu_of_platform_remove(struct platform_device *pdev)
{
	struct apu_drm *apu = dev_get_drvdata(&pdev->dev);
	struct apu_core *core, *tmp;

	if (!apu)
		return;

	if (apu->base.registered) {
		apu_dev_unregister(apu);
		put_iova_domain(&apu->iovad);
	}

	list_for_each_entry_safe(core, tmp, &apu->cores, node) {
		struct rproc *rproc = core->priv;

		apu_core_free(core);
		if (rproc)
			rproc_put(rproc);
	}
}

static const struct of_device_id apu_platform_of_match[] = {
	{ .compatible = "mediatek,apu-drm" },
	{ /* sentinel */ },
};
MODULE_DEVICE_TABLE(of, apu_platform_of_match);

static struct platform_driver apu_platform_driver = {
	.probe = apu_of_platform_probe,
	.remove = apu_of_platform_remove,
	.driver = {
		.name = "mediatek-apu-drm",
		.of_match_table = apu_platform_of_match,
	},
};

static int apu_init_iovad(struct rproc *rproc, struct rpmsg_apu *apu)
{
	struct apu_drm *apu_drm = apu->core->apu;
	struct rproc_mem_entry *carveout;
	unsigned long base_pfn = apu_drm->iovad.start_pfn;
	unsigned long limit_pfn = apu_drm->iova_limit_pfn;

	list_for_each_entry(carveout, &rproc->carveouts, node) {
		unsigned long c_start, c_end;

		if (!carveout->len || carveout->da == FW_RSC_ADDR_ANY)
			continue;

		c_start = PHYS_PFN(carveout->da);
		c_end = PHYS_PFN(carveout->da + carveout->len - 1);
		if (c_end < base_pfn || c_start > limit_pfn)
			continue;

		c_start = max(c_start, base_pfn);
		c_end = min(c_end, limit_pfn);
		if (!reserve_iova(&apu_drm->iovad, c_start, c_end)) {
			dev_warn(&apu->rpdev->dev,
				 "carveout iova 0x%x..0x%zx already reserved\n",
				 carveout->da, carveout->da + carveout->len - 1);
		}
	}

	return 0;
}

static int apu_rpmsg_probe(struct rpmsg_device *rpdev)
{
	struct rpmsg_apu *apu;
	struct rproc *rproc;
	int ret;

	rproc = rproc_get_by_child(&rpdev->dev);
	if (!rproc)
		return -ENODEV;

	apu = devm_kzalloc(&rpdev->dev, sizeof(*apu), GFP_KERNEL);
	if (!apu)
		return -ENOMEM;
	apu->rpdev = rpdev;

	apu->core = apu_find_core_by_priv(rproc);
	if (!apu->core)
		return -EPROBE_DEFER;

	dev_set_drvdata(&rpdev->dev, apu);

	ret = apu_core_register(&rproc->dev, apu->core, apu);
	if (ret)
		return ret;

	ret = apu_init_iovad(rproc, apu);
	if (ret) {
		apu_core_remove(apu->core);
		return ret;
	}

	dev_info(&rpdev->dev, "APU RPMsg channel bound (device_id=%d)\n",
		 apu->core->device_id);

	return 0;
}

static void apu_rpmsg_remove(struct rpmsg_device *rpdev)
{
	struct rpmsg_apu *apu = dev_get_drvdata(&rpdev->dev);

	if (apu && apu->core)
		apu_core_remove(apu->core);
}

static const struct rpmsg_device_id apu_rpmsg_match[] = {
	{ "rpmsg-mt8183-apu0" },
	{ "rpmsg-mt8183-apu1" },
	{}
};
MODULE_DEVICE_TABLE(rpmsg, apu_rpmsg_match);

static struct rpmsg_driver apu_rpmsg_driver = {
	.probe = apu_rpmsg_probe,
	.remove = apu_rpmsg_remove,
	.callback = apu_rpmsg_callback,
	.id_table = apu_rpmsg_match,
	.drv = {
		.name = "apu_rpmsg",
	},
};

static int __init apu_rpmsg_init(void)
{
	int ret;

	ret = platform_driver_register(&apu_platform_driver);
	if (ret)
		return ret;

	ret = register_rpmsg_driver(&apu_rpmsg_driver);
	if (ret)
		platform_driver_unregister(&apu_platform_driver);

	return ret;
}
module_init(apu_rpmsg_init);

static void __exit apu_rpmsg_exit(void)
{
	unregister_rpmsg_driver(&apu_rpmsg_driver);
	platform_driver_unregister(&apu_platform_driver);
}
module_exit(apu_rpmsg_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Alexandre Bailon");
MODULE_DESCRIPTION("MediaTek MT8183 APU RPMsg/DRM glue driver");
