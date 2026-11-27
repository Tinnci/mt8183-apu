// SPDX-License-Identifier: GPL-2.0
//
// Copyright 2020 BayLibre SAS

#include <linux/list.h>
#include <linux/module.h>

#include <drm/apu_drm.h>
#include <drm/drm_drv.h>
#include <drm/drm_gem_dma_helper.h>
#include <drm/drm_ioctl.h>

#include "apu_internal.h"

static LIST_HEAD(apu_devices);

static const struct drm_ioctl_desc ioctls[] = {
	DRM_IOCTL_DEF_DRV(APU_STATE, ioctl_apu_state, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(APU_GEM_NEW, ioctl_gem_new, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(APU_GEM_QUEUE, ioctl_gem_queue, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(APU_GEM_DEQUEUE, ioctl_gem_dequeue, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(APU_GEM_IOMMU_MAP, ioctl_gem_iommu_map, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(APU_GEM_IOMMU_UNMAP, ioctl_gem_iommu_unmap, DRM_RENDER_ALLOW),
};

static int apu_drm_gem_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct drm_file *priv = filp->private_data;
	struct drm_device *dev = priv->minor->dev;
	struct apu_drm *apu = dev->dev_private;

	if (apu->mmap)
		return apu->mmap(filp, vma);

	return drm_gem_mmap(filp, vma);
}

static const struct file_operations apu_drm_ops = {
	.owner          = THIS_MODULE,
	.open           = drm_open,
	.release        = drm_release,
	.unlocked_ioctl = drm_ioctl,
	.compat_ioctl   = drm_compat_ioctl,
	.poll           = drm_poll,
	.read           = drm_read,
	.llseek         = noop_llseek,
	.mmap           = apu_drm_gem_mmap,
	.fop_flags      = FOP_UNSIGNED_OFFSET,
	DRM_GEM_DMA_UNMAPPED_AREA_FOPS
};

static const struct drm_driver apu_drm_driver = {
	.driver_features   = DRIVER_GEM | DRIVER_RENDER | DRIVER_SYNCOBJ,
	.name              = "drm_apu",
	.desc              = "APU DRM driver",
	.major             = 1,
	.minor             = 0,
	.patchlevel        = 0,
	.ioctls            = ioctls,
	.num_ioctls        = ARRAY_SIZE(ioctls),
	.fops              = &apu_drm_ops,
	.gem_create_object = apu_gem_create_object,
	DRM_GEM_DMA_DRIVER_OPS,
};

struct apu_drm *apu_dev_alloc(struct device *dev)
{
	struct drm_device *drm;
	struct apu_drm *apu;

	apu = devm_drm_dev_alloc(dev, &apu_drm_driver, typeof(*apu), base);
	if (IS_ERR(apu))
		return NULL;
	INIT_LIST_HEAD(&apu->cores);

	apu->dev = dev;
	ida_init(&apu->ida);
	drm = &apu->base;
	drm->dev_private = apu;

	dev_set_drvdata(dev, apu);

	return apu;
}
EXPORT_SYMBOL_GPL(apu_dev_alloc);

int apu_dev_register(struct apu_drm *apu)
{
	struct drm_device *drm = &apu->base;
	int ret;

	ret = drm_dev_register(drm, 0);
	if (ret)
		return ret;

	list_add(&apu->node, &apu_devices);

	return 0;
}
EXPORT_SYMBOL_GPL(apu_dev_register);

void apu_dev_unregister(struct apu_drm *apu)
{
	struct drm_device *drm = &apu->base;

	if (!drm->registered)
		return;

	list_del(&apu->node);
	drm_dev_unregister(drm);
}
EXPORT_SYMBOL_GPL(apu_dev_unregister);

struct apu_core *apu_core_alloc(struct apu_drm *apu,
				const struct apu_core_ops *ops, void *priv)
{
	struct apu_core *core;

	if (!ops || !ops->alloc_prepare_request || !ops->send_request ||
	    !ops->handle_request || !ops->is_ready)
		return NULL;

	core = devm_kzalloc(apu->dev, sizeof(*core), GFP_KERNEL);
	if (!core)
		return NULL;

	core->device_id = ida_alloc(&apu->ida, GFP_KERNEL);
	if (core->device_id < 0)
		return NULL;

	core->apu = apu;
	core->priv = priv;
	core->ops = ops;
	spin_lock_init(&core->ctx_lock);
	INIT_LIST_HEAD(&core->requests);

	list_add(&core->node, &apu->cores);

	return core;
}
EXPORT_SYMBOL_GPL(apu_core_alloc);

void apu_core_free(struct apu_core *core)
{
	ida_free(&core->apu->ida, core->device_id);
	list_del(&core->node);
}
EXPORT_SYMBOL_GPL(apu_core_free);

int apu_core_register(struct device *dev, struct apu_core *core, void *priv)
{
	int ret;

	core->dev_priv = priv;
	core->dev = dev;

	if (core->ops->register_core) {
		ret = core->ops->register_core(core);
		if (ret)
			return ret;
	}

	return apu_drm_job_init(core);
}
EXPORT_SYMBOL_GPL(apu_core_register);

void apu_core_remove(struct apu_core *core)
{
	if (core->sched)
		apu_sched_fini(core);
	core->dev_priv = NULL;
}
EXPORT_SYMBOL_GPL(apu_core_remove);

struct apu_core *apu_find_core_by_priv(void *priv)
{
	struct apu_drm *apu;
	struct apu_core *core;

	list_for_each_entry(apu, &apu_devices, node) {
		list_for_each_entry(core, &apu->cores, node) {
			if (core->priv == priv)
				return core;
		}
	}

	return NULL;
}
EXPORT_SYMBOL_GPL(apu_find_core_by_priv);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Alexandre Bailon");
MODULE_DESCRIPTION("APU DRM core driver");
