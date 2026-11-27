// SPDX-License-Identifier: GPL-2.0
//
// Copyright 2020 BayLibre SAS

#include <linux/iommu.h>
#include <linux/iova.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include <drm/drm_gem_dma_helper.h>

#include <uapi/drm/apu_drm.h>

#include "apu_internal.h"

static void apu_gem_object_free(struct drm_gem_object *obj)
{
	struct apu_gem_object *apu_obj = to_apu_bo(obj);
	struct apu_drm *apu_drm = obj->dev->dev_private;

	if (apu_drm && apu_drm->domain) {
		mutex_lock(&apu_obj->mutex);
		while (apu_obj->iommu_refcount > 0 && apu_obj->iommu_sgt) {
			mutex_unlock(&apu_obj->mutex);
			apu_bo_iommu_unmap(apu_drm, apu_obj);
			mutex_lock(&apu_obj->mutex);
		}
		mutex_unlock(&apu_obj->mutex);
	}

	drm_gem_dma_object_free(obj);
}

static const struct drm_gem_object_funcs apu_gem_object_funcs = {
	.free = apu_gem_object_free,
	.print_info = drm_gem_dma_object_print_info,
	.get_sg_table = drm_gem_dma_object_get_sg_table,
	.vmap = drm_gem_dma_object_vmap,
	.mmap = drm_gem_dma_object_mmap,
	.vm_ops = &drm_gem_dma_vm_ops,
};

struct drm_gem_object *apu_gem_create_object(struct drm_device *dev,
					     size_t size)
{
	struct apu_gem_object *apu_obj;

	apu_obj = kzalloc(sizeof(*apu_obj), GFP_KERNEL);
	if (!apu_obj)
		return ERR_PTR(-ENOMEM);

	mutex_init(&apu_obj->mutex);
	apu_obj->base.base.funcs = &apu_gem_object_funcs;

	return &apu_obj->base.base;
}

int ioctl_gem_new(struct drm_device *dev, void *data,
		  struct drm_file *file_priv)
{
	struct drm_apu_gem_new *args = data;
	struct drm_gem_dma_object *dma_obj;
	struct apu_gem_object *apu_obj;
	struct drm_gem_object *gem_obj;
	size_t aligned_size;
	int ret;

	if (!args->size)
		return -EINVAL;

	aligned_size = PAGE_ALIGN(args->size);
	dma_obj = drm_gem_dma_create(dev, aligned_size);
	if (IS_ERR(dma_obj))
		return PTR_ERR(dma_obj);

	gem_obj = &dma_obj->base;
	apu_obj = to_apu_bo(gem_obj);

	/*
	 * Save the size of buffer expected by application instead of the
	 * page-aligned one.
	 */
	apu_obj->size = args->size;
	apu_obj->offset = 0;
	apu_obj->iommu_refcount = 0;

	ret = drm_gem_handle_create(file_priv, gem_obj, &args->handle);
	drm_gem_object_put(gem_obj);
	if (ret)
		return ret;

	args->offset = drm_vma_node_offset_addr(&gem_obj->vma_node);

	return 0;
}

static void __apu_bo_iommu_unmap_locked(struct apu_drm *apu_drm,
					struct apu_gem_object *obj,
					int mapped_nents)
{
	unsigned long iova_pfn = PHYS_PFN(obj->iova);
	size_t mapped_len = 0;
	int i;

	for (i = 0; i < mapped_nents; i++) {
		size_t seg_len = PAGE_ALIGN(obj->iommu_sgt->sgl[i].length);

		iommu_unmap(apu_drm->domain, PFN_PHYS(iova_pfn), seg_len);
		iova_pfn += PHYS_PFN(seg_len);
		mapped_len += seg_len;
	}

	sg_free_table(obj->iommu_sgt);
	kfree(obj->iommu_sgt);
	obj->iommu_sgt = NULL;

	free_iova(&apu_drm->iovad, PHYS_PFN(obj->iova));
	obj->iova = 0;
}

void apu_bo_iommu_unmap(struct apu_drm *apu_drm, struct apu_gem_object *obj)
{
	mutex_lock(&obj->mutex);
	if (!obj->iommu_sgt || obj->iommu_refcount <= 0) {
		mutex_unlock(&obj->mutex);
		return;
	}

	obj->iommu_refcount--;
	if (obj->iommu_refcount) {
		mutex_unlock(&obj->mutex);
		return;
	}

	__apu_bo_iommu_unmap_locked(apu_drm, obj, obj->iommu_sgt->nents);
	mutex_unlock(&obj->mutex);
}

static struct sg_table *apu_get_sg_table(struct drm_gem_object *obj)
{
	if (obj->funcs && obj->funcs->get_sg_table)
		return obj->funcs->get_sg_table(obj);
	return ERR_PTR(-EINVAL);
}

int apu_bo_iommu_map(struct apu_drm *apu_drm, struct drm_gem_object *obj)
{
	struct apu_gem_object *apu_obj = to_apu_bo(obj);
	struct scatterlist *sgl;
	unsigned long iova_pfn;
	unsigned long cur_pfn;
	phys_addr_t phys;
	size_t total_buf_space;
	int ret;
	int i;

	mutex_lock(&apu_obj->mutex);
	apu_obj->iommu_refcount++;
	if (apu_obj->iommu_refcount != 1) {
		mutex_unlock(&apu_obj->mutex);
		return 0;
	}

	apu_obj->iommu_sgt = apu_get_sg_table(obj);
	if (IS_ERR(apu_obj->iommu_sgt)) {
		ret = PTR_ERR(apu_obj->iommu_sgt);
		apu_obj->iommu_sgt = NULL;
		apu_obj->iommu_refcount--;
		mutex_unlock(&apu_obj->mutex);
		return ret;
	}

	total_buf_space = obj->size;
	iova_pfn = alloc_iova_fast(&apu_drm->iovad,
				   total_buf_space >> PAGE_SHIFT,
				   apu_drm->iova_limit_pfn, true);
	if (!iova_pfn) {
		dev_err(apu_drm->dev, "Failed to allocate iova address\n");
		sg_free_table(apu_obj->iommu_sgt);
		kfree(apu_obj->iommu_sgt);
		apu_obj->iommu_sgt = NULL;
		apu_obj->iommu_refcount--;
		mutex_unlock(&apu_obj->mutex);
		return -ENOMEM;
	}

	apu_obj->iova = PFN_PHYS(iova_pfn);
	cur_pfn = iova_pfn;
	sgl = apu_obj->iommu_sgt->sgl;
	for (i = 0; i < apu_obj->iommu_sgt->nents; i++) {
		size_t seg_len = PAGE_ALIGN(sgl[i].length);

		phys = page_to_phys(sg_page(&sgl[i]));
		ret = iommu_map(apu_drm->domain, PFN_PHYS(cur_pfn), phys,
				seg_len, IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
		if (ret) {
			dev_err(apu_drm->dev, "Failed to iommu map: %d\n", ret);
			__apu_bo_iommu_unmap_locked(apu_drm, apu_obj, i);
			apu_obj->iommu_refcount--;
			mutex_unlock(&apu_obj->mutex);
			return ret;
		}
		cur_pfn += PHYS_PFN(seg_len);
	}
	mutex_unlock(&apu_obj->mutex);

	return 0;
}

int ioctl_gem_iommu_map(struct drm_device *dev, void *data,
			struct drm_file *file_priv)
{
	struct apu_drm *apu_drm = dev->dev_private;
	struct drm_apu_gem_iommu_map *args = data;
	struct drm_gem_object **bos;
	void __user *bo_handles;
	u64 *das;
	int ret = 0;
	int mapped = 0;
	u32 i;

	if (!apu_drm->domain)
		return -ENODEV;

	if (!args->bo_handle_count)
		return 0;

	das = kvmalloc_array(args->bo_handle_count, sizeof(*das), GFP_KERNEL);
	if (!das)
		return -ENOMEM;

	bo_handles = (void __user *)(uintptr_t)args->bo_handles;
	ret = drm_gem_objects_lookup(file_priv, bo_handles,
				     args->bo_handle_count, &bos);
	if (ret) {
		kvfree(das);
		return ret;
	}

	for (i = 0; i < args->bo_handle_count; i++) {
		ret = apu_bo_iommu_map(apu_drm, bos[i]);
		if (ret)
			break;
		mapped++;
		das[i] = to_apu_bo(bos[i])->iova + to_apu_bo(bos[i])->offset;
	}

	if (!ret && copy_to_user((void __user *)(uintptr_t)args->bo_device_addresses,
				 das, args->bo_handle_count * sizeof(u64)))
		ret = -EFAULT;

	if (ret) {
		for (i = 0; i < mapped; i++)
			apu_bo_iommu_unmap(apu_drm, to_apu_bo(bos[i]));
	}

	for (i = 0; i < args->bo_handle_count; i++)
		drm_gem_object_put(bos[i]);

	kvfree(das);
	kvfree(bos);

	return ret;
}

int ioctl_gem_iommu_unmap(struct drm_device *dev, void *data,
			  struct drm_file *file_priv)
{
	struct apu_drm *apu_drm = dev->dev_private;
	struct drm_apu_gem_iommu_map *args = data;
	struct drm_gem_object **bos;
	void __user *bo_handles;
	int ret;
	u32 i;

	if (!apu_drm->domain)
		return -ENODEV;

	if (!args->bo_handle_count)
		return 0;

	bo_handles = (void __user *)(uintptr_t)args->bo_handles;
	ret = drm_gem_objects_lookup(file_priv, bo_handles,
				     args->bo_handle_count, &bos);
	if (ret)
		return ret;

	for (i = 0; i < args->bo_handle_count; i++) {
		apu_bo_iommu_unmap(apu_drm, to_apu_bo(bos[i]));
		drm_gem_object_put(bos[i]);
	}

	kvfree(bos);

	return 0;
}
