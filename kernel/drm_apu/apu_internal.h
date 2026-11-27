/* SPDX-License-Identifier: GPL-2.0 */
#ifndef __APU_INTERNAL_H__
#define __APU_INTERNAL_H__

#include <linux/iommu.h>
#include <linux/iova.h>

#include <drm/drm_drv.h>
#include <drm/drm_gem_dma_helper.h>
#include <drm/gpu_scheduler.h>

struct apu_gem_object {
	struct drm_gem_dma_object base;
	struct mutex mutex;
	struct sg_table *iommu_sgt;
	int iommu_refcount;
	size_t size;
	u32 iova;
	u32 offset;
};

struct apu_sched;
struct apu_core {
	int device_id;
	struct device *dev;
	const struct apu_core_ops *ops;
	struct apu_drm *apu;

	spinlock_t ctx_lock;
	struct list_head requests;

	struct list_head node;
	void *priv;
	void *dev_priv;

	struct apu_sched *sched;
	u32 flags;
};

struct apu_drm {
	struct drm_device base;
	struct device *dev;

	struct iommu_domain *domain;
	struct iova_domain iovad;
	unsigned long iova_limit_pfn;

	int (*mmap)(struct file *filp, struct vm_area_struct *vma);

	struct list_head cores;
	struct list_head node;

	struct ida ida;
};

struct apu_job {
	struct drm_sched_job base;

	struct kref refcount;

	struct apu_core *core;
	struct apu_drm *apu;

	/* Fence to be signaled by IRQ handler when the job is complete. */
	struct dma_fence *done_fence;

	__u32 cmd;

	/* Exclusive fences we have taken from the BOs to wait for */
	struct dma_fence **implicit_fences;
	struct drm_gem_object **bos;
	u32 bo_count;

	/* Fence to be signaled by drm-sched once its done with the job */
	struct dma_fence *render_done_fence;

	void *data_in;
	uint16_t size_in;
	void *data_out;
	uint16_t size_out;
	uint16_t result;
	uint16_t id;

	struct list_head node;
	struct drm_syncobj *sync_out;

	struct apu_event *event;

	void *request_data;
	int request_len;
};

struct apu_core_ops {
	int (*register_core)(struct apu_core *core);
	int (*alloc_prepare_request)(struct apu_job *job);
	int (*send_request)(struct apu_job *job);
	int (*handle_request)(struct apu_job *job, void *data, int len);
	int (*is_ready)(struct apu_core *core);
};

static inline struct apu_gem_object *to_apu_bo(struct drm_gem_object *obj)
{
	return container_of(to_drm_gem_dma_obj(obj), struct apu_gem_object,
			    base);
}

static inline void *apu_drm_priv(struct apu_core *core)
{
	return core->dev_priv;
}

struct apu_drm *apu_dev_alloc(struct device *dev);
int apu_dev_register(struct apu_drm *apu);
void apu_dev_unregister(struct apu_drm *apu);

struct apu_core *apu_core_alloc(struct apu_drm *apu,
				const struct apu_core_ops *ops, void *priv);
void apu_core_free(struct apu_core *core);
int apu_core_register(struct device *dev, struct apu_core *core, void *priv);
void apu_core_remove(struct apu_core *core);
struct apu_core *apu_find_core_by_priv(void *priv);

struct drm_gem_object *apu_gem_create_object(struct drm_device *dev,
					     size_t size);

int apu_bo_iommu_map(struct apu_drm *apu_drm, struct drm_gem_object *obj);
void apu_bo_iommu_unmap(struct apu_drm *apu_drm, struct apu_gem_object *obj);
int ioctl_gem_new(struct drm_device *dev, void *data,
		  struct drm_file *file_priv);
int ioctl_gem_iommu_map(struct drm_device *dev, void *data,
			struct drm_file *file_priv);
int ioctl_gem_iommu_unmap(struct drm_device *dev, void *data,
			  struct drm_file *file_priv);
int ioctl_gem_queue(struct drm_device *dev, void *data,
		    struct drm_file *file_priv);
int ioctl_gem_dequeue(struct drm_device *dev, void *data,
		      struct drm_file *file_priv);
int ioctl_apu_state(struct drm_device *dev, void *data,
		    struct drm_file *file_priv);
int apu_drm_callback(struct apu_core *core, uint16_t job_id, void *data, int len);

int apu_drm_job_init(struct apu_core *core);
void apu_sched_fini(struct apu_core *core);

#endif /* __APU_INTERNAL_H__ */
