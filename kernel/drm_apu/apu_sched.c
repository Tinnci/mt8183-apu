// SPDX-License-Identifier: GPL-2.0
//
// Copyright 2020 BayLibre SAS
// Forward-ported & hardened for MT8183 on Linux 6.18.

#include <linux/dma-resv.h>
#include <linux/idr.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include <drm/apu_drm.h>
#include <drm/drm_gem.h>
#include <drm/drm_syncobj.h>
#include <drm/gpu_scheduler.h>

#include "apu_internal.h"

struct apu_queue_state {
	struct drm_gpu_scheduler sched;
	u64 fence_context;
	u64 seqno;
};

struct apu_request {
	struct list_head node;
	struct apu_job *job;
};

struct apu_sched {
	struct apu_queue_state apu_queue;
	spinlock_t job_lock;
	struct drm_sched_entity sched_entity;
};

struct apu_event {
	struct drm_pending_event pending_event;
	union {
		struct drm_event base;
		struct apu_job_event job_event;
	};
};

static DEFINE_IDA(req_ida);
static LIST_HEAD(complete_node);
static DEFINE_SPINLOCK(complete_lock);

static struct apu_core *get_apu_core(struct apu_drm *apu, u32 device_id)
{
	struct apu_core *core;

	list_for_each_entry(core, &apu->cores, node) {
		if (core->device_id == (int)device_id)
			return core;
	}

	return NULL;
}

static void apu_core_update_state(struct apu_core *core)
{
	if (core->ops->is_ready(core) && core->sched)
		core->flags |= APU_ONLINE;
	else
		core->flags &= ~APU_ONLINE;
}

static int apu_core_is_running(struct apu_core *core)
{
	apu_core_update_state(core);

	return !!(core->flags & APU_ONLINE);
}

static void apu_set_online(struct apu_core *core)
{
	core->flags |= APU_ONLINE;
}

static void apu_set_offline(struct apu_core *core)
{
	core->flags &= ~APU_ONLINE;
}

int apu_drm_callback(struct apu_core *core, uint16_t job_id, void *data, int len)
{
	struct apu_request *apu_req, *tmp;
	struct apu_job *matched = NULL;
	unsigned long flags;
	unsigned long cflags;
	int ret = -EINVAL;

	spin_lock_irqsave(&core->ctx_lock, flags);
	list_for_each_entry_safe(apu_req, tmp, &core->requests, node) {
		struct apu_job *job = apu_req->job;

		if (job && job_id == job->id) {
			ret = core->ops->handle_request(job, data, len);
			if (job->sync_out)
				kref_get(&job->refcount);
			list_del(&apu_req->node);
			kfree(apu_req);
			matched = job;
			break;
		}
	}
	spin_unlock_irqrestore(&core->ctx_lock, flags);

	if (matched) {
		ida_free(&req_ida, matched->id);
		if (matched->sync_out) {
			spin_lock_irqsave(&complete_lock, cflags);
			list_add_tail(&matched->node, &complete_node);
			spin_unlock_irqrestore(&complete_lock, cflags);
		}
		if (matched->event) {
			drm_send_event(&matched->apu->base,
				       &matched->event->pending_event);
			matched->event = NULL;
		}
		dma_fence_signal(matched->done_fence);
	}

	return ret;
}
EXPORT_SYMBOL_GPL(apu_drm_callback);

static void apu_job_cleanup(struct kref *ref)
{
	struct apu_job *job = container_of(ref, struct apu_job, refcount);
	unsigned int i;

	if (job->implicit_fences) {
		for (i = 0; i < job->bo_count; i++)
			dma_fence_put(job->implicit_fences[i]);
		kvfree(job->implicit_fences);
	}
	dma_fence_put(job->done_fence);
	dma_fence_put(job->render_done_fence);

	if (job->bos) {
		for (i = 0; i < job->bo_count; i++) {
			struct apu_gem_object *apu_obj = to_apu_bo(job->bos[i]);

			if (job->apu->domain)
				apu_bo_iommu_unmap(job->apu, apu_obj);
			drm_gem_object_put(job->bos[i]);
		}

		kvfree(job->bos);
	}

	if (job->sync_out)
		drm_syncobj_put(job->sync_out);
	kfree(job->data_out);
	kfree(job->data_in);
	kfree(job);
}

static void apu_job_put(struct apu_job *job)
{
	kref_put(&job->refcount, apu_job_cleanup);
}

static void apu_acquire_object_fences(struct drm_gem_object **bos,
				      int bo_count,
				      struct dma_fence **implicit_fences)
{
	int i;

	for (i = 0; i < bo_count; i++)
		dma_resv_get_singleton(bos[i]->resv, DMA_RESV_USAGE_KERNEL,
				       &implicit_fences[i]);
}

static void apu_attach_object_fences(struct drm_gem_object **bos,
				     int bo_count, struct dma_fence *fence)
{
	int i;

	for (i = 0; i < bo_count; i++) {
		dma_resv_reserve_fences(bos[i]->resv, 1);
		dma_resv_add_fence(bos[i]->resv, fence, DMA_RESV_USAGE_KERNEL);
	}
}

static int apu_job_push(struct drm_file *file_priv, struct apu_job *job)
{
	struct drm_sched_entity *entity = &job->core->sched->sched_entity;
	struct ww_acquire_ctx acquire_ctx;
	int ret = 0;
	u32 i;

	ret = drm_gem_lock_reservations(job->bos, job->bo_count, &acquire_ctx);
	if (ret)
		return ret;

	ret = drm_sched_job_init(&job->base, entity, 1, file_priv,
				 file_priv->client_id);
	if (ret)
		goto unlock;

	for (i = 0; i < job->bo_count; i++) {
		ret = drm_sched_job_add_implicit_dependencies(&job->base,
							      job->bos[i],
							      true);
		if (ret) {
			drm_sched_job_cleanup(&job->base);
			goto unlock;
		}
	}

	drm_sched_job_arm(&job->base);
	job->render_done_fence = dma_fence_get(&job->base.s_fence->finished);

	kref_get(&job->refcount);	/* put by scheduler job_free */
	apu_acquire_object_fences(job->bos, job->bo_count,
				  job->implicit_fences);

	drm_sched_entity_push_job(&job->base);

	apu_attach_object_fences(job->bos, job->bo_count,
				 job->render_done_fence);

unlock:
	drm_gem_unlock_reservations(job->bos, job->bo_count, &acquire_ctx);

	return ret;
}

static const char *apu_fence_get_driver_name(struct dma_fence *fence)
{
	return "apu";
}

static const char *apu_fence_get_timeline_name(struct dma_fence *fence)
{
	return "apu-0";
}

static void apu_fence_release(struct dma_fence *f)
{
	kfree(f);
}

static const struct dma_fence_ops apu_fence_ops = {
	.get_driver_name = apu_fence_get_driver_name,
	.get_timeline_name = apu_fence_get_timeline_name,
	.release = apu_fence_release,
};

static struct dma_fence *apu_fence_create(struct apu_sched *sched)
{
	struct dma_fence *fence;
	struct apu_queue_state *apu_queue = &sched->apu_queue;

	fence = kzalloc(sizeof(*fence), GFP_KERNEL);
	if (!fence)
		return ERR_PTR(-ENOMEM);

	dma_fence_init(fence, &apu_fence_ops, &sched->job_lock,
		       apu_queue->fence_context, apu_queue->seqno++);

	return fence;
}

static struct apu_job *to_apu_job(struct drm_sched_job *sched_job)
{
	return container_of(sched_job, struct apu_job, base);
}

static int apu_job_hw_submit(struct apu_job *job)
{
	int ret;
	struct apu_core *core = job->core;
	struct apu_request *apu_req;
	unsigned long flags;

	ret = ida_alloc_range(&req_ida, 0, 0xffff, GFP_KERNEL);
	if (ret < 0)
		return ret;
	job->id = (u16)ret;

	ret = core->ops->alloc_prepare_request(job);
	if (ret || !job->request_data || !job->request_len) {
		ret = ret ? ret : -ENOMEM;
		goto err_ida_remove;
	}

	apu_req = kzalloc(sizeof(*apu_req), GFP_KERNEL);
	if (!apu_req) {
		ret = -ENOMEM;
		goto err_free_data;
	}

	apu_req->job = job;
	spin_lock_irqsave(&core->ctx_lock, flags);
	list_add_tail(&apu_req->node, &core->requests);
	spin_unlock_irqrestore(&core->ctx_lock, flags);

	ret = core->ops->send_request(job);
	if (ret < 0)
		goto err_del_req;

	kfree(job->request_data);
	job->request_data = NULL;

	return 0;

err_del_req:
	spin_lock_irqsave(&core->ctx_lock, flags);
	list_del(&apu_req->node);
	spin_unlock_irqrestore(&core->ctx_lock, flags);
	kfree(apu_req);
err_free_data:
	kfree(job->request_data);
	job->request_data = NULL;
err_ida_remove:
	ida_free(&req_ida, job->id);

	return ret;
}

static struct dma_fence *apu_job_run(struct drm_sched_job *sched_job)
{
	struct apu_job *job = to_apu_job(sched_job);
	struct dma_fence *fence;
	int ret;

	if (unlikely(job->base.s_fence->finished.error))
		return NULL;

	fence = apu_fence_create(job->core->sched);
	if (IS_ERR(fence))
		return NULL;

	job->done_fence = dma_fence_get(fence);

	ret = apu_job_hw_submit(job);
	if (ret) {
		dma_fence_set_error(fence, ret);
		dma_fence_signal(fence);
	}

	return fence;
}

static enum drm_gpu_sched_stat apu_job_timedout(struct drm_sched_job *sched_job)
{
	struct apu_request *apu_req, *tmp;
	struct apu_job *job = to_apu_job(sched_job);
	struct apu_job *matched = NULL;
	unsigned long flags, cflags;

	if (job->done_fence && dma_fence_is_signaled(job->done_fence))
		return DRM_GPU_SCHED_STAT_NO_HANG;

	spin_lock_irqsave(&job->core->ctx_lock, flags);
	list_for_each_entry_safe(apu_req, tmp, &job->core->requests, node) {
		if (apu_req->job == job) {
			if (job->sync_out)
				kref_get(&job->refcount);
			list_del(&apu_req->node);
			kfree(apu_req);
			matched = job;
			break;
		}
	}
	spin_unlock_irqrestore(&job->core->ctx_lock, flags);

	if (matched) {
		matched->result = ETIMEDOUT;
		ida_free(&req_ida, matched->id);
		if (matched->sync_out) {
			spin_lock_irqsave(&complete_lock, cflags);
			list_add_tail(&matched->node, &complete_node);
			spin_unlock_irqrestore(&complete_lock, cflags);
		}
		if (matched->event) {
			drm_send_event(&matched->apu->base,
				       &matched->event->pending_event);
			matched->event = NULL;
		}
		if (matched->done_fence)
			dma_fence_signal(matched->done_fence);
	}

	return DRM_GPU_SCHED_STAT_NO_HANG;
}

static void apu_job_free(struct drm_sched_job *sched_job)
{
	struct apu_job *job = to_apu_job(sched_job);

	drm_sched_job_cleanup(sched_job);
	apu_job_put(job);
}

static const struct drm_sched_backend_ops apu_sched_ops = {
	.run_job = apu_job_run,
	.timedout_job = apu_job_timedout,
	.free_job = apu_job_free,
};

int apu_drm_job_init(struct apu_core *core)
{
	struct drm_gpu_scheduler *sched;
	struct apu_sched *apu_sched;
	struct drm_sched_init_args sched_args = {
		.ops = &apu_sched_ops,
		.num_rqs = DRM_SCHED_PRIORITY_COUNT,
		.credit_limit = 1,
		.hang_limit = 0,
		.timeout = msecs_to_jiffies(15000),
		.name = "apu_js",
		.dev = core->dev,
	};
	int ret;

	apu_sched = devm_kzalloc(core->dev, sizeof(*apu_sched), GFP_KERNEL);
	if (!apu_sched)
		return -ENOMEM;

	spin_lock_init(&apu_sched->job_lock);
	sched = &apu_sched->apu_queue.sched;
	apu_sched->apu_queue.fence_context = dma_fence_context_alloc(1);

	ret = drm_sched_init(sched, &sched_args);
	if (ret) {
		dev_err(core->dev, "Failed to create scheduler: %d\n", ret);
		return ret;
	}

	ret = drm_sched_entity_init(&apu_sched->sched_entity,
				    DRM_SCHED_PRIORITY_NORMAL,
				    &sched, 1, NULL);
	if (ret) {
		dev_err(core->dev, "Failed to initialize scheduler entity: %d\n", ret);
		drm_sched_fini(sched);
		return ret;
	}

	core->sched = apu_sched;
	apu_set_online(core);

	return 0;
}

void apu_sched_fini(struct apu_core *core)
{
	struct apu_request *apu_req, *tmp;
	unsigned long flags;

	apu_set_offline(core);
	if (!core->sched)
		return;

	drm_sched_entity_destroy(&core->sched->sched_entity);
	drm_sched_fini(&core->sched->apu_queue.sched);

	spin_lock_irqsave(&core->ctx_lock, flags);
	list_for_each_entry_safe(apu_req, tmp, &core->requests, node) {
		list_del(&apu_req->node);
		kfree(apu_req);
	}
	spin_unlock_irqrestore(&core->ctx_lock, flags);

	devm_kfree(core->dev, core->sched);
	core->sched = NULL;
}

static int apu_lookup_bos(struct drm_device *dev, struct drm_file *file_priv,
			  struct drm_apu_gem_queue *args, struct apu_job *job)
{
	void __user *bo_handles;
	unsigned int i, mapped = 0;
	int ret;

	job->bo_count = args->bo_handle_count;
	if (!job->bo_count)
		return 0;

	job->implicit_fences = kvmalloc_array(job->bo_count,
					      sizeof(struct dma_fence *),
					      GFP_KERNEL | __GFP_ZERO);
	if (!job->implicit_fences)
		return -ENOMEM;

	bo_handles = (void __user *)(uintptr_t)args->bo_handles;
	ret = drm_gem_objects_lookup(file_priv, bo_handles,
				     job->bo_count, &job->bos);
	if (ret) {
		kvfree(job->implicit_fences);
		job->implicit_fences = NULL;
		return ret;
	}

	if (!job->apu->domain)
		return 0;

	for (i = 0; i < job->bo_count; i++) {
		ret = apu_bo_iommu_map(job->apu, job->bos[i]);
		if (ret)
			goto err_iommu_map;
		mapped++;
	}

	return 0;

err_iommu_map:
	for (i = 0; i < mapped; i++)
		apu_bo_iommu_unmap(job->apu, to_apu_bo(job->bos[i]));
	for (i = 0; i < job->bo_count; i++)
		drm_gem_object_put(job->bos[i]);
	kvfree(job->implicit_fences);
	kvfree(job->bos);
	job->implicit_fences = NULL;
	job->bos = NULL;
	job->bo_count = 0;

	return ret;
}

int ioctl_gem_queue(struct drm_device *dev, void *data,
		    struct drm_file *file_priv)
{
	struct apu_drm *apu = dev->dev_private;
	struct drm_apu_gem_queue *args = data;
	struct apu_event *event;
	struct apu_core *core;
	struct drm_syncobj *sync_out = NULL;
	struct apu_job *job;
	int ret = 0;

	core = get_apu_core(apu, args->device);
	if (!core || !apu_core_is_running(core))
		return -ENODEV;

	if (args->out_sync > 0) {
		sync_out = drm_syncobj_find(file_priv, args->out_sync);
		if (!sync_out)
			return -ENODEV;
	}

	job = kzalloc(sizeof(*job), GFP_KERNEL);
	if (!job) {
		ret = -ENOMEM;
		goto fail_out_sync;
	}

	kref_init(&job->refcount);

	job->apu = apu;
	job->core = core;
	job->cmd = args->cmd;
	job->size_in = args->size_in;
	job->size_out = args->size_out;
	job->sync_out = sync_out;
	if (sync_out)
		drm_syncobj_get(sync_out);

	if (job->size_in) {
		job->data_in = kmalloc(job->size_in, GFP_KERNEL);
		if (!job->data_in) {
			ret = -ENOMEM;
			goto fail_job;
		}

		if (copy_from_user(job->data_in,
				   (void __user *)(uintptr_t)args->data,
				   job->size_in)) {
			ret = -EFAULT;
			goto fail_job;
		}
	}

	if (job->size_out) {
		job->data_out = kzalloc(job->size_out, GFP_KERNEL);
		if (!job->data_out) {
			ret = -ENOMEM;
			goto fail_job;
		}
	}

	ret = apu_lookup_bos(dev, file_priv, args, job);
	if (ret)
		goto fail_job;

	event = kzalloc(sizeof(*event), GFP_KERNEL);
	if (event) {
		event->base.length = sizeof(struct apu_job_event);
		event->base.type = APU_JOB_COMPLETED;
		event->job_event.out_sync = args->out_sync;
		if (drm_event_reserve_init(dev, file_priv, &event->pending_event,
					   &event->base) == 0) {
			job->event = event;
		} else {
			kfree(event);
			job->event = NULL;
		}
	}

	ret = apu_job_push(file_priv, job);
	if (ret) {
		if (job->event) {
			drm_event_cancel_free(dev, &job->event->pending_event);
			job->event = NULL;
		}
		goto fail_job;
	}

	if (sync_out)
		drm_syncobj_replace_fence(sync_out, job->render_done_fence);

fail_job:
	apu_job_put(job);
fail_out_sync:
	if (sync_out)
		drm_syncobj_put(sync_out);

	return ret;
}

int ioctl_gem_dequeue(struct drm_device *dev, void *data,
		      struct drm_file *file_priv)
{
	struct drm_apu_gem_dequeue *args = data;
	struct drm_syncobj *sync_out = NULL;
	struct apu_job *entry, *job = NULL;
	unsigned long flags;
	int ret = 0;

	if (!args->out_sync)
		return -EINVAL;

	sync_out = drm_syncobj_find(file_priv, args->out_sync);
	if (!sync_out)
		return -ENODEV;

	spin_lock_irqsave(&complete_lock, flags);
	list_for_each_entry(entry, &complete_node, node) {
		if (entry->sync_out == sync_out) {
			list_del(&entry->node);
			job = entry;
			break;
		}
	}
	spin_unlock_irqrestore(&complete_lock, flags);

	if (job) {
		if (job->data_out && job->size_out) {
			if (copy_to_user((void __user *)(uintptr_t)args->data,
					 job->data_out, job->size_out))
				ret = -EFAULT;
			args->size = job->size_out;
		} else {
			args->size = 0;
		}
		args->result = job->result;
		apu_job_put(job);
	} else {
		ret = -ENOENT;
	}

	drm_syncobj_put(sync_out);

	return ret;
}

int ioctl_apu_state(struct drm_device *dev, void *data,
		    struct drm_file *file_priv)
{
	struct apu_drm *apu = dev->dev_private;
	struct drm_apu_state *args = data;
	struct apu_core *core;

	args->flags = 0;

	core = get_apu_core(apu, args->device);
	if (!core)
		return -ENODEV;

	apu_core_update_state(core);
	args->flags |= core->flags;

	return 0;
}
