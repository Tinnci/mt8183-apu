#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "mtk_apu_user.h"
#include "apu_drm.h"

#include <drm.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct mtk_apu_ctx {
	int fd;
	pthread_mutex_t ioctl_lock;
};

static int xioctl(int fd, unsigned long req, void *arg)
{
	int ret;
	do {
		ret = ioctl(fd, req, arg);
	} while (ret < 0 && errno == EINTR);
	return ret < 0 ? -errno : 0;
}

static uint64_t now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

mtk_apu_ctx_t *mtk_apu_open(void)
{
	char path[64];

	for (int minor = 128; minor < 144; minor++) {
		snprintf(path, sizeof(path), "/dev/dri/renderD%d", minor);
		int fd = open(path, O_RDWR | O_CLOEXEC | O_NONBLOCK);
		if (fd < 0)
			continue;

		char name[32] = {0};
		char date[16] = {0};
		char desc[64] = {0};
		struct drm_version ver = {
			.name_len = sizeof(name) - 1,
			.name = name,
			.date_len = sizeof(date) - 1,
			.date = date,
			.desc_len = sizeof(desc) - 1,
			.desc = desc,
		};

		if (xioctl(fd, DRM_IOCTL_VERSION, &ver) == 0 &&
		    strcmp(name, "drm_apu") == 0) {
			mtk_apu_ctx_t *ctx = calloc(1, sizeof(*ctx));
			if (!ctx) {
				close(fd);
				return NULL;
			}
			ctx->fd = fd;
			pthread_mutex_init(&ctx->ioctl_lock, NULL);
			return ctx;
		}
		close(fd);
	}

	return NULL;
}

void mtk_apu_close(mtk_apu_ctx_t *ctx)
{
	if (!ctx)
		return;
	pthread_mutex_destroy(&ctx->ioctl_lock);
	if (ctx->fd >= 0)
		close(ctx->fd);
	free(ctx);
}

int mtk_apu_is_online(mtk_apu_ctx_t *ctx, uint32_t core)
{
	if (!ctx)
		return -EINVAL;
	struct drm_apu_state st = { .device = core, .flags = 0 };
	int ret = xioctl(ctx->fd, DRM_IOCTL_APU_STATE, &st);
	if (ret < 0)
		return ret;
	return (st.flags & APU_ONLINE) ? 1 : 0;
}

mtk_apu_bo_t *mtk_apu_bo_alloc(mtk_apu_ctx_t *ctx, size_t size)
{
	if (!ctx || size == 0)
		return NULL;

	mtk_apu_bo_t *bo = calloc(1, sizeof(*bo));
	if (!bo)
		return NULL;
	bo->dmabuf_fd = -1;

	struct drm_apu_gem_new gem_new = {
		.size = (uint32_t)size,
		.flags = 0,
	};
	if (xioctl(ctx->fd, DRM_IOCTL_APU_GEM_NEW, &gem_new) < 0)
		goto err_free;

	bo->handle = gem_new.handle;
	bo->mmap_offset = gem_new.offset;
	bo->size = size;

	struct drm_prime_handle prime = {
		.handle = bo->handle,
		.flags = DRM_CLOEXEC | DRM_RDWR,
		.fd = -1,
	};
	if (xioctl(ctx->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) == 0) {
		bo->dmabuf_fd = prime.fd;
		bo->map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
			       bo->dmabuf_fd, 0);
	}
	if (!bo->map || bo->map == MAP_FAILED) {
		bo->map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
			       ctx->fd, (off_t)bo->mmap_offset);
	}
	if (bo->map == MAP_FAILED) {
		bo->map = NULL;
		goto err_gem;
	}

	uint32_t handle32 = bo->handle;
	uint64_t da = 0;
	struct drm_apu_gem_iommu_map iommu_map = {
		.bo_handles = (uint64_t)(uintptr_t)&handle32,
		.bo_handle_count = 1,
		.bo_device_addresses = (uint64_t)(uintptr_t)&da,
	};
	if (xioctl(ctx->fd, DRM_IOCTL_APU_GEM_IOMMU_MAP, &iommu_map) < 0)
		goto err_unmap;

	bo->da = da;
	bo->mapped_iommu = 1;
	return bo;

err_unmap:
	munmap(bo->map, bo->size);
err_gem:
	if (bo->dmabuf_fd >= 0)
		close(bo->dmabuf_fd);
	{
		struct drm_gem_close cls = { .handle = bo->handle };
		xioctl(ctx->fd, DRM_IOCTL_GEM_CLOSE, &cls);
	}
err_free:
	free(bo);
	return NULL;
}

void mtk_apu_bo_free(mtk_apu_ctx_t *ctx, mtk_apu_bo_t *bo)
{
	if (!ctx || !bo)
		return;

	if (bo->mapped_iommu) {
		uint32_t handle32 = bo->handle;
		struct drm_apu_gem_iommu_map iommu_unmap = {
			.bo_handles = (uint64_t)(uintptr_t)&handle32,
			.bo_handle_count = 1,
			.bo_device_addresses = 0,
		};
		xioctl(ctx->fd, DRM_IOCTL_APU_GEM_IOMMU_UNMAP, &iommu_unmap);
	}

	if (bo->map)
		munmap(bo->map, bo->size);
	if (bo->dmabuf_fd >= 0)
		close(bo->dmabuf_fd);

	struct drm_gem_close cls = { .handle = bo->handle };
	xioctl(ctx->fd, DRM_IOCTL_GEM_CLOSE, &cls);
	free(bo);
}

int mtk_apu_bo_sync(mtk_apu_bo_t *bo, int to_device)
{
	if (!bo || bo->dmabuf_fd < 0)
		return 0;
	struct dma_buf_sync sync = {
		.flags = (to_device ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START) |
			 DMA_BUF_SYNC_RW,
	};
	return xioctl(bo->dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);
}

int mtk_apu_bo_write(mtk_apu_bo_t *bo, const void *src, size_t len)
{
	if (!bo || !bo->map || (!src && len > 0) || len > bo->size)
		return -EINVAL;
	if (len > 0)
		memcpy(bo->map, src, len);
	return 0;
}

int mtk_apu_bo_read(mtk_apu_bo_t *bo, void *dst, size_t len)
{
	if (!bo || !bo->map || (!dst && len > 0) || len > bo->size)
		return -EINVAL;
	if (len > 0)
		memcpy(dst, bo->map, len);
	return 0;
}

int mtk_apu_exec(mtk_apu_ctx_t *ctx, uint32_t core, uint32_t cmd,
		 mtk_apu_bo_t **bos, uint32_t bo_count,
		 const void *in_data, uint16_t in_size,
		 void *out_data, uint16_t *out_size,
		 uint16_t *fw_result, int timeout_ms)
{
	if (!ctx)
		return -EINVAL;
	if (bo_count > 16)
		return -EINVAL;

	uint32_t handles[16];
	for (uint32_t i = 0; i < bo_count; i++) {
		if (!bos || !bos[i])
			return -EINVAL;
		handles[i] = bos[i]->handle;
		mtk_apu_bo_sync(bos[i], 1);
	}

	struct drm_syncobj_create sync_create = { .flags = 0 };
	int ret = xioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sync_create);
	if (ret < 0)
		return ret;

	uint16_t max_out = out_size ? *out_size : 0;
	struct drm_apu_gem_queue q = {
		.device = core,
		.cmd = cmd,
		.out_sync = sync_create.handle,
		.bo_handles = bo_count ? (uint64_t)(uintptr_t)handles : 0,
		.bo_handle_count = bo_count,
		.size_in = in_size,
		.size_out = max_out,
		.data = in_size ? (uint64_t)(uintptr_t)in_data : 0,
	};

	ret = xioctl(ctx->fd, DRM_IOCTL_APU_GEM_QUEUE, &q);
	if (ret < 0)
		goto destroy_sync;

	int64_t abs_ns = (int64_t)(now_ns() + (uint64_t)timeout_ms * 1000000ULL);
	struct drm_syncobj_wait wait = {
		.handles = (uint64_t)(uintptr_t)&sync_create.handle,
		.count_handles = 1,
		.timeout_nsec = abs_ns,
		.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
	};
	ret = xioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
	if (ret < 0)
		goto destroy_sync;

	{
		unsigned char evbuf[256];
		while (read(ctx->fd, evbuf, sizeof(evbuf)) > 0)
			;
	}

	struct drm_apu_gem_dequeue dq = {
		.out_sync = sync_create.handle,
		.result = 0,
		.size = max_out,
		.data = out_data ? (uint64_t)(uintptr_t)out_data : 0,
	};
	/* Dequeue may race slightly with dma_fence_signal before complete_node insertion */
	for (int attempt = 0; attempt < 50; attempt++) {
		ret = xioctl(ctx->fd, DRM_IOCTL_APU_GEM_DEQUEUE, &dq);
		if (ret != -ENOENT)
			break;
		usleep(200);
	}
	if (ret < 0)
		goto destroy_sync;

	for (uint32_t i = 0; i < bo_count; i++)
		mtk_apu_bo_sync(bos[i], 0);

	if (out_size)
		*out_size = dq.size;
	if (fw_result)
		*fw_result = dq.result;

destroy_sync:
	{
		struct drm_syncobj_destroy sd = { .handle = sync_create.handle };
		xioctl(ctx->fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
	}
	return ret;
}

int mtk_apu_get_info(mtk_apu_ctx_t *ctx, uint32_t core, struct apu_info_reply *info)
{
	uint16_t out_sz = (uint16_t)sizeof(*info);
	uint16_t fw_res = 0;
	int ret = mtk_apu_exec(ctx, core, APU_CMD_INFO, NULL, 0,
			       NULL, 0, info, &out_sz, &fw_res, 5000);
	if (ret < 0)
		return ret;
	return fw_res ? -EIO : 0;
}

int mtk_apu_gemm_i8(mtk_apu_ctx_t *ctx, uint32_t core,
		    const int8_t *a, const int8_t *b, const int32_t *bias,
		    void *c, uint32_t m, uint32_t n, uint32_t k,
		    int32_t zp_a, int32_t zp_b, int32_t zp_out,
		    int32_t mult, int32_t shift, uint32_t flags,
		    uint32_t *cycles_out)
{
	size_t sz_a = (size_t)m * k;
	size_t sz_b = (size_t)k * n;
	size_t sz_c = (size_t)m * n * ((flags & APU_GEMM_FLAG_OUT_I32) ? 4U : 1U);
	size_t sz_bias = (size_t)n * 4U;

	mtk_apu_bo_t *bo_a = mtk_apu_bo_alloc(ctx, sz_a);
	mtk_apu_bo_t *bo_b = mtk_apu_bo_alloc(ctx, sz_b);
	mtk_apu_bo_t *bo_c = mtk_apu_bo_alloc(ctx, sz_c);
	mtk_apu_bo_t *bo_bias = bias ? mtk_apu_bo_alloc(ctx, sz_bias) : NULL;
	if (!bo_a || !bo_b || !bo_c || (bias && !bo_bias)) {
		mtk_apu_bo_free(ctx, bo_a);
		mtk_apu_bo_free(ctx, bo_b);
		mtk_apu_bo_free(ctx, bo_c);
		mtk_apu_bo_free(ctx, bo_bias);
		return -ENOMEM;
	}

	memcpy(bo_a->map, a, sz_a);
	memcpy(bo_b->map, b, sz_b);
	if (bias)
		memcpy(bo_bias->map, bias, sz_bias);

	struct apu_gemm_i8_args args = {
		.m = m, .n = n, .k = k,
		.zp_a = zp_a, .zp_b = zp_b, .zp_out = zp_out,
		.mult = mult, .shift = shift,
		.flags = flags, .has_bias = bias ? 1U : 0U,
	};
	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	mtk_apu_bo_t *bos[4] = { bo_a, bo_b, bo_c, bo_bias };

	int ret = mtk_apu_exec(ctx, core, APU_CMD_GEMM_I8, bos, bias ? 4U : 3U,
			       &args, sizeof(args), &rep, &out_sz, &fw_res, 15000);
	if (ret == 0 && fw_res == 0) {
		memcpy(c, bo_c->map, sz_c);
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}

	mtk_apu_bo_free(ctx, bo_a);
	mtk_apu_bo_free(ctx, bo_b);
	mtk_apu_bo_free(ctx, bo_c);
	mtk_apu_bo_free(ctx, bo_bias);
	return ret;
}

int mtk_apu_gemm_f32(mtk_apu_ctx_t *ctx, uint32_t core,
		     const float *a, const float *b, const float *bias,
		     float *c, uint32_t m, uint32_t n, uint32_t k,
		     uint32_t flags, uint32_t *cycles_out)
{
	size_t sz_a = (size_t)m * k * 4U;
	size_t sz_b = (size_t)k * n * 4U;
	size_t sz_c = (size_t)m * n * 4U;
	size_t sz_bias = (size_t)n * 4U;

	mtk_apu_bo_t *bo_a = mtk_apu_bo_alloc(ctx, sz_a);
	mtk_apu_bo_t *bo_b = mtk_apu_bo_alloc(ctx, sz_b);
	mtk_apu_bo_t *bo_c = mtk_apu_bo_alloc(ctx, sz_c);
	mtk_apu_bo_t *bo_bias = bias ? mtk_apu_bo_alloc(ctx, sz_bias) : NULL;
	if (!bo_a || !bo_b || !bo_c || (bias && !bo_bias)) {
		mtk_apu_bo_free(ctx, bo_a);
		mtk_apu_bo_free(ctx, bo_b);
		mtk_apu_bo_free(ctx, bo_c);
		mtk_apu_bo_free(ctx, bo_bias);
		return -ENOMEM;
	}

	memcpy(bo_a->map, a, sz_a);
	memcpy(bo_b->map, b, sz_b);
	if (bias)
		memcpy(bo_bias->map, bias, sz_bias);

	struct apu_gemm_f32_args args = {
		.m = m, .n = n, .k = k,
		.flags = flags, .has_bias = bias ? 1U : 0U,
	};
	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	mtk_apu_bo_t *bos[4] = { bo_a, bo_b, bo_c, bo_bias };

	int ret = mtk_apu_exec(ctx, core, APU_CMD_GEMM_F32, bos, bias ? 4U : 3U,
			       &args, sizeof(args), &rep, &out_sz, &fw_res, 15000);
	if (ret == 0 && fw_res == 0) {
		memcpy(c, bo_c->map, sz_c);
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}

	mtk_apu_bo_free(ctx, bo_a);
	mtk_apu_bo_free(ctx, bo_b);
	mtk_apu_bo_free(ctx, bo_c);
	mtk_apu_bo_free(ctx, bo_bias);
	return ret;
}

int mtk_apu_conv2d_i8(mtk_apu_ctx_t *ctx, uint32_t core,
		      const int8_t *inp, const int8_t *flt, const int32_t *bias,
		      int8_t *out, const struct apu_conv2d_i8_args *cfg,
		      int depthwise, uint32_t *cycles_out)
{
	uint32_t out_ch = depthwise ? cfg->in_c : cfg->out_c;
	size_t sz_in = (size_t)cfg->in_h * cfg->in_w * cfg->in_c;
	size_t sz_flt = (size_t)cfg->kh * cfg->kw *
			(depthwise ? cfg->in_c : (size_t)cfg->in_c * cfg->out_c);
	size_t sz_out = (size_t)cfg->out_h * cfg->out_w * out_ch;
	size_t sz_bias = (size_t)out_ch * 4U;

	mtk_apu_bo_t *bo_in = mtk_apu_bo_alloc(ctx, sz_in);
	mtk_apu_bo_t *bo_flt = mtk_apu_bo_alloc(ctx, sz_flt);
	mtk_apu_bo_t *bo_out = mtk_apu_bo_alloc(ctx, sz_out);
	mtk_apu_bo_t *bo_bias = bias ? mtk_apu_bo_alloc(ctx, sz_bias) : NULL;
	if (!bo_in || !bo_flt || !bo_out || (bias && !bo_bias)) {
		mtk_apu_bo_free(ctx, bo_in);
		mtk_apu_bo_free(ctx, bo_flt);
		mtk_apu_bo_free(ctx, bo_out);
		mtk_apu_bo_free(ctx, bo_bias);
		return -ENOMEM;
	}

	memcpy(bo_in->map, inp, sz_in);
	memcpy(bo_flt->map, flt, sz_flt);
	if (bias)
		memcpy(bo_bias->map, bias, sz_bias);

	struct apu_conv2d_i8_args args = *cfg;
	args.has_bias = bias ? 1U : 0U;
	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	mtk_apu_bo_t *bos[4] = { bo_in, bo_flt, bo_out, bo_bias };

	int ret = mtk_apu_exec(ctx, core,
			       depthwise ? APU_CMD_DEPTHWISE_CONV2D_I8 : APU_CMD_CONV2D_I8,
			       bos, bias ? 4U : 3U,
			       &args, sizeof(args), &rep, &out_sz, &fw_res, 20000);
	if (ret == 0 && fw_res == 0) {
		memcpy(out, bo_out->map, sz_out);
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}

	mtk_apu_bo_free(ctx, bo_in);
	mtk_apu_bo_free(ctx, bo_flt);
	mtk_apu_bo_free(ctx, bo_out);
	mtk_apu_bo_free(ctx, bo_bias);
	return ret;
}

int mtk_apu_vec_op_f32(mtk_apu_ctx_t *ctx, uint32_t core, uint32_t op,
		       const float *a, const float *b, float *c, uint32_t count,
		       uint32_t *cycles_out)
{
	size_t sz = (size_t)count * 4U;
	mtk_apu_bo_t *bo_a = mtk_apu_bo_alloc(ctx, sz);
	mtk_apu_bo_t *bo_b = b ? mtk_apu_bo_alloc(ctx, sz) : NULL;
	mtk_apu_bo_t *bo_c = mtk_apu_bo_alloc(ctx, sz);
	if (!bo_a || !bo_c || (b && !bo_b)) {
		mtk_apu_bo_free(ctx, bo_a);
		mtk_apu_bo_free(ctx, bo_b);
		mtk_apu_bo_free(ctx, bo_c);
		return -ENOMEM;
	}

	memcpy(bo_a->map, a, sz);
	if (b)
		memcpy(bo_b->map, b, sz);

	struct apu_vec_op_f32_args args = { .op = op, .count = count };
	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	mtk_apu_bo_t *bos[3] = { bo_a, b ? bo_b : bo_c, bo_c };
	uint32_t nbos = b ? 3U : 2U;

	int ret = mtk_apu_exec(ctx, core, APU_CMD_VEC_OP_F32, bos, nbos,
			       &args, sizeof(args), &rep, &out_sz, &fw_res, 10000);
	if (ret == 0 && fw_res == 0) {
		memcpy(c, bo_c->map, sz);
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}

	mtk_apu_bo_free(ctx, bo_a);
	mtk_apu_bo_free(ctx, bo_b);
	mtk_apu_bo_free(ctx, bo_c);
	return ret;
}

int mtk_apu_gemm_i8_bo(mtk_apu_ctx_t *ctx, uint32_t core,
		       mtk_apu_bo_t *bo_a, mtk_apu_bo_t *bo_b,
		       mtk_apu_bo_t *bo_bias, mtk_apu_bo_t *bo_qparams,
		       mtk_apu_bo_t *bo_c, uint32_t m, uint32_t n, uint32_t k,
		       int32_t zp_a, int32_t zp_b, int32_t zp_out,
		       int32_t mult_or_min, int32_t shift_or_max, uint32_t flags,
		       uint32_t *cycles_out)
{
	if (!ctx || !bo_a || !bo_b || !bo_c)
		return -EINVAL;
	if ((flags & APU_GEMM_FLAG_PER_CHANNEL) && !bo_qparams)
		return -EINVAL;

	struct apu_gemm_i8_args args = {
		.m = m, .n = n, .k = k,
		.zp_a = zp_a, .zp_b = zp_b, .zp_out = zp_out,
		.mult = mult_or_min, .shift = shift_or_max,
		.flags = flags, .has_bias = bo_bias ? 1U : 0U,
	};
	mtk_apu_bo_t *bos[5] = { bo_a, bo_b, bo_c, NULL, NULL };
	uint32_t nbos = 3U;
	if (bo_bias)
		bos[nbos++] = bo_bias;
	if (flags & APU_GEMM_FLAG_PER_CHANNEL)
		bos[nbos++] = bo_qparams;

	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	int ret = mtk_apu_exec(ctx, core, APU_CMD_GEMM_I8, bos, nbos,
			       &args, sizeof(args), &rep, &out_sz, &fw_res, 15000);
	if (ret == 0 && fw_res == 0) {
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}
	return ret;
}

int mtk_apu_conv2d_i8_bo(mtk_apu_ctx_t *ctx, uint32_t core,
			 mtk_apu_bo_t *bo_in, mtk_apu_bo_t *bo_flt,
			 mtk_apu_bo_t *bo_bias, mtk_apu_bo_t *bo_qparams,
			 mtk_apu_bo_t *bo_out, const struct apu_conv2d_i8_args *cfg,
			 int depthwise, uint32_t *cycles_out)
{
	if (!ctx || !bo_in || !bo_flt || !bo_out || !cfg)
		return -EINVAL;
	if ((cfg->flags & APU_GEMM_FLAG_PER_CHANNEL) && !bo_qparams)
		return -EINVAL;

	struct apu_conv2d_i8_args args = *cfg;
	args.has_bias = bo_bias ? 1U : 0U;
	mtk_apu_bo_t *bos[5] = { bo_in, bo_flt, bo_out, NULL, NULL };
	uint32_t nbos = 3U;
	if (bo_bias)
		bos[nbos++] = bo_bias;
	if (args.flags & APU_GEMM_FLAG_PER_CHANNEL)
		bos[nbos++] = bo_qparams;

	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	int ret = mtk_apu_exec(ctx, core,
			       depthwise ? APU_CMD_DEPTHWISE_CONV2D_I8 : APU_CMD_CONV2D_I8,
			       bos, nbos, &args, sizeof(args), &rep, &out_sz, &fw_res, 20000);
	if (ret == 0 && fw_res == 0) {
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}
	return ret;
}

uint64_t mtk_apu_bo_da(mtk_apu_bo_t *bo)
{
	return bo ? bo->da : 0ULL;
}

int mtk_apu_exec_graph(mtk_apu_ctx_t *ctx, uint32_t core,
		       mtk_apu_bo_t *bo_steps, uint32_t num_steps,
		       mtk_apu_bo_t **data_bos, uint32_t data_bo_count,
		       uint32_t flags, uint32_t *cycles_out, int timeout_ms)
{
	if (!ctx || !bo_steps || num_steps == 0U || !data_bos ||
	    data_bo_count == 0U || data_bo_count > 15U)
		return -EINVAL;

	mtk_apu_bo_t *bos[16];
	bos[0] = bo_steps;
	for (uint32_t i = 0; i < data_bo_count; i++) {
		if (!data_bos[i])
			return -EINVAL;
		bos[1U + i] = data_bos[i];
	}

	struct apu_graph_args args = {
		.num_steps = num_steps,
		.flags = flags,
	};
	struct apu_gemm_i8_reply rep = {0};
	uint16_t out_sz = sizeof(rep);
	uint16_t fw_res = 0;
	int ret = mtk_apu_exec(ctx, core, APU_CMD_EXEC_GRAPH, bos, 1U + data_bo_count,
			       &args, sizeof(args), &rep, &out_sz, &fw_res,
			       timeout_ms > 0 ? timeout_ms : 20000);
	if (ret == 0 && fw_res == 0) {
		if (cycles_out)
			*cycles_out = rep.cycles;
	} else if (ret == 0) {
		ret = -EIO;
	}
	return ret;
}
