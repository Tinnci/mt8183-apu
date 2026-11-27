#ifndef MTK_APU_DRM_UAPI_H
#define MTK_APU_DRM_UAPI_H

#include <stdint.h>
#include <drm.h>

#define APU_JOB_COMPLETED	0x80000000U
#define APU_ONLINE		(1U << 0)

struct drm_apu_gem_new {
	uint32_t size;
	uint32_t flags;
	uint32_t handle;
	uint64_t offset;
};

struct drm_apu_gem_queue {
	uint32_t device;
	uint32_t cmd;
	uint32_t out_sync;
	uint64_t bo_handles;
	uint32_t bo_handle_count;
	uint16_t size_in;
	uint16_t size_out;
	uint64_t data;
};

struct drm_apu_gem_dequeue {
	uint32_t out_sync;
	uint16_t result;
	uint16_t size;
	uint64_t data;
};

struct drm_apu_gem_iommu_map {
	uint64_t bo_handles;
	uint32_t bo_handle_count;
	uint64_t bo_device_addresses;
};

struct apu_job_event {
	struct drm_event base;
	uint32_t out_sync;
};

struct drm_apu_state {
	uint32_t device;
	uint32_t flags;
};

#define DRM_APU_STATE			0x00
#define DRM_APU_GEM_NEW			0x01
#define DRM_APU_GEM_QUEUE		0x02
#define DRM_APU_GEM_DEQUEUE		0x03
#define DRM_APU_GEM_IOMMU_MAP		0x04
#define DRM_APU_GEM_IOMMU_UNMAP		0x05

#define DRM_IOCTL_APU_STATE		DRM_IOWR(DRM_COMMAND_BASE + DRM_APU_STATE, struct drm_apu_state)
#define DRM_IOCTL_APU_GEM_NEW		DRM_IOWR(DRM_COMMAND_BASE + DRM_APU_GEM_NEW, struct drm_apu_gem_new)
#define DRM_IOCTL_APU_GEM_QUEUE		DRM_IOWR(DRM_COMMAND_BASE + DRM_APU_GEM_QUEUE, struct drm_apu_gem_queue)
#define DRM_IOCTL_APU_GEM_DEQUEUE	DRM_IOWR(DRM_COMMAND_BASE + DRM_APU_GEM_DEQUEUE, struct drm_apu_gem_dequeue)
#define DRM_IOCTL_APU_GEM_IOMMU_MAP	DRM_IOWR(DRM_COMMAND_BASE + DRM_APU_GEM_IOMMU_MAP, struct drm_apu_gem_iommu_map)
#define DRM_IOCTL_APU_GEM_IOMMU_UNMAP	DRM_IOWR(DRM_COMMAND_BASE + DRM_APU_GEM_IOMMU_UNMAP, struct drm_apu_gem_iommu_map)

#endif
