#include <stdint.h>
#include "apu_config.h"

#define RSC_CARVEOUT		0U
#define RSC_TRACE		2U
#define RSC_VDEV		3U

#define FW_RSC_ADDR_ANY		0xffffffffU
#define VIRTIO_ID_RPMSG		7U
#define VIRTIO_RPMSG_F_NS	1U
#define IOMMU_RW		0x3U

struct fw_rsc_hdr {
	uint32_t type;
} __attribute__((packed));

struct fw_rsc_carveout {
	uint32_t da;
	uint32_t pa;
	uint32_t len;
	uint32_t flags;
	uint32_t reserved;
	uint8_t name[32];
} __attribute__((packed));

struct fw_rsc_trace {
	uint32_t da;
	uint32_t len;
	uint32_t reserved;
	uint8_t name[32];
} __attribute__((packed));

struct fw_rsc_vdev_vring {
	uint32_t da;
	uint32_t align;
	uint32_t num;
	uint32_t notifyid;
	uint32_t reserved;
} __attribute__((packed));

struct fw_rsc_vdev {
	uint32_t id;
	uint32_t notifyid;
	uint32_t dfeatures;
	uint32_t gfeatures;
	uint32_t config_len;
	uint8_t status;
	uint8_t num_of_vrings;
	uint8_t reserved[2];
} __attribute__((packed));

struct apu_resource_table {
	uint32_t ver;
	uint32_t num;
	uint32_t reserved[2];
	uint32_t offset[8];

	/* [0] srom */
	struct fw_rsc_hdr srom_hdr;
	struct fw_rsc_carveout srom;

	/* [1] sram */
	struct fw_rsc_hdr sram_hdr;
	struct fw_rsc_carveout sram;

	/* [2] trace memory */
	struct fw_rsc_hdr trace_mem_hdr;
	struct fw_rsc_carveout trace_mem;

	/* [3] trace descriptor */
	struct fw_rsc_hdr trace_hdr;
	struct fw_rsc_trace trace;

	/* [4] vdev0buffer */
	struct fw_rsc_hdr vdev_buf_hdr;
	struct fw_rsc_carveout vdev_buf;

	/* [5] vdev0vring0 (pre-registered with IOMMU_RW!) */
	struct fw_rsc_hdr vring0_hdr;
	struct fw_rsc_carveout vring0;

	/* [6] vdev0vring1 (pre-registered with IOMMU_RW!) */
	struct fw_rsc_hdr vring1_hdr;
	struct fw_rsc_carveout vring1;

	/* [7] rpmsg vdev */
	struct fw_rsc_hdr vdev_hdr;
	struct fw_rsc_vdev vdev;
	struct fw_rsc_vdev_vring vring[2];
} __attribute__((packed));

#define OFF(field) ((uint32_t)__builtin_offsetof(struct apu_resource_table, field))

__attribute__((section(".resource_table"), aligned(16), used))
struct apu_resource_table resource_table = {
	.ver = 1,
	.num = 8,
	.reserved = { 0, 0 },
	.offset = {
		OFF(srom_hdr),
		OFF(sram_hdr),
		OFF(trace_mem_hdr),
		OFF(trace_hdr),
		OFF(vdev_buf_hdr),
		OFF(vring0_hdr),
		OFF(vring1_hdr),
		OFF(vdev_hdr),
	},

	.srom_hdr = { .type = RSC_CARVEOUT },
	.srom = {
		.da = SROM_BASE,
		.pa = FW_RSC_ADDR_ANY,
		.len = SROM_SIZE,
		.flags = IOMMU_RW,
		.name = "srom",
	},

	.sram_hdr = { .type = RSC_CARVEOUT },
	.sram = {
		.da = SRAM_BASE,
		.pa = FW_RSC_ADDR_ANY,
		.len = SRAM_SIZE,
		.flags = IOMMU_RW,
		.name = "sram",
	},

	.trace_mem_hdr = { .type = RSC_CARVEOUT },
	.trace_mem = {
		.da = TRACE_BASE,
		.pa = FW_RSC_ADDR_ANY,
		.len = TRACE_SIZE,
		.flags = IOMMU_RW,
		.name = "trace0_mem",
	},

	.trace_hdr = { .type = RSC_TRACE },
	.trace = {
		.da = TRACE_BASE,
		.len = TRACE_SIZE,
		.name = "trace0",
	},

	.vdev_buf_hdr = { .type = RSC_CARVEOUT },
	.vdev_buf = {
		.da = VDEV_BUF_BASE,
		.pa = FW_RSC_ADDR_ANY,
		.len = VDEV_BUF_SIZE,
		.flags = IOMMU_RW,
		.name = "vdev0buffer",
	},

	.vring0_hdr = { .type = RSC_CARVEOUT },
	.vring0 = {
		.da = VRING0_BASE,
		.pa = FW_RSC_ADDR_ANY,
		.len = VRING_SIZE,
		.flags = IOMMU_RW,
		.name = "vdev0vring0",
	},

	.vring1_hdr = { .type = RSC_CARVEOUT },
	.vring1 = {
		.da = VRING1_BASE,
		.pa = FW_RSC_ADDR_ANY,
		.len = VRING_SIZE,
		.flags = IOMMU_RW,
		.name = "vdev0vring1",
	},

	.vdev_hdr = { .type = RSC_VDEV },
	.vdev = {
		.id = VIRTIO_ID_RPMSG,
		.notifyid = 0,
		.dfeatures = VIRTIO_RPMSG_F_NS,
		.gfeatures = 0,
		.config_len = 0,
		.status = 0,
		.num_of_vrings = 2,
	},
	.vring = {
		[0] = {
			.da = VRING0_BASE,
			.align = VRING_ALIGN,
			.num = VRING_NUM,
			.notifyid = 0,
		},
		[1] = {
			.da = VRING1_BASE,
			.align = VRING_ALIGN,
			.num = VRING_NUM,
			.notifyid = 1,
		},
	},
};

volatile uint8_t *apu_vdev_status_ptr(void)
{
	return &resource_table.vdev.status;
}

uint32_t apu_vdev_buf_pa(void)
{
	return *(const volatile uint32_t *)&resource_table.vdev_buf.pa;
}
