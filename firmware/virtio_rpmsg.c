#include "virtio_rpmsg.h"
#include "apu_config.h"
#include "trace.h"
#include <stddef.h>

#define VIRTIO_CONFIG_S_DRIVER_OK	0x04U
#define VRING_DESC_F_NEXT		0x01U
#define VRING_DESC_F_WRITE		0x02U

#define RPMSG_NS_CREATE			0U

struct vring_desc {
	uint64_t addr;
	uint32_t len;
	uint16_t flags;
	uint16_t next;
} __attribute__((packed));

struct vring_avail {
	uint16_t flags;
	uint16_t idx;
	uint16_t ring[VRING_NUM];
	uint16_t used_event;
} __attribute__((packed));

struct vring_used_elem {
	uint32_t id;
	uint32_t len;
} __attribute__((packed));

struct vring_used {
	uint16_t flags;
	uint16_t idx;
	struct vring_used_elem ring[VRING_NUM];
	uint16_t avail_event;
} __attribute__((packed));

struct rpmsg_hdr {
	uint32_t src;
	uint32_t dst;
	uint32_t reserved;
	uint16_t len;
	uint16_t flags;
	uint8_t data[];
} __attribute__((packed));

struct rpmsg_ns_msg {
	char name[32];
	uint32_t addr;
	uint32_t flags;
} __attribute__((packed));

struct vring_view {
	volatile struct vring_desc *desc;
	volatile struct vring_avail *avail;
	volatile struct vring_used *used;
	uint16_t last_avail_idx;
	uint16_t used_idx;
};

static struct vring_view tx_vq; /* Linux rvq = vring0: VP6 -> ARM */
static struct vring_view rx_vq; /* Linux svq = vring1: ARM -> VP6 */

static inline void mem_barrier(void)
{
	__asm__ __volatile__("memw" ::: "memory");
}

static void init_vring_view(struct vring_view *vq, uint32_t base)
{
	vq->desc = (volatile struct vring_desc *)(uintptr_t)base;
	vq->avail = (volatile struct vring_avail *)(uintptr_t)(base + sizeof(struct vring_desc) * VRING_NUM);
	vq->used = (volatile struct vring_used *)(uintptr_t)(base + VRING_ALIGN);
	vq->last_avail_idx = 0;
	vq->used_idx = 0;
}

extern volatile uint8_t *apu_vdev_status_ptr(void);
extern uint32_t apu_vdev_buf_pa(void);

static uint32_t vbuf_pa_to_da(uint32_t addr)
{
	uint32_t pa_base = apu_vdev_buf_pa();
	uint32_t da_base = VDEV_BUF_BASE;
	uint32_t len = VDEV_BUF_SIZE;

	if (addr >= da_base && addr < da_base + len)
		return addr;
	if (pa_base != 0xffffffffU && addr >= pa_base && addr < pa_base + len)
		return da_base + (addr - pa_base);
	return addr;
}

void rpmsg_transport_init(void)
{
	volatile uint8_t *status = apu_vdev_status_ptr();
	uint32_t spins = 0;

	init_vring_view(&tx_vq, VRING0_BASE);
	init_vring_view(&rx_vq, VRING1_BASE);

	trace_puts("Waiting for Linux VIRTIO DRIVER_OK...\n");
	while ((*status & VIRTIO_CONFIG_S_DRIVER_OK) == 0U) {
		mem_barrier();
		spins++;
	}
	mem_barrier();
	trace_dec("DRIVER_OK observed after spins=", spins);
	trace_hex32("vdev_buf.pa = ", apu_vdev_buf_pa());
	trace_hex32("tx_desc0    = ", (uint32_t)tx_vq.desc[0].addr);
}

static int pop_avail_buf(struct vring_view *vq, uint16_t *desc_id,
			 uint32_t *buf_da, uint32_t *buf_len)
{
	mem_barrier();
	if (vq->last_avail_idx == vq->avail->idx)
		return 0;

	uint16_t id = vq->avail->ring[vq->last_avail_idx % VRING_NUM];
	vq->last_avail_idx++;
	*desc_id = id;
	*buf_da = vbuf_pa_to_da((uint32_t)vq->desc[id].addr);
	*buf_len = vq->desc[id].len;
	mem_barrier();
	return 1;
}

static void push_used_buf(struct vring_view *vq, uint16_t desc_id, uint32_t len)
{
	uint16_t slot = vq->used_idx % VRING_NUM;

	mem_barrier();
	vq->used->ring[slot].id = desc_id;
	vq->used->ring[slot].len = len;
	mem_barrier();
	vq->used_idx++;
	vq->used->idx = vq->used_idx;
	mem_barrier();
}

int rpmsg_send_msg(uint32_t src, uint32_t dst, const void *data, uint16_t len)
{
	uint16_t desc_id;
	uint32_t buf_da, buf_len;
	uint32_t total;
	uint32_t retries = 0;

	if (len > RPMSG_MAX_DATA)
		return -1;

	while (!pop_avail_buf(&tx_vq, &desc_id, &buf_da, &buf_len)) {
		if (++retries > 5000000U) {
			trace_puts("ERR: tx_vq empty timeout\n");
			return -1;
		}
	}

	total = (uint32_t)sizeof(struct rpmsg_hdr) + len;
	if (total > buf_len) {
		push_used_buf(&tx_vq, desc_id, 0);
		return -1;
	}

	volatile struct rpmsg_hdr *hdr = (volatile struct rpmsg_hdr *)(uintptr_t)buf_da;
	const uint8_t *in = (const uint8_t *)data;
	hdr->src = src;
	hdr->dst = dst;
	hdr->reserved = 0;
	hdr->len = len;
	hdr->flags = 0;
	for (uint16_t i = 0; i < len; i++)
		hdr->data[i] = in[i];

	push_used_buf(&tx_vq, desc_id, total);
	return 0;
}

void rpmsg_announce_service(const char *name, uint32_t ept_addr)
{
	struct rpmsg_ns_msg ns;
	uint32_t i;

	for (i = 0; i < sizeof(ns.name); i++)
		ns.name[i] = 0;
	for (i = 0; i < sizeof(ns.name) - 1 && name[i]; i++)
		ns.name[i] = name[i];
	ns.addr = ept_addr;
	ns.flags = RPMSG_NS_CREATE;

	if (rpmsg_send_msg(ept_addr, RPMSG_NS_ADDR, &ns, (uint16_t)sizeof(ns)) == 0)
		trace_puts("Announced RPMsg NS service\n");
}

int rpmsg_poll_once(apu_rx_cb_t cb)
{
	uint16_t desc_id;
	uint32_t buf_da, buf_len;

	if (!pop_avail_buf(&rx_vq, &desc_id, &buf_da, &buf_len))
		return 0;

	const volatile struct rpmsg_hdr *hdr =
		(const volatile struct rpmsg_hdr *)(uintptr_t)buf_da;

	if (buf_len >= sizeof(*hdr) &&
	    hdr->len <= buf_len - sizeof(*hdr) &&
	    hdr->len <= RPMSG_MAX_DATA) {
		uint8_t local[RPMSG_MAX_DATA];
		uint32_t src = hdr->src;
		uint32_t dst = hdr->dst;
		uint16_t dlen = hdr->len;

		for (uint16_t i = 0; i < dlen; i++)
			local[i] = hdr->data[i];

		push_used_buf(&rx_vq, desc_id, buf_len);
		if (cb)
			cb(src, dst, local, dlen);
	} else {
		push_used_buf(&rx_vq, desc_id, buf_len);
	}

	return 1;
}
