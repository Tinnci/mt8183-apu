#ifndef VIRTIO_RPMSG_H
#define VIRTIO_RPMSG_H

#include <stdint.h>

typedef void (*apu_rx_cb_t)(uint32_t src, uint32_t dst,
			    const void *data, uint16_t len);

void rpmsg_transport_init(void);
void rpmsg_announce_service(const char *name, uint32_t ept_addr);
int rpmsg_send_msg(uint32_t src, uint32_t dst, const void *data, uint16_t len);
int rpmsg_poll_once(apu_rx_cb_t cb);

#endif
