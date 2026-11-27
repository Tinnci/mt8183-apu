#ifndef OPS_H
#define OPS_H

#include <stdint.h>

void apu_handle_rpmsg(uint32_t src, uint32_t dst, const void *data, uint16_t len);

#endif
