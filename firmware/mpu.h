#ifndef MPU_H
#define MPU_H

#include <stdint.h>

uint32_t apu_read_mpuenb(void);
uint32_t apu_read_mpucfg(void);
uint32_t apu_read_cacheadrdis(void);
int apu_mpu_init(uint32_t sram_base);
int apu_probe_exec(void (*fn)(void));

#endif
