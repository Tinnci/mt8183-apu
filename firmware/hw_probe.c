#include "hw_probe.h"
#include "apu_config.h"
#include "mpu.h"
#include "trace.h"
#include <stdint.h>

static inline uint32_t ccount_now(void)
{
	uint32_t c;
	__asm__ __volatile__("rsr.ccount %0" : "=a"(c));
	return c;
}

static uint32_t bench_reads_256(uint32_t base)
{
	volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)base;
	uint32_t t0 = ccount_now();
	uint32_t sum = 0;
	for (uint32_t i = 0; i < 256U; i++)
		sum += p[i & 63U];
	uint32_t dt = ccount_now() - t0;
	(void)sum;
	return dt;
}

void hw_probe_run(void)
{
	if (apu_mpu_init(SRAM_BASE) == 0)
		trace_hex32("MPU: L1 I-Cache ON MPUENB=", apu_read_mpuenb());
	else
		trace_puts("MPU: init FAILED (uncached fallback)\n");

	(void)bench_reads_256(APU_TCM_BASE);
	trace_dec("TCM: 256 KiB @ 0x7ff00000, I-Cache+TCM 256rd_cyc=", bench_reads_256(APU_TCM_BASE));
}
