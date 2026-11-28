#include "hw_probe.h"
#include "apu_config.h"
#include "mpu.h"
#include "trace.h"
#include <stdint.h>

extern int apu_probe_exec(void (*fn)(void));

static volatile uint32_t g_probe_val;
static volatile uint32_t g_probe_val2;

/* Xtensa XEA2 RSR a2, <sr> is .byte 0x20, <sr>, 0x03; WSR a2, <sr> is .byte 0x20, <sr>, 0x13 */
static void fn_rd_configid0(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0xb0, 0x03" : "=a"(a2));
	g_probe_val = a2;
}

static void fn_rd_configid1(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0xd0, 0x03" : "=a"(a2));
	g_probe_val = a2;
}

static void fn_rd_prid(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0xeb, 0x03" : "=a"(a2));
	g_probe_val = a2;
}

static void fn_rd_lcount(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0x02, 0x03" : "=a"(a2));
	g_probe_val = a2;
}

static void fn_rd_acclo(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0x10, 0x03" : "=a"(a2));
	g_probe_val = a2;
}

static void fn_probe_cpenable(void)
{
	register uint32_t a2 __asm__("a2");
	uint32_t saved;

	__asm__ __volatile__(".byte 0x20, 0xe0, 0x03" : "=a"(a2));
	saved = a2;
	g_probe_val = saved;

	a2 = 0xffU;
	__asm__ __volatile__(".byte 0x20, 0xe0, 0x13\n\trsync" : "+a"(a2) : : "memory");
	__asm__ __volatile__(".byte 0x20, 0xe0, 0x03" : "=a"(a2));
	g_probe_val2 = a2;

	a2 = saved;
	__asm__ __volatile__(".byte 0x20, 0xe0, 0x13\n\trsync" : "+a"(a2) : : "memory");
}

static void report_sr_probe(const char *label, void (*fn)(void))
{
	g_probe_val = 0xdeadbeefU;
	if (apu_probe_exec(fn) == 0) {
		trace_hex32(label, g_probe_val);
	} else {
		trace_puts(label);
		trace_puts("UNSUPPORTED\n");
	}
}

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
	report_sr_probe("ID: PRID = ", fn_rd_prid);
	report_sr_probe("ID: CONFIGID0 = ", fn_rd_configid0);
	report_sr_probe("ID: CONFIGID1 = ", fn_rd_configid1);
	g_probe_val2 = 0U;
	if (apu_probe_exec(fn_probe_cpenable) == 0) {
		trace_hex32("ID: CPENABLE init = ", g_probe_val);
		trace_hex32("ID: CPENABLE mask = ", g_probe_val2);
	} else {
		trace_puts("ID: CPENABLE = UNSUPPORTED\n");
	}
	report_sr_probe("OPT: LCOUNT (loop) = ", fn_rd_lcount);
	report_sr_probe("OPT: ACCLO (mac16) = ", fn_rd_acclo);

	if (apu_mpu_init(SRAM_BASE) == 0)
		trace_hex32("MPU: L1 I-Cache ON MPUENB=", apu_read_mpuenb());
	else
		trace_puts("MPU: init FAILED (uncached fallback)\n");

	(void)bench_reads_256(APU_TCM_BASE);
	trace_dec("TCM: 256 KiB @ 0x7ff00000, I-Cache+TCM 256rd_cyc=", bench_reads_256(APU_TCM_BASE));
}
