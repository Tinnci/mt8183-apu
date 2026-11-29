#include "hw_probe.h"
#include "apu_config.h"
#include "mpu.h"
#include "trace.h"
#include <stdint.h>

extern int apu_probe_exec(void (*fn)(void));
extern volatile uint32_t apu_probe_cause;
extern volatile uint32_t apu_probe_epc;

#ifdef PROBE_FLIX
void flix_probe_run(void);
void flix_probe_post_mpu(void);
#endif

static volatile uint32_t g_probe_val;
static volatile uint32_t g_probe_val2;
static volatile uint32_t g_probe_addr;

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

static void fn_restore_cpenable0(void)
{
	register uint32_t a2 __asm__("a2") = 0U;
	__asm__ __volatile__(".byte 0x20, 0xe0, 0x13\n\trsync" : "+a"(a2) : : "memory");
}

static void fn_probe_mulsh(void)
{
	register int32_t a2 __asm__("a2");
	register int32_t a3 __asm__("a3") = -1000000000;
	register int32_t a4 __asm__("a4") = 1000000000;
	__asm__ __volatile__(".byte 0x40, 0x23, 0xb2" : "=a"(a2) : "a"(a3), "a"(a4));
	g_probe_val = (uint32_t)a2;
}

static void fn_probe_muluh(void)
{
	register uint32_t a2 __asm__("a2");
	register uint32_t a3 __asm__("a3") = 0x80000000U;
	register uint32_t a4 __asm__("a4") = 0x80000000U;
	__asm__ __volatile__(".byte 0x40, 0x23, 0xa2" : "=a"(a2) : "a"(a3), "a"(a4));
	g_probe_val = a2;
}

static void fn_probe_quou(void)
{
	register uint32_t a2 __asm__("a2");
	register uint32_t a3 __asm__("a3") = 100000U;
	register uint32_t a4 __asm__("a4") = 7U;
	__asm__ __volatile__("quou %0, %1, %2" : "=a"(a2) : "a"(a3), "a"(a4));
	g_probe_val = a2;
}

static void fn_probe_clamps(void)
{
	register int32_t a2 __asm__("a2");
	register int32_t a3 __asm__("a3") = 200;
	__asm__ __volatile__(".byte 0x00, 0x23, 0x33" : "=a"(a2) : "a"(a3));
	g_probe_val = (uint32_t)a2;

	a3 = -200;
	__asm__ __volatile__(".byte 0x00, 0x23, 0x33" : "=a"(a2) : "a"(a3));
	g_probe_val2 = (uint32_t)a2;
}

static void fn_probe_sext(void)
{
	register int32_t a2 __asm__("a2");
	register int32_t a3 __asm__("a3") = 0xff;
	__asm__ __volatile__("sext %0, %1, 7" : "=a"(a2) : "a"(a3));
	g_probe_val = (uint32_t)a2;
}

static void fn_probe_rer(void)
{
	register uint32_t a2 __asm__("a2");
	register uint32_t a3 __asm__("a3") = g_probe_addr;
	__asm__ __volatile__("rer %0, %1" : "=a"(a2) : "a"(a3));
	g_probe_val = a2;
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
	report_sr_probe("OPT: mulsh(-1e9*1e9) = ", fn_probe_mulsh);
	report_sr_probe("OPT: muluh(2^31*2^31) = ", fn_probe_muluh);
	report_sr_probe("OPT: quou(100000/7) = ", fn_probe_quou);
	g_probe_val2 = 0U;
	if (apu_probe_exec(fn_probe_clamps) == 0) {
		trace_hex32("OPT: clamps(200,7) = ", g_probe_val);
		trace_hex32("OPT: clamps(-200,7) = ", g_probe_val2);
	} else {
		trace_puts("OPT: clamps = UNSUPPORTED\n");
	}
	report_sr_probe("OPT: sext(0xff,7) = ", fn_probe_sext);
	(void)apu_probe_exec(fn_restore_cpenable0);

	g_probe_addr = 0x110000U;
	g_probe_val = 0xdeadbeefU;
	if (apu_probe_exec(fn_probe_rer) == 0) {
		trace_hex32("ER IDMA(0x110000) = ", g_probe_val);
		for (uint32_t off = 4U; off <= 0x20U; off += 4U) {
			g_probe_addr = 0x110000U + off;
			g_probe_val = 0xdeadbeefU;
			if (apu_probe_exec(fn_probe_rer) == 0) {
				trace_hex32("  IDMA_ER off=", off);
				trace_hex32("          val=", g_probe_val);
			}
		}
	}

#ifdef PROBE_FLIX
	flix_probe_run();
#endif

	if (apu_mpu_init(SRAM_BASE) == 0)
		trace_hex32("MPU: L1 I-Cache ON MPUENB=", apu_read_mpuenb());
	else
		trace_puts("MPU: init FAILED (uncached fallback)\n");

	(void)bench_reads_256(APU_TCM_BASE);
	trace_dec("TCM: 256 KiB @ 0x7ff00000, I-Cache+TCM 256rd_cyc=", bench_reads_256(APU_TCM_BASE));

#ifdef PROBE_FLIX
	flix_probe_post_mpu();
#endif
}
