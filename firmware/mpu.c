#include "mpu.h"
#include "trace.h"

extern volatile uint32_t apu_probe_cause;
extern volatile uint32_t apu_probe_epc;
extern volatile uint32_t apu_probe_vec;
int apu_probe_exec(void (*fn)(void));

/* Access Rights: XTHAL_AR_RWXrwx = 15 */
#define MPU_AR_RWX_RWX		15U
/* Memory Types from Xtensa HAL / XTHAL_ENCODE_MEMORY_TYPE */
#define MPU_MEM_NON_CACHEABLE	0x018U
#define MPU_MEM_WRITETHRU	0x0c4U
#define MPU_MEM_WRITEBACK	0x0f7U

static volatile uint32_t g_mpu_sram_base;
static volatile uint32_t g_mpu_sr_val;
static volatile uint32_t g_iii_addr;
static volatile uint32_t g_n_entries;

static void fn_rd_mpuenb(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0x5a, 0x03" : "=a"(a2));
	g_mpu_sr_val = a2;
}

static void fn_rd_mpucfg(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0x5c, 0x03" : "=a"(a2));
	g_mpu_sr_val = a2;
}

static void fn_rd_cacheadrdis(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0x62, 0x03" : "=a"(a2));
	g_mpu_sr_val = a2;
}

static void fn_rd_memctl(void)
{
	register uint32_t a2 __asm__("a2");
	__asm__ __volatile__(".byte 0x20, 0x61, 0x03" : "=a"(a2));
	g_mpu_sr_val = a2;
}

static void fn_enable_memctl(void)
{
	/* Enable I-Cache ways (IUSEWAYS=0x1f) + MEMCTL_INV_EN (bit 23), keep D-Cache ways = 0 */
	register uint32_t a2 __asm__("a2") = 0x00fc0000U;
	__asm__ __volatile__(".byte 0x20, 0x61, 0x13\n\tisync" : "+a"(a2) : : "memory");
	__asm__ __volatile__(".byte 0x20, 0x61, 0x03" : "=a"(a2));
	g_mpu_sr_val = a2;
}

static void fn_iii_line(void)
{
	register uint32_t a2 __asm__("a2") = g_iii_addr;
	__asm__ __volatile__(".byte 0xf2, 0x72, 0x00\n\tisync" : : "a"(a2) : "memory");
}

uint32_t apu_read_mpuenb(void)
{
	g_mpu_sr_val = 0xdead005aU;
	(void)apu_probe_exec(fn_rd_mpuenb);
	return g_mpu_sr_val;
}

uint32_t apu_read_mpucfg(void)
{
	g_mpu_sr_val = 0xdead005cU;
	(void)apu_probe_exec(fn_rd_mpucfg);
	return g_mpu_sr_val;
}

uint32_t apu_read_cacheadrdis(void)
{
	g_mpu_sr_val = 0xdead0062U;
	(void)apu_probe_exec(fn_rd_cacheadrdis);
	return g_mpu_sr_val;
}

static inline void write_mpuenb(uint32_t v)
{
	register uint32_t a2 __asm__("a2") = v;
	__asm__ __volatile__(".byte 0x20, 0x5a, 0x13\n\tisync" : : "a"(a2) : "memory");
}

static inline void write_cacheadrdis(uint32_t v)
{
	register uint32_t a2 __asm__("a2") = v;
	__asm__ __volatile__(".byte 0x20, 0x62, 0x13\n\tisync" : : "a"(a2) : "memory");
}

static __attribute__((noinline, aligned(32))) void
wptlb_raw(uint32_t at, uint32_t as)
{
	__asm__ __volatile__(
		"memw\n\t"
		"wdtlb %0, %1\n\t"
		"isync"
		:
		: "a"(at), "a"(as)
		: "memory");
}

static inline void write_mpu_entry(uint32_t seg, uint32_t vaddr, uint32_t valid,
				   uint32_t ar, uint32_t memtype)
{
	uint32_t as = (vaddr & 0xffffffe0U) | (valid & 1U);
	uint32_t at = ((memtype & 0x1ffU) << 12) | ((ar & 0xfU) << 8) | (seg & 0x1fU);

	wptlb_raw(at, as);
}

static void fn_mpu_program(void)
{
	uint32_t n = g_n_entries;
	uint32_t sram = g_mpu_sram_base;

	write_mpuenb(0U);

	/* Pass 1 (ascending): zero all foreground entries while MPUENB=0 */
	for (uint32_t i = 0; i < n; i++)
		write_mpu_entry(i, 0x00000000U, 0U, MPU_AR_RWX_RWX, MPU_MEM_NON_CACHEABLE);

	/*
	 * Pass 2 (descending [n-1 .. n-4], valid=0) keeps entry[0..n-1]
	 * monotonically non-decreasing after every wdtlb:
	 * [n-4]: 0x00000000 .. sram+0x1000 : SROM, .vectors, .resource_table (uncached)
	 * [n-3]: sram+0x1000 .. sram+2M    : .text, .rodata, .data, .bss (WRITETHRU -> L1 I-Cache ON)
	 * [n-2]: sram+2M .. 0x7ff00000     : vrings, vdev0buf, trace0, GEM DMA (uncached)
	 * [n-1]: 0x7ff00000 .. 0xffffffff  : local TCM + upper regs (uncached)
	 */
	write_mpu_entry(n - 1U, 0x7ff00000U,        0U, MPU_AR_RWX_RWX, MPU_MEM_NON_CACHEABLE);
	write_mpu_entry(n - 2U, sram + 0x00200000U, 0U, MPU_AR_RWX_RWX, MPU_MEM_NON_CACHEABLE);
	write_mpu_entry(n - 3U, sram + 0x00001000U, 0U, MPU_AR_RWX_RWX, MPU_MEM_WRITETHRU);
	write_mpu_entry(n - 4U, 0x00000000U,        0U, MPU_AR_RWX_RWX, MPU_MEM_NON_CACHEABLE);

	write_cacheadrdis(0U);
	/* Enable entries [n-4 .. n-1] atomically after all boundaries are sorted */
	write_mpuenb(0xfU << (n - 4U));
}

int apu_mpu_init(uint32_t sram_base)
{
	g_mpu_sram_base = sram_base;

	g_mpu_sr_val = 0xdead0061U;
	(void)apu_probe_exec(fn_rd_memctl);
	trace_hex32("MEMCTL pre = ", g_mpu_sr_val);

	uint32_t mpucfg = apu_read_mpucfg();
	g_n_entries = mpucfg & 0xffU;
	trace_dec("MPU entries = ", g_n_entries);
	if (g_n_entries < 4U || g_n_entries > 32U)
		g_n_entries = 16U;

	g_iii_addr = 0U;
	if (apu_probe_exec(fn_iii_line) == 0) {
		for (uint32_t a = 16U; a < 65536U; a += 16U) {
			g_iii_addr = a;
			fn_iii_line();
		}
		trace_puts("MPU: iii 64K sweep OK\n");
	}

	if (apu_probe_exec(fn_enable_memctl) == 0)
		trace_hex32("MEMCTL post = ", g_mpu_sr_val);
	else
		trace_hex32("MEMCTL EXC epc=", apu_probe_epc);

	if (apu_probe_exec(fn_mpu_program) != 0) {
		trace_hex32("MPU prog EXC vec=", apu_probe_vec);
		trace_hex32("  cause=", apu_probe_cause);
		trace_hex32("  epc=", apu_probe_epc);
		return -1;
	}
	trace_puts("MPU: programmed OK\n");
	return 0;
}
