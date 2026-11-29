#include "apu_config.h"
#include "mpu.h"
#include "trace.h"
#include <stdint.h>

extern int apu_probe_exec(void (*fn)(void));
extern int apu_probe_exec_regs(void *stub_addr, uint32_t *regs_inout);
extern uint8_t apu_probe_regs_ret[];
extern volatile uint32_t apu_probe_cause;

static uint8_t flix_buf[8192] __attribute__((aligned(64)));
static uint8_t idma_dram_bytes[65536 + 128] __attribute__((aligned(64)));
static volatile uint32_t g_cp_mask;

struct idma_desc_2d {
	uint32_t control;
	uint32_t src;
	uint32_t dst;
	uint32_t bytes_per_row;
	uint32_t src_pitch;
	uint32_t dst_pitch;
	uint32_t row_count;
	uint32_t reserved;
};

struct oracle_cand {
	const char *name;
	uint8_t len;
	uint8_t bytes[16];
};

static const struct oracle_cand g_vec_cands[] = {
	/* mtkMemoryCopy & mtkMemoryCopyAligned FLIX64/FLIX128 bundles */
	{ "mc_740",  8U,  { 0x4fU, 0x03U, 0x81U, 0x05U, 0x80U, 0x09U, 0x5aU, 0x00U } },
	{ "mc_748",  8U,  { 0x4fU, 0x52U, 0x81U, 0x05U, 0x81U, 0x09U, 0x5aU, 0x00U } },
	{ "mc_760",  8U,  { 0x4fU, 0x03U, 0x87U, 0x05U, 0x80U, 0x09U, 0x5aU, 0x00U } },
	{ "mc_778",  8U,  { 0x6fU, 0x52U, 0x06U, 0x30U, 0x99U, 0x98U, 0x83U, 0x00U } },
	{ "mc_780",  16U, { 0x6eU, 0x74U, 0xd8U, 0x54U, 0x5fU, 0x80U, 0x99U, 0x00U, 0x31U, 0xa8U, 0x85U, 0x1cU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "mc_790",  8U,  { 0xafU, 0x53U, 0x02U, 0x00U, 0x99U, 0x98U, 0x83U, 0x00U } },
	{ "mc_798",  8U,  { 0xafU, 0x53U, 0x04U, 0x10U, 0x99U, 0x98U, 0x83U, 0x00U } },
	{ "mc_7ca",  8U,  { 0x4fU, 0x12U, 0x87U, 0x05U, 0x81U, 0x15U, 0x5aU, 0x00U } },
	{ "mca_680", 8U,  { 0x4fU, 0x13U, 0x81U, 0x05U, 0x81U, 0xf9U, 0x59U, 0x00U } },
	{ "mca_688", 8U,  { 0x4fU, 0x12U, 0x81U, 0x05U, 0x82U, 0xfbU, 0x59U, 0x00U } },
	{ "mca_6a8", 8U,  { 0x6fU, 0x32U, 0xc2U, 0x2fU, 0x88U, 0x3cU, 0x80U, 0x00U } },
	{ "mca_6b0", 8U,  { 0x6fU, 0xe3U, 0x42U, 0x38U, 0x23U, 0x17U, 0x83U, 0x00U } },
	{ "mca_6c8", 8U,  { 0xafU, 0xe3U, 0xc2U, 0x08U, 0x4bU, 0x17U, 0x83U, 0x00U } },
	{ "mca_6d0", 8U,  { 0xafU, 0xf3U, 0x84U, 0x1fU, 0x4bU, 0x37U, 0x80U, 0x00U } },
	{ "mca_6e8", 8U,  { 0x4fU, 0xe3U, 0x83U, 0x05U, 0x83U, 0x0fU, 0x59U, 0x00U } },
	{ "mca_6f0", 8U,  { 0x2fU, 0xf3U, 0x85U, 0x9dU, 0x4bU, 0x0eU, 0x59U, 0x00U } },
	/* memcpy FLIX128 */
	{ "mcp_580", 16U, { 0x7eU, 0x77U, 0x84U, 0x01U, 0x58U, 0x62U, 0x10U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x1dU, 0xd4U, 0x06U, 0x04U, 0x02U } },
	{ "mcp_5e0", 16U, { 0x7eU, 0x75U, 0xc2U, 0x88U, 0xa0U, 0x31U, 0x44U, 0x01U, 0x30U, 0x60U, 0x85U, 0x38U, 0xb8U, 0x06U, 0x04U, 0x02U } },
	{ "mcp_5f8", 16U, { 0x7eU, 0x65U, 0xc0U, 0x48U, 0x98U, 0x31U, 0x24U, 0x01U, 0x30U, 0x60U, 0xc5U, 0x38U, 0xb8U, 0x06U, 0x04U, 0x02U } },
	{ "mcp_608", 16U, { 0x7eU, 0x14U, 0xc4U, 0x3aU, 0x58U, 0x62U, 0x10U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x00U, 0xf0U, 0x06U, 0x04U, 0x02U } },
	{ "mcp_620", 16U, { 0x3eU, 0x63U, 0xe1U, 0x11U, 0x00U, 0xd4U, 0x84U, 0x08U, 0x07U, 0x20U, 0x10U, 0x02U, 0x40U, 0x08U, 0x04U, 0x02U } },
	/* Pure-FLIX short loops from cam_vpu1_4 & cam_vpu2_0 */
	{ "awb_0",   16U, { 0x9eU, 0x0dU, 0x22U, 0x70U, 0x58U, 0x64U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x32U, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "awb_1",   16U, { 0x9eU, 0x0dU, 0x04U, 0x70U, 0x5aU, 0x60U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x33U, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "ktm_0",   16U, { 0x9eU, 0x02U, 0x22U, 0x70U, 0x58U, 0x60U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x12U, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "ktm_1",   16U, { 0x9eU, 0x02U, 0x24U, 0x70U, 0x58U, 0x62U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x16U, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "l9da_0",  8U,  { 0x6fU, 0x82U, 0x47U, 0x1eU, 0x91U, 0x58U, 0x83U, 0x00U } },
	{ "l9da_1",  8U,  { 0x6fU, 0xcbU, 0x05U, 0x0dU, 0x91U, 0x58U, 0x83U, 0x00U } },
	{ "l9dc_0",  8U,  { 0x8fU, 0x43U, 0x0dU, 0xa3U, 0x04U, 0xd6U, 0x59U, 0x00U } },
	{ "l9dc_1",  8U,  { 0x8fU, 0x93U, 0x0aU, 0x23U, 0x04U, 0xd6U, 0x59U, 0x00U } },
	{ "lcbe_0",  8U,  { 0x8fU, 0xffU, 0x3cU, 0x1fU, 0x1bU, 0x56U, 0x83U, 0x00U } },
	{ "lcbe_1",  8U,  { 0x8fU, 0xa1U, 0xfeU, 0x0eU, 0x1bU, 0x56U, 0x83U, 0x00U } },
	{ "lfc4_0",  8U,  { 0x4fU, 0x5fU, 0x3cU, 0x1fU, 0x1bU, 0x56U, 0x83U, 0x00U } },
	{ "lfc4_1",  8U,  { 0x4fU, 0xf1U, 0xbeU, 0x0eU, 0x1bU, 0x56U, 0x83U, 0x00U } },
	{ "l86c_0",  16U, { 0x9eU, 0x0bU, 0x04U, 0x70U, 0x58U, 0x66U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x0aU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "l86c_1",  16U, { 0x9eU, 0x0bU, 0x06U, 0x70U, 0x58U, 0x66U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x0aU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "l7f2_0",  16U, { 0xdeU, 0x06U, 0xe2U, 0xe9U, 0x5eU, 0x66U, 0x12U, 0x0cU, 0x30U, 0xd0U, 0x85U, 0x0fU, 0xb4U, 0x06U, 0x04U, 0x02U } },
	{ "l7f2_1",  16U, { 0x5eU, 0x92U, 0x66U, 0xf1U, 0x58U, 0x60U, 0x10U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x37U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "ldfb_0",  16U, { 0x3eU, 0xf5U, 0x80U, 0x32U, 0x58U, 0xa2U, 0x4cU, 0x03U, 0x31U, 0xa8U, 0x05U, 0x51U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "ldfb_1",  16U, { 0xbeU, 0xf9U, 0x00U, 0xbbU, 0x5cU, 0xc0U, 0x46U, 0x0bU, 0x31U, 0xa8U, 0x05U, 0x51U, 0xe8U, 0x06U, 0x04U, 0x02U } },
	{ "lcfe_1",  8U,  { 0x6fU, 0x91U, 0x08U, 0x2eU, 0x90U, 0x5cU, 0x83U, 0x00U } },
	{ "lcfe_2",  8U,  { 0x4fU, 0x81U, 0xcaU, 0x2eU, 0x90U, 0x5cU, 0x83U, 0x00U } },
};

static void put_hex(uint32_t v, int digits)
{
	static const char hex[] = "0123456789abcdef";
	char buf[12];
	int i = 0;

	if (digits > 8)
		digits = 8;
	for (int d = digits - 1; d >= 0; d--)
		buf[i++] = hex[(v >> (d * 4)) & 0xfU];
	buf[i] = '\0';
	trace_puts(buf);
}

static void put_u32_inline(uint32_t v)
{
	char tmp[12];
	char out[12];
	int idx = 0;
	int i = 0;

	if (v == 0U) {
		trace_puts("0");
		return;
	}
	while (v > 0U) {
		uint32_t q = v / 10U;
		tmp[idx++] = (char)('0' + (v - q * 10U));
		v = q;
	}
	while (idx > 0)
		out[i++] = tmp[--idx];
	out[i] = '\0';
	trace_puts(out);
}

static inline uint32_t ccount_now(void)
{
	uint32_t c;
	__asm__ __volatile__("rsr.ccount %0" : "=a"(c));
	return c;
}

static void fn_set_cp(void)
{
	register uint32_t a2 __asm__("a2") = g_cp_mask;
	__asm__ __volatile__(".byte 0x20, 0xe0, 0x13\n\trsync" : "+a"(a2) : : "memory");
}

static void set_cpenable(uint32_t mask)
{
	g_cp_mask = mask;
	(void)apu_probe_exec(fn_set_cp);
}

static inline uint32_t rer_raw(uint32_t addr)
{
	uint32_t v;
	__asm__ __volatile__("rer %0, %1" : "=a"(v) : "a"(addr));
	return v;
}

static inline void wer_raw(uint32_t addr, uint32_t val)
{
	__asm__ __volatile__("wer %0, %1\n\trsync" : : "a"(val), "a"(addr) : "memory");
}

#define ORACLE_STUB_OFF		4096U
#define ORACLE_TCM_SLOTS_BASE	0x7ff30000U

static uint32_t expected_slot_word(uint32_t s, uint32_t w)
{
	if (w < 16U)
		return ((0xA0U + s) << 24) | ((w & 0xffU) << 16) | ((s << 8) | w);
	return 0U;
}

static void init_oracle_tcm_slots(uint32_t *regs_out)
{
	for (uint32_t s = 0U; s < 16U; s++) {
		volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + s * 0x100U);
		for (uint32_t w = 0U; w < 64U; w++)
			p[w] = expected_slot_word(s, w);
		regs_out[s] = (uint32_t)(uintptr_t)p;
	}
}

static int run_oracle_bundle(const uint8_t *bytes, uint32_t len, uint32_t cp_mask, uint32_t *regs_inout)
{
	uint32_t jump_pc = (uint32_t)(uintptr_t)&flix_buf[ORACLE_STUB_OFF + len];
	uint32_t target_pc = (uint32_t)(uintptr_t)&apu_probe_regs_ret[0];
	int32_t rel = (int32_t)(target_pc - (jump_pc + 4U));
	uint32_t jword = ((uint32_t)rel << 6) | 0x00000006U;

	set_cpenable(cp_mask);
	for (uint32_t i = 0U; i < sizeof(flix_buf); i++)
		flix_buf[i] = 0x00U;
	for (uint32_t i = 0U; i < len; i++)
		flix_buf[ORACLE_STUB_OFF + i] = bytes[i];
	flix_buf[ORACLE_STUB_OFF + len + 0U] = (uint8_t)(jword & 0xffU);
	flix_buf[ORACLE_STUB_OFF + len + 1U] = (uint8_t)((jword >> 8) & 0xffU);
	flix_buf[ORACLE_STUB_OFF + len + 2U] = (uint8_t)((jword >> 16) & 0xffU);
	__asm__ __volatile__("memw\n\tisync" ::: "memory");

	return apu_probe_exec_regs(&flix_buf[ORACLE_STUB_OFF], regs_inout);
}

static void u64_to_bytes(uint64_t v, uint8_t *out)
{
	for (uint32_t i = 0U; i < 8U; i++)
		out[i] = (uint8_t)((v >> (i * 8U)) & 0xffU);
}

static uint64_t bytes_to_u64(const uint8_t *b)
{
	uint64_t v = 0ULL;
	for (uint32_t i = 0U; i < 8U; i++)
		v |= ((uint64_t)b[i]) << (i * 8U);
	return v;
}

static void summarize_exec(uint64_t b0, uint64_t b1, const char *tag, uint32_t bit, int check_slot2_expect_slot3)
{
	uint8_t stub[16];
	uint32_t regs[16];
	uint32_t before[16];
	u64_to_bytes(b0, stub);
	u64_to_bytes(b1, stub + 8);
	init_oracle_tcm_slots(regs);
	for (uint32_t s = 0U; s < 16U; s++)
		before[s] = regs[s];

	int rc = run_oracle_bundle(stub, 16U, 0x2U, regs);
	if (rc != 0) {
		trace_puts("  "); trace_puts(tag); trace_puts(" b="); put_u32_inline(bit);
		trace_puts(": TRAP C="); put_hex(apu_probe_cause, 2); trace_puts("\n");
		return;
	}

	uint32_t slot2_from3 = 0U;
	int wr_slot = -1;
	uint32_t wr_cnt = 0U;
	uint32_t wr_w0 = 0U;
	for (uint32_t s = 0U; s < 16U; s++) {
		volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + s * 0x100U);
		uint32_t diff = 0U;
		for (uint32_t w = 0U; w < 64U; w++) {
			if (p[w] != expected_slot_word(s, w))
				diff++;
		}
		if (diff > 0U) {
			wr_slot = (int)s;
			wr_cnt = diff;
			wr_w0 = p[0];
		}
	}
	volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
	for (uint32_t w = 0U; w < 16U; w++) {
		if (p2[w] == expected_slot_word(3U, w))
			slot2_from3++;
	}

	/* Print if baseline changed (for VLD/VST sweeps, baseline is a2+64 a3+64 WR[2 w0..15]=a3000300) */
	int is_base = (check_slot2_expect_slot3 &&
		       regs[2] == before[2] + 64U &&
		       regs[3] == before[3] + 64U &&
		       wr_slot == 2 && wr_cnt == 16U && slot2_from3 == 16U);
	if (is_base && tag[0] != 'B')
		return;

	trace_puts("  "); trace_puts(tag);
	if (tag[0] != 'B') {
		trace_puts(" b="); put_u32_inline(bit);
	}
	trace_puts(": OK");
	for (uint32_t r = 0U; r < 15U; r++) {
		if (regs[r] != before[r]) {
			int32_t diff = (int32_t)(regs[r] - before[r]);
			trace_puts(" a"); put_u32_inline(r);
			if (diff >= -512 && diff <= 512) {
				trace_puts(diff >= 0 ? "+" : "");
				if (diff < 0) {
					trace_puts("-");
					put_u32_inline((uint32_t)(-diff));
				} else {
					put_u32_inline((uint32_t)diff);
				}
			} else {
				trace_puts("="); put_hex(regs[r], 8);
			}
		}
	}
	if (wr_slot >= 0) {
		trace_puts(" WR["); put_u32_inline((uint32_t)wr_slot);
		trace_puts(" n="); put_u32_inline(wr_cnt);
		trace_puts(" w0="); put_hex(wr_w0, 8);
		trace_puts("]");
	}
	trace_puts(" m23="); put_u32_inline(slot2_from3);
	trace_puts("\n");
}

static inline uint64_t insn_vld64_ip(uint32_t vr, uint32_t a_src)
{
	return 0x005a09800581004fULL |
	       ((uint64_t)(a_src & 0xfU) << 8) |
	       ((uint64_t)(vr & 0x1fU) << 17);
}

static inline uint64_t insn_vst64_ip(uint32_t vr, uint32_t a_dst)
{
	return 0x005a09810581504fULL |
	       ((uint64_t)(a_dst & 0xfU) << 8) |
	       ((uint64_t)(vr & 0x1fU) << 17);
}

static const struct oracle_cand g_r4d_cands[] = {
	{ "alu128_0",  16U, { 0x9eU, 0x81U, 0xe4U, 0x43U, 0x58U, 0x60U, 0x10U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x38U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_1",  16U, { 0x9eU, 0x3dU, 0x02U, 0x70U, 0x58U, 0x60U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x1eU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_2",  16U, { 0x7eU, 0xf7U, 0x40U, 0x07U, 0x5eU, 0xc2U, 0x96U, 0x09U, 0x31U, 0xa8U, 0x05U, 0x51U, 0xe8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_3",  16U, { 0x5eU, 0xfcU, 0x41U, 0x11U, 0x5fU, 0xe0U, 0x42U, 0x03U, 0x31U, 0xa8U, 0x05U, 0x51U, 0xe8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_4",  16U, { 0x8eU, 0x31U, 0x44U, 0x5cU, 0x04U, 0x04U, 0x20U, 0x03U, 0x0cU, 0x2aU, 0x41U, 0xdbU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_5",  16U, { 0xeeU, 0x88U, 0x31U, 0xf2U, 0x5eU, 0x44U, 0xdcU, 0x82U, 0x31U, 0xa8U, 0x05U, 0x4bU, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_6",  16U, { 0x1eU, 0xd3U, 0x22U, 0x03U, 0x5aU, 0x60U, 0x10U, 0x04U, 0x30U, 0xd0U, 0x05U, 0x37U, 0xc8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_7",  16U, { 0x3eU, 0x63U, 0x20U, 0x02U, 0x5aU, 0x60U, 0x10U, 0x04U, 0x30U, 0xd0U, 0x85U, 0x03U, 0xc4U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_8",  16U, { 0x7eU, 0x31U, 0x10U, 0x9eU, 0x5cU, 0x62U, 0x10U, 0x0cU, 0x30U, 0xd0U, 0x85U, 0x38U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_9",  16U, { 0x3eU, 0xb1U, 0x13U, 0x02U, 0x04U, 0xe4U, 0x00U, 0x08U, 0xb8U, 0x3cU, 0x00U, 0x02U, 0x40U, 0x08U, 0x04U, 0x02U } },
	{ "alu128_10", 16U, { 0x6eU, 0x91U, 0xd1U, 0xe3U, 0x59U, 0xe0U, 0xf9U, 0x8aU, 0x31U, 0x60U, 0x85U, 0x38U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_11", 16U, { 0x5eU, 0x43U, 0x18U, 0x95U, 0x96U, 0x67U, 0x12U, 0x44U, 0x96U, 0xd2U, 0x64U, 0x3fU, 0xc8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_12", 16U, { 0x5eU, 0x43U, 0x10U, 0x7dU, 0x9cU, 0x75U, 0x12U, 0x44U, 0x94U, 0xd2U, 0x64U, 0x3fU, 0xc8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_13", 16U, { 0xceU, 0x73U, 0x02U, 0x21U, 0x5bU, 0x24U, 0x02U, 0x05U, 0x31U, 0x60U, 0x85U, 0x1dU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_14", 16U, { 0x5eU, 0x43U, 0x18U, 0x95U, 0x92U, 0x63U, 0x10U, 0x40U, 0x96U, 0xd2U, 0xe4U, 0x3fU, 0xe8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_15", 16U, { 0x5eU, 0x43U, 0x10U, 0x7dU, 0x98U, 0x71U, 0x10U, 0x40U, 0x94U, 0xd2U, 0xe4U, 0x3fU, 0xe8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_16", 16U, { 0x8eU, 0x55U, 0x4cU, 0x5cU, 0x04U, 0x20U, 0x90U, 0x02U, 0x08U, 0x52U, 0x45U, 0xdbU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_17", 16U, { 0x9eU, 0xbdU, 0x1cU, 0x70U, 0x5aU, 0x60U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x10U, 0xf0U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_18", 16U, { 0x8eU, 0x27U, 0x52U, 0x5cU, 0x04U, 0x44U, 0x84U, 0x00U, 0x02U, 0x4aU, 0x41U, 0x1cU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_19", 16U, { 0x8eU, 0x37U, 0x5aU, 0x5cU, 0x04U, 0x44U, 0x04U, 0x01U, 0x02U, 0x4aU, 0x42U, 0x1cU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_20", 16U, { 0x9eU, 0x57U, 0x6aU, 0x50U, 0x29U, 0xa5U, 0x05U, 0x41U, 0x02U, 0x4dU, 0x41U, 0xacU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "alu128_21", 16U, { 0x4eU, 0xd1U, 0x96U, 0xa4U, 0x15U, 0xf9U, 0xd9U, 0x03U, 0x31U, 0xa8U, 0x05U, 0x37U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_22", 16U, { 0xdeU, 0xc1U, 0xc1U, 0x02U, 0x00U, 0x34U, 0x04U, 0x78U, 0xf6U, 0x39U, 0x10U, 0x02U, 0x40U, 0x08U, 0x04U, 0x02U } },
	{ "alu128_23", 16U, { 0x9eU, 0x0aU, 0x00U, 0x70U, 0x58U, 0x62U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x4eU, 0xf5U, 0x06U, 0x04U, 0x02U } },
	{ "alu64_24",  8U,  { 0x8fU, 0x84U, 0x58U, 0x06U, 0x91U, 0xe8U, 0x81U, 0x00U } },
	{ "alu64_25",  8U,  { 0xefU, 0xf1U, 0x64U, 0x1dU, 0x7dU, 0x8eU, 0x83U, 0x00U } },
	{ "alu64_26",  8U,  { 0x8fU, 0xe4U, 0xc8U, 0x53U, 0x95U, 0xe8U, 0x81U, 0x00U } },
	{ "alu64_27",  8U,  { 0x2fU, 0x81U, 0x5aU, 0xeeU, 0x91U, 0x58U, 0x83U, 0x00U } },
	{ "alu64_28",  8U,  { 0x6fU, 0xddU, 0x96U, 0xb5U, 0x53U, 0x04U, 0x5aU, 0x00U } },
	{ "alu64_29",  8U,  { 0x4fU, 0x03U, 0x2aU, 0x60U, 0x9dU, 0x98U, 0x83U, 0x00U } },
	{ "alu64_30",  8U,  { 0x6fU, 0xe2U, 0x04U, 0x6cU, 0x99U, 0x78U, 0x83U, 0x00U } },
	{ "alu64_31",  8U,  { 0x6fU, 0xe2U, 0x04U, 0x60U, 0x9bU, 0x78U, 0x83U, 0x00U } },
	{ "alu64_32",  8U,  { 0x4fU, 0xe6U, 0x04U, 0x6cU, 0x98U, 0x78U, 0x83U, 0x00U } },
	{ "alu64_33",  8U,  { 0x6fU, 0xc2U, 0x22U, 0x64U, 0x43U, 0x7aU, 0x83U, 0x00U } },
};

static uint32_t vreg_tag(uint32_t vr)
{
	uint32_t v = vr + 1U;
	return (v << 16) | v;
}

static void load_16_vregs(void)
{
	uint8_t stub[64];
	uint32_t regs[16];

	for (uint32_t half = 0U; half < 2U; half++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = half * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			uint32_t tv = vreg_tag(vr);
			for (uint32_t w = 0U; w < 16U; w++)
				p[w] = tv;
			u64_to_bytes(insn_vld64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
	}
}

static void dump_16_vregs(uint32_t *out_w0)
{
	uint8_t stub[64];
	uint32_t regs[16];

	for (uint32_t half = 0U; half < 2U; half++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = half * 8U + s;
			u64_to_bytes(insn_vst64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = half * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			out_w0[vr] = p[0];
		}
	}
}

static const struct oracle_cand g_r4e_cands[] = {
	/* xiCvtColor_U8A2 math bundles */
	{ "cvt_c55",   16U, { 0x5eU, 0xe2U, 0x1aU, 0x41U, 0x58U, 0x20U, 0x2cU, 0x00U, 0x30U, 0xa8U, 0x85U, 0x36U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_c65",   16U, { 0x7eU, 0x35U, 0x42U, 0x42U, 0xa8U, 0x66U, 0x10U, 0x20U, 0x8aU, 0xd2U, 0x24U, 0x0aU, 0xd4U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_c95",   16U, { 0x0eU, 0xb2U, 0xd9U, 0x73U, 0x3aU, 0xe2U, 0x13U, 0x47U, 0xcdU, 0xa8U, 0x95U, 0x03U, 0xf8U, 0x04U, 0x04U, 0x02U } },
	{ "cvt_ca5",   16U, { 0xdeU, 0xaaU, 0xd8U, 0x82U, 0x10U, 0xa3U, 0x7eU, 0xa5U, 0x0dU, 0xa8U, 0x24U, 0x03U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_cb5",   16U, { 0xdeU, 0x70U, 0x80U, 0x92U, 0x61U, 0xe1U, 0x7eU, 0x27U, 0x09U, 0xa8U, 0x64U, 0x02U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_d05",   16U, { 0x9eU, 0xf5U, 0x04U, 0x70U, 0x43U, 0x20U, 0x92U, 0x00U, 0x00U, 0xd9U, 0x04U, 0x51U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_d55",   16U, { 0x9eU, 0xf5U, 0x04U, 0x70U, 0x0aU, 0x60U, 0x12U, 0x60U, 0x02U, 0xd0U, 0x00U, 0x51U, 0xf8U, 0x04U, 0x04U, 0x02U } },
	{ "cvt_d65",   16U, { 0x9eU, 0xf5U, 0x04U, 0x70U, 0x12U, 0x60U, 0x12U, 0x00U, 0x06U, 0xd0U, 0x41U, 0x51U, 0xf8U, 0x04U, 0x04U, 0x02U } },
	{ "cvt_d75",   16U, { 0x9eU, 0xf5U, 0x04U, 0x70U, 0x12U, 0x60U, 0x12U, 0x00U, 0x80U, 0xd0U, 0x01U, 0x51U, 0xf8U, 0x04U, 0x04U, 0x02U } },
	{ "cvt_da5",   16U, { 0x9eU, 0xfdU, 0x17U, 0x27U, 0x5cU, 0x66U, 0x10U, 0x00U, 0x30U, 0xd0U, 0x85U, 0xf8U, 0xf3U, 0x06U, 0x04U, 0x02U } },
	/* Re-test alu128_0..23 checking vr16..31 too */
	{ "alu128_0",  16U, { 0x9eU, 0x81U, 0xe4U, 0x43U, 0x58U, 0x60U, 0x10U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x38U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_1",  16U, { 0x9eU, 0x3dU, 0x02U, 0x70U, 0x58U, 0x60U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x05U, 0x1eU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_2",  16U, { 0x7eU, 0xf7U, 0x40U, 0x07U, 0x5eU, 0xc2U, 0x96U, 0x09U, 0x31U, 0xa8U, 0x05U, 0x51U, 0xe8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_5",  16U, { 0xeeU, 0x88U, 0x31U, 0xf2U, 0x5eU, 0x44U, 0xdcU, 0x82U, 0x31U, 0xa8U, 0x05U, 0x4bU, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_8",  16U, { 0x7eU, 0x31U, 0x10U, 0x9eU, 0x5cU, 0x62U, 0x10U, 0x0cU, 0x30U, 0xd0U, 0x85U, 0x38U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_10", 16U, { 0x6eU, 0x91U, 0xd1U, 0xe3U, 0x59U, 0xe0U, 0xf9U, 0x8aU, 0x31U, 0x60U, 0x85U, 0x38U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_11", 16U, { 0x5eU, 0x43U, 0x18U, 0x95U, 0x96U, 0x67U, 0x12U, 0x44U, 0x96U, 0xd2U, 0x64U, 0x3fU, 0xc8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_12", 16U, { 0x5eU, 0x43U, 0x10U, 0x7dU, 0x9cU, 0x75U, 0x12U, 0x44U, 0x94U, 0xd2U, 0x64U, 0x3fU, 0xc8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_13", 16U, { 0xceU, 0x73U, 0x02U, 0x21U, 0x5bU, 0x24U, 0x02U, 0x05U, 0x31U, 0x60U, 0x85U, 0x1dU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_16", 16U, { 0x8eU, 0x55U, 0x4cU, 0x5cU, 0x04U, 0x20U, 0x90U, 0x02U, 0x08U, 0x52U, 0x45U, 0xdbU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_18", 16U, { 0x8eU, 0x27U, 0x52U, 0x5cU, 0x04U, 0x44U, 0x84U, 0x00U, 0x02U, 0x4aU, 0x41U, 0x1cU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_19", 16U, { 0x8eU, 0x37U, 0x5aU, 0x5cU, 0x04U, 0x44U, 0x04U, 0x01U, 0x02U, 0x4aU, 0x42U, 0x1cU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "alu128_20", 16U, { 0x9eU, 0x57U, 0x6aU, 0x50U, 0x29U, 0xa5U, 0x05U, 0x41U, 0x02U, 0x4dU, 0x41U, 0xacU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "alu128_21", 16U, { 0x4eU, 0xd1U, 0x96U, 0xa4U, 0x15U, 0xf9U, 0xd9U, 0x03U, 0x31U, 0xa8U, 0x05U, 0x37U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "alu128_23", 16U, { 0x9eU, 0x0aU, 0x00U, 0x70U, 0x58U, 0x62U, 0x12U, 0x00U, 0x30U, 0xd0U, 0x85U, 0x4eU, 0xf5U, 0x06U, 0x04U, 0x02U } },
	{ "alu64_25",  8U,  { 0xefU, 0xf1U, 0x64U, 0x1dU, 0x7dU, 0x8eU, 0x83U, 0x00U } },
	{ "alu64_28",  8U,  { 0x6fU, 0xddU, 0x96U, 0xb5U, 0x53U, 0x04U, 0x5aU, 0x00U } },
	{ "alu64_30",  8U,  { 0x6fU, 0xe2U, 0x04U, 0x6cU, 0x99U, 0x78U, 0x83U, 0x00U } },
};

static uint32_t vreg_tag_off(uint32_t vr, uint32_t off)
{
	uint32_t v = vr + off;
	return (v << 16) | v;
}

static void load_32_vregs(uint32_t off)
{
	uint8_t stub[64];
	uint32_t regs[16];

	for (uint32_t q = 0U; q < 4U; q++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			uint32_t tv = vreg_tag_off(vr, off);
			for (uint32_t w = 0U; w < 16U; w++)
				p[w] = tv;
			u64_to_bytes(insn_vld64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
	}
}

static void dump_32_vregs(uint32_t *out_w0)
{
	uint8_t stub[64];
	uint32_t regs[16];

	for (uint32_t q = 0U; q < 4U; q++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			u64_to_bytes(insn_vst64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			out_w0[vr] = p[0];
		}
	}
}

static uint32_t vreg_tag_fmt(uint32_t vr, uint32_t off, int is_i8)
{
	uint32_t v = (vr + off) & 0xffffU;
	if (is_i8) {
		uint32_t b = v & 0xffU;
		return (b << 24) | (b << 16) | (b << 8) | b;
	}
	return (v << 16) | v;
}

static void load_32_vregs_fmt(uint32_t off, int is_i8)
{
	uint8_t stub[64];
	uint32_t regs[16];

	for (uint32_t q = 0U; q < 4U; q++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			uint32_t tv = vreg_tag_fmt(vr, off, is_i8);
			for (uint32_t w = 0U; w < 16U; w++)
				p[w] = tv;
			u64_to_bytes(insn_vld64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
	}
}

static void dump_32_vregs_w(uint32_t *out_w0, uint32_t *out_w1)
{
	uint8_t stub[64];
	uint32_t regs[16];

	for (uint32_t q = 0U; q < 4U; q++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			u64_to_bytes(insn_vst64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			out_w0[vr] = p[0];
			if (out_w1)
				out_w1[vr] = p[1];
		}
	}
}

struct r5a_chain {
	const char *name;
	uint8_t n_insns;
	uint8_t insns[8][16];
};

static const struct r5a_chain g_r5a_chains[] = {
	/* Chain 1: RUN #0 MUL -> both 18080402 packs */
	{ "r0_mul_p", 3U, {
		{ 0x9eU, 0x35U, 0x66U, 0x5cU, 0x02U, 0x20U, 0x90U, 0x01U, 0x00U, 0x10U, 0xd4U, 0xb4U, 0x3cU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x92U, 0x4aU, 0x5cU, 0x05U, 0x40U, 0x10U, 0x03U, 0x0aU, 0x02U, 0x46U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0xafU, 0x50U, 0x5cU, 0x04U, 0x60U, 0x90U, 0x03U, 0x0aU, 0x02U, 0x47U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
	}},
	/* Chain 2: RUN #0 MUL + MULA -> both 18080402 packs */
	{ "r0_mac_p", 4U, {
		{ 0x9eU, 0x35U, 0x66U, 0x5cU, 0x02U, 0x20U, 0x90U, 0x01U, 0x00U, 0x10U, 0xd4U, 0xb4U, 0x3cU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x35U, 0x66U, 0x54U, 0x03U, 0x20U, 0x28U, 0x03U, 0x00U, 0x10U, 0xccU, 0xf4U, 0x3dU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x92U, 0x4aU, 0x5cU, 0x05U, 0x40U, 0x10U, 0x03U, 0x0aU, 0x02U, 0x46U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0xafU, 0x50U, 0x5cU, 0x04U, 0x60U, 0x90U, 0x03U, 0x0aU, 0x02U, 0x47U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
	}},
	/* Chain 3: RUN #1 MUL -> all 5 epilogue packs (18080402 + 1b080402) */
	{ "r1_mul_p", 6U, {
		{ 0x8eU, 0x35U, 0x66U, 0x5cU, 0x03U, 0x60U, 0x30U, 0x81U, 0x00U, 0x00U, 0xccU, 0x74U, 0x3cU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x05U, 0x40U, 0x5cU, 0x05U, 0x20U, 0x80U, 0x01U, 0x0cU, 0x02U, 0x43U, 0x28U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x26U, 0x50U, 0x5cU, 0x05U, 0x40U, 0x80U, 0x00U, 0x0cU, 0x02U, 0x41U, 0x28U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0x0aU, 0x42U, 0x5cU, 0x07U, 0x42U, 0x84U, 0x01U, 0x06U, 0x4aU, 0x43U, 0x3fU, 0x1bU, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0x2aU, 0x52U, 0x5cU, 0x07U, 0x42U, 0x84U, 0x00U, 0x06U, 0x4aU, 0x41U, 0x3fU, 0x1bU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0xb0U, 0x44U, 0x5cU, 0x07U, 0x00U, 0xc0U, 0x81U, 0x08U, 0x4aU, 0x43U, 0x59U, 0x1bU, 0x08U, 0x04U, 0x02U },
	}},
	/* Chain 4: RUN #1 MUL + MULA -> all 5 epilogue packs */
	{ "r1_mac_p", 7U, {
		{ 0x8eU, 0x35U, 0x66U, 0x5cU, 0x03U, 0x60U, 0x30U, 0x81U, 0x00U, 0x00U, 0xccU, 0x74U, 0x3cU, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0x35U, 0x66U, 0x54U, 0x02U, 0x60U, 0x1cU, 0x82U, 0x00U, 0x08U, 0xd4U, 0xf4U, 0x3dU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x05U, 0x40U, 0x5cU, 0x05U, 0x20U, 0x80U, 0x01U, 0x0cU, 0x02U, 0x43U, 0x28U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x26U, 0x50U, 0x5cU, 0x05U, 0x40U, 0x80U, 0x00U, 0x0cU, 0x02U, 0x41U, 0x28U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0x0aU, 0x42U, 0x5cU, 0x07U, 0x42U, 0x84U, 0x01U, 0x06U, 0x4aU, 0x43U, 0x3fU, 0x1bU, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0x2aU, 0x52U, 0x5cU, 0x07U, 0x42U, 0x84U, 0x00U, 0x06U, 0x4aU, 0x41U, 0x3fU, 0x1bU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0xb0U, 0x44U, 0x5cU, 0x07U, 0x00U, 0xc0U, 0x81U, 0x08U, 0x4aU, 0x43U, 0x59U, 0x1bU, 0x08U, 0x04U, 0x02U },
	}},
	/* Chain 5: Double MULA check (MUL + MULA + MULA -> should 3x product or change delta!) */
	{ "r0_2mac", 5U, {
		{ 0x9eU, 0x35U, 0x66U, 0x5cU, 0x02U, 0x20U, 0x90U, 0x01U, 0x00U, 0x10U, 0xd4U, 0xb4U, 0x3cU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x35U, 0x66U, 0x54U, 0x03U, 0x20U, 0x28U, 0x03U, 0x00U, 0x10U, 0xccU, 0xf4U, 0x3dU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x35U, 0x66U, 0x54U, 0x03U, 0x20U, 0x28U, 0x03U, 0x00U, 0x10U, 0xccU, 0xf4U, 0x3dU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x92U, 0x4aU, 0x5cU, 0x05U, 0x40U, 0x10U, 0x03U, 0x0aU, 0x02U, 0x46U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0xafU, 0x50U, 0x5cU, 0x04U, 0x60U, 0x90U, 0x03U, 0x0aU, 0x02U, 0x47U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
	}},
	/* Chain 6: Individual RUN #0 MULA alone + packs */
	{ "r0_mula_only", 3U, {
		{ 0x9eU, 0x35U, 0x66U, 0x54U, 0x03U, 0x20U, 0x28U, 0x03U, 0x00U, 0x10U, 0xccU, 0xf4U, 0x3dU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x92U, 0x4aU, 0x5cU, 0x05U, 0x40U, 0x10U, 0x03U, 0x0aU, 0x02U, 0x46U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0xafU, 0x50U, 0x5cU, 0x04U, 0x60U, 0x90U, 0x03U, 0x0aU, 0x02U, 0x47U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
	}},
	/* Chain 7: Non-0402 cluster 700b24b3 + f8020402 */
	{ "clus_0102", 2U, {
		{ 0x9eU, 0x75U, 0x68U, 0x50U, 0x0bU, 0x21U, 0xc9U, 0x06U, 0x87U, 0x83U, 0xc0U, 0xbfU, 0xe0U, 0x8cU, 0x01U, 0x02U },
		{ 0x9eU, 0xf5U, 0x04U, 0x70U, 0xa2U, 0x60U, 0x12U, 0x00U, 0x8eU, 0xd5U, 0x09U, 0x51U, 0xf8U, 0x02U, 0x04U, 0x02U },
	}},
	/* Chain 8: RUN #0 init (7021cb5d) + MUL + packs */
	{ "r0_init_mul_p", 6U, {
		{ 0x3eU, 0x35U, 0x87U, 0x58U, 0xafU, 0xf9U, 0xfeU, 0x72U, 0xb0U, 0x13U, 0x8cU, 0xb4U, 0x34U, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x35U, 0x66U, 0x5cU, 0x02U, 0x20U, 0x90U, 0x01U, 0x00U, 0x10U, 0xd4U, 0xb4U, 0x3cU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0x92U, 0x4aU, 0x5cU, 0x05U, 0x40U, 0x10U, 0x03U, 0x0aU, 0x02U, 0x46U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0xafU, 0x50U, 0x5cU, 0x04U, 0x60U, 0x90U, 0x03U, 0x0aU, 0x02U, 0x47U, 0x18U, 0x18U, 0x08U, 0x04U, 0x02U },
		{ 0x8eU, 0x0aU, 0x42U, 0x5cU, 0x07U, 0x42U, 0x84U, 0x01U, 0x06U, 0x4aU, 0x43U, 0x3fU, 0x1bU, 0x08U, 0x04U, 0x02U },
		{ 0x9eU, 0xb0U, 0x44U, 0x5cU, 0x07U, 0x00U, 0xc0U, 0x81U, 0x08U, 0x4aU, 0x43U, 0x59U, 0x1bU, 0x08U, 0x04U, 0x02U },
	}},
};

static const struct oracle_cand g_r5a2_cands[] = {
	/* xiCvtColor_U8 + xiResizeBilinear2 (cam_vpu1_4) */
	{ "cvt_8805", 16U, { 0xaeU, 0xb1U, 0x84U, 0x22U, 0x59U, 0x80U, 0xc9U, 0x00U, 0x31U, 0xa8U, 0x85U, 0x38U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_8835", 16U, { 0x9eU, 0xa1U, 0x03U, 0x8fU, 0xa0U, 0x60U, 0x10U, 0x68U, 0x08U, 0xd0U, 0x86U, 0x38U, 0xf8U, 0x04U, 0x04U, 0x02U } },
	{ "cvt_8845", 16U, { 0x4eU, 0x91U, 0x08U, 0x5eU, 0x5cU, 0x40U, 0x44U, 0x04U, 0x30U, 0xa8U, 0x85U, 0x38U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_885d", 16U, { 0x7eU, 0x38U, 0x22U, 0x74U, 0xa8U, 0x60U, 0x12U, 0x20U, 0x8aU, 0xd2U, 0xa4U, 0x0cU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_886f", 16U, { 0xfeU, 0x21U, 0xd0U, 0x53U, 0xc0U, 0xe5U, 0x00U, 0x08U, 0x06U, 0x52U, 0x00U, 0x01U, 0x40U, 0x08U, 0x04U, 0x02U } },
	{ "cvt_88d9", 16U, { 0x5eU, 0x35U, 0x87U, 0x42U, 0x5aU, 0xa6U, 0x4dU, 0x82U, 0x31U, 0xa8U, 0x05U, 0x4eU, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "cvt_8ced", 16U, { 0x8eU, 0x17U, 0x40U, 0x50U, 0x70U, 0x20U, 0x80U, 0x03U, 0x4aU, 0x48U, 0x46U, 0xdaU, 0x13U, 0x08U, 0x04U, 0x02U } },
	{ "rsz_8e85", 16U, { 0x8eU, 0x80U, 0x00U, 0x7dU, 0x05U, 0x20U, 0x48U, 0x80U, 0x05U, 0x02U, 0x5bU, 0x7dU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "rsz_8fc0", 16U, { 0x4eU, 0x68U, 0xc1U, 0x36U, 0x69U, 0x79U, 0xc8U, 0xfdU, 0xe9U, 0xf7U, 0x0aU, 0x4cU, 0x1fU, 0x7dU, 0x79U, 0x01U } },
	{ "rsz_9050", 16U, { 0xaeU, 0xcfU, 0x79U, 0x4fU, 0xbeU, 0x82U, 0xf4U, 0x39U, 0xc4U, 0x08U, 0xa1U, 0x4bU, 0x2bU, 0xdcU, 0x68U, 0x01U } },
	{ "rsz_9060", 16U, { 0xfeU, 0xf4U, 0xbbU, 0x97U, 0xabU, 0x0fU, 0xddU, 0x24U, 0x92U, 0xcdU, 0x2bU, 0x28U, 0x16U, 0x08U, 0x04U, 0x02U } },
	{ "rsz_9095", 16U, { 0x7eU, 0x35U, 0x04U, 0x50U, 0x6eU, 0x00U, 0x05U, 0x49U, 0x1eU, 0x4dU, 0x4dU, 0x1cU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "rsz_90dd", 16U, { 0x8eU, 0x4dU, 0x7cU, 0x58U, 0xe3U, 0x79U, 0x50U, 0x02U, 0x9aU, 0x4aU, 0x50U, 0x69U, 0x13U, 0x08U, 0x04U, 0x02U } },
	{ "rsz_90fd", 16U, { 0x9eU, 0x10U, 0x46U, 0x58U, 0xa5U, 0x7fU, 0xe0U, 0x00U, 0x82U, 0x4aU, 0x4fU, 0x1eU, 0x13U, 0x08U, 0x04U, 0x02U } },
	{ "rsz_9160", 16U, { 0x3eU, 0x33U, 0xafU, 0x2dU, 0xa1U, 0xd6U, 0x85U, 0x22U, 0xc4U, 0xd1U, 0x00U, 0xfeU, 0x23U, 0xcdU, 0x28U, 0x01U } },
	/* Top cam_vpu2_0 FLIX128 compute families (080402 + 0102 + 6901) */
	{ "ap_1b_5c", 16U, { 0xdeU, 0x42U, 0x09U, 0x5cU, 0x04U, 0x66U, 0xeeU, 0x86U, 0x0aU, 0x3aU, 0xdaU, 0xe4U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_40_02", 16U, { 0xceU, 0xb0U, 0x84U, 0x02U, 0x06U, 0x06U, 0x84U, 0x09U, 0x08U, 0x22U, 0x18U, 0x02U, 0x40U, 0x08U, 0x04U, 0x02U } },
	{ "ap_e08c",  16U, { 0x9eU, 0x75U, 0x68U, 0x50U, 0x0bU, 0x21U, 0xc8U, 0x02U, 0x87U, 0x81U, 0xc0U, 0xbfU, 0xe0U, 0x8cU, 0x01U, 0x02U } },
	{ "ap_17_50", 16U, { 0x9eU, 0xa8U, 0x58U, 0x50U, 0xa6U, 0xd1U, 0xd0U, 0x63U, 0xa0U, 0x2fU, 0x66U, 0xbcU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_40_42", 16U, { 0xdeU, 0x8cU, 0x51U, 0x42U, 0x87U, 0xe9U, 0x00U, 0x10U, 0x06U, 0x02U, 0x40U, 0x01U, 0x40U, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_58", 16U, { 0x9eU, 0x8dU, 0x50U, 0x58U, 0x3aU, 0xdfU, 0x90U, 0x61U, 0x46U, 0x51U, 0x41U, 0xdeU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_58", 16U, { 0x9eU, 0x23U, 0x40U, 0x58U, 0xaaU, 0x95U, 0x40U, 0x03U, 0xa0U, 0x2fU, 0x48U, 0xbcU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_1a_5c", 16U, { 0x9eU, 0xa9U, 0x68U, 0x5cU, 0x04U, 0x44U, 0x00U, 0x81U, 0x00U, 0x2aU, 0x48U, 0x2bU, 0x1aU, 0x08U, 0x04U, 0x02U } },
	{ "ap_18_5c", 16U, { 0x9eU, 0x52U, 0x40U, 0x5cU, 0x04U, 0x20U, 0x00U, 0x01U, 0x08U, 0x02U, 0x41U, 0x0cU, 0x18U, 0x08U, 0x04U, 0x02U } },
	{ "ap_e03c",  16U, { 0x8eU, 0x75U, 0x68U, 0x50U, 0x0aU, 0xe1U, 0x11U, 0x01U, 0x47U, 0x18U, 0xc0U, 0xbfU, 0xe0U, 0x3cU, 0x01U, 0x02U } },
	{ "ap_17_5c", 16U, { 0x9eU, 0x49U, 0x60U, 0x5cU, 0x68U, 0xb5U, 0x81U, 0x41U, 0x62U, 0x4dU, 0x43U, 0x1cU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_54", 16U, { 0xaeU, 0x55U, 0x8fU, 0x54U, 0x3bU, 0x3bU, 0x8eU, 0xf1U, 0xb8U, 0x41U, 0x15U, 0xc9U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_54", 16U, { 0x9eU, 0x97U, 0x5aU, 0x54U, 0x6cU, 0x14U, 0x41U, 0x43U, 0x22U, 0x4cU, 0x40U, 0x1cU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_0f_50", 16U, { 0x7eU, 0xa0U, 0xbaU, 0x50U, 0x9bU, 0x48U, 0x0bU, 0x08U, 0xd8U, 0x01U, 0x40U, 0xabU, 0x0fU, 0x08U, 0x04U, 0x02U } },
	{ "ap_0e_58", 16U, { 0x8eU, 0xafU, 0x52U, 0x58U, 0xa4U, 0xe7U, 0x90U, 0x02U, 0x80U, 0x2dU, 0x65U, 0x28U, 0x0eU, 0x08U, 0x04U, 0x02U } },
	{ "ap_6901",  16U, { 0xaeU, 0xd9U, 0xa2U, 0x82U, 0x26U, 0xfbU, 0x90U, 0xd8U, 0x84U, 0x33U, 0x20U, 0xedU, 0xe0U, 0x5bU, 0x69U, 0x01U } },
	{ "ap_0102a", 16U, { 0x6eU, 0xc7U, 0xccU, 0xaaU, 0x83U, 0xaeU, 0x94U, 0x05U, 0x83U, 0x18U, 0xc0U, 0xa3U, 0xa0U, 0x3aU, 0x01U, 0x02U } },
	{ "ap_0302a", 16U, { 0xfeU, 0xffU, 0xe0U, 0x82U, 0x8dU, 0xcfU, 0x00U, 0x0cU, 0x18U, 0x51U, 0x00U, 0xe9U, 0xaaU, 0x2dU, 0x03U, 0x02U } },
	{ "ap_2901a", 16U, { 0x2eU, 0x23U, 0x98U, 0xf3U, 0x63U, 0xe4U, 0x90U, 0x6bU, 0x0cU, 0x4bU, 0x29U, 0xf5U, 0x23U, 0x77U, 0x29U, 0x01U } },
	{ "ap_6801a", 16U, { 0x2eU, 0xe9U, 0xd8U, 0x32U, 0xfeU, 0x43U, 0x07U, 0x02U, 0x00U, 0x32U, 0x55U, 0xeeU, 0x60U, 0xc7U, 0x68U, 0x01U } },
};

static const struct oracle_cand g_r5b_cands[] = {
	/* Direct rsz_8e85 neighbors + cam_vpu2_0 7d/7e/7f + 0x700b24b3..2523 */
	{ "rsz_8e72", 16U, { 0xdeU, 0x91U, 0x4cU, 0x12U, 0x28U, 0x79U, 0x12U, 0x5cU, 0xb0U, 0xd2U, 0x24U, 0x37U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "rsz_8e95", 16U, { 0xdeU, 0x49U, 0x06U, 0x22U, 0x5aU, 0x04U, 0xc6U, 0x8cU, 0x31U, 0xa8U, 0x85U, 0x50U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "rsz_8ea8", 16U, { 0x4eU, 0x38U, 0x70U, 0x32U, 0x59U, 0x00U, 0xe1U, 0x03U, 0x31U, 0xc0U, 0x05U, 0x51U, 0xd8U, 0x06U, 0x04U, 0x02U } },
	{ "rsz_8eb8", 16U, { 0xceU, 0x80U, 0x30U, 0x52U, 0x5bU, 0x64U, 0x5bU, 0x0dU, 0x31U, 0xb8U, 0x05U, 0x4eU, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "rsz_8ec8", 16U, { 0xceU, 0xf5U, 0x04U, 0x42U, 0x5bU, 0x60U, 0x5bU, 0x0dU, 0x31U, 0xb8U, 0x05U, 0x51U, 0xf8U, 0x06U, 0x04U, 0x02U } },
	{ "rsz_8ee8", 16U, { 0x8eU, 0x3fU, 0x02U, 0x70U, 0x59U, 0x62U, 0x53U, 0x01U, 0x31U, 0xb8U, 0x85U, 0x1dU, 0xf4U, 0x06U, 0x04U, 0x02U } },
	{ "ap_eef1b", 16U, { 0x8eU, 0x62U, 0x04U, 0xbdU, 0x07U, 0x40U, 0x08U, 0x82U, 0x0eU, 0x4aU, 0x45U, 0x7dU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_f02df", 16U, { 0x8eU, 0x5eU, 0x1cU, 0x3dU, 0x07U, 0x00U, 0x08U, 0x02U, 0x0eU, 0x4aU, 0x41U, 0x7dU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_c3f9a", 16U, { 0xeeU, 0xb1U, 0x81U, 0x2cU, 0x05U, 0x44U, 0x1aU, 0x8aU, 0x02U, 0x4aU, 0x45U, 0x7fU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_c4470", 16U, { 0x6eU, 0x58U, 0x0cU, 0x5cU, 0x04U, 0x20U, 0x10U, 0x82U, 0x06U, 0x42U, 0x42U, 0x7fU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_c2108", 16U, { 0x8eU, 0x6fU, 0x7aU, 0x5cU, 0x07U, 0x60U, 0xb0U, 0x80U, 0x0aU, 0x4aU, 0x5fU, 0x7eU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_f2be9", 16U, { 0x8eU, 0xb4U, 0x76U, 0x54U, 0x3bU, 0xbaU, 0x54U, 0x23U, 0x68U, 0x44U, 0x5fU, 0x7eU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_b2523", 16U, { 0x8eU, 0xf5U, 0x04U, 0x70U, 0xaaU, 0xf1U, 0x1fU, 0x00U, 0x8aU, 0x5dU, 0x4eU, 0x51U, 0x78U, 0x03U, 0x04U, 0x02U } },
};

static const struct oracle_cand g_r5b2_cands[] = {
	{ "ap_1b_d0", 16U, { 0xceU, 0x90U, 0x40U, 0x1cU, 0x04U, 0x26U, 0x8aU, 0x07U, 0x02U, 0x02U, 0xc6U, 0xd2U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_10", 16U, { 0x8eU, 0x25U, 0x70U, 0x5cU, 0x06U, 0x20U, 0x00U, 0x00U, 0x0aU, 0x4aU, 0x48U, 0x1cU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_50", 16U, { 0x8eU, 0x72U, 0x5aU, 0x5cU, 0x07U, 0x06U, 0xa0U, 0x81U, 0x08U, 0x4aU, 0x48U, 0x5fU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_60", 16U, { 0x8eU, 0x7dU, 0x78U, 0x5cU, 0x06U, 0x60U, 0x80U, 0x80U, 0x0aU, 0x4aU, 0x49U, 0x69U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_2e_10", 16U, { 0xfeU, 0x35U, 0xe7U, 0xdbU, 0x22U, 0x39U, 0x5cU, 0xe6U, 0xc0U, 0x40U, 0xb4U, 0x13U, 0x2eU, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_30", 16U, { 0x2eU, 0x41U, 0xa2U, 0x53U, 0x34U, 0x4bU, 0x39U, 0x2aU, 0x1dU, 0xbdU, 0x84U, 0x33U, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_40", 16U, { 0x2eU, 0x41U, 0xa2U, 0x53U, 0x3cU, 0x4bU, 0x39U, 0x6aU, 0x1dU, 0xbdU, 0x84U, 0x45U, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_10", 16U, { 0xfeU, 0x7bU, 0x7fU, 0x0bU, 0xa8U, 0xf5U, 0x67U, 0x42U, 0xa2U, 0xcdU, 0x94U, 0x14U, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_40", 16U, { 0x0eU, 0x35U, 0x9fU, 0x8fU, 0x04U, 0x24U, 0xa4U, 0x83U, 0x0bU, 0xcaU, 0x0fU, 0x48U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_0e_20", 16U, { 0xfeU, 0x84U, 0x91U, 0x5eU, 0xd8U, 0x27U, 0xa8U, 0x07U, 0x84U, 0xc5U, 0x25U, 0x2cU, 0x0eU, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_30", 16U, { 0x8eU, 0x58U, 0x46U, 0x5cU, 0x3dU, 0xf9U, 0xa0U, 0x62U, 0x08U, 0x50U, 0x4eU, 0x3bU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_90", 16U, { 0x3eU, 0xa9U, 0x12U, 0x8dU, 0x05U, 0x46U, 0x00U, 0x91U, 0x0eU, 0xcaU, 0x07U, 0x91U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_35_f0", 16U, { 0x9eU, 0x35U, 0x46U, 0x5cU, 0xa3U, 0xe1U, 0x20U, 0x82U, 0x40U, 0x73U, 0x84U, 0xf5U, 0x35U, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_80", 16U, { 0x6eU, 0x92U, 0x28U, 0x3cU, 0x05U, 0x42U, 0xc6U, 0x88U, 0x09U, 0x42U, 0x52U, 0x8aU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_50", 16U, { 0x8eU, 0x6bU, 0x70U, 0x5cU, 0x2fU, 0x45U, 0x80U, 0x62U, 0x08U, 0x4dU, 0x45U, 0x5dU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_1b_a0", 16U, { 0x9eU, 0x14U, 0x78U, 0x50U, 0xffU, 0x91U, 0x74U, 0x01U, 0x1aU, 0x49U, 0x49U, 0xacU, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "ap_2d_f0", 16U, { 0x8eU, 0x35U, 0x46U, 0x5cU, 0x92U, 0x01U, 0xa4U, 0xa0U, 0x80U, 0x88U, 0xacU, 0xf5U, 0x2dU, 0x08U, 0x04U, 0x02U } },
	{ "ap_18_10", 16U, { 0xceU, 0x9aU, 0x5eU, 0x33U, 0x7dU, 0xf6U, 0x18U, 0xbeU, 0xc4U, 0x41U, 0x0cU, 0x1aU, 0x18U, 0x08U, 0x04U, 0x02U } },
	{ "ap_3e_10", 16U, { 0x9eU, 0x27U, 0x68U, 0x54U, 0x02U, 0x24U, 0x8cU, 0x01U, 0x08U, 0x10U, 0xc3U, 0x14U, 0x3eU, 0x08U, 0x04U, 0x02U } },
	{ "ap_0c_20", 16U, { 0x9eU, 0xcdU, 0xa5U, 0x29U, 0xedU, 0xd1U, 0xcdU, 0x63U, 0xb1U, 0xcbU, 0x0cU, 0x29U, 0x0cU, 0x08U, 0x04U, 0x02U } },
	{ "ap_17_a0", 16U, { 0x5eU, 0x1cU, 0x23U, 0xe3U, 0x2dU, 0x04U, 0x0dU, 0xcdU, 0x43U, 0xcdU, 0x05U, 0xacU, 0x17U, 0x08U, 0x04U, 0x02U } },
	{ "ap_0f_10", 16U, { 0x2eU, 0x21U, 0xf2U, 0x87U, 0x84U, 0x2cU, 0x00U, 0x00U, 0xcbU, 0xb8U, 0x84U, 0x17U, 0x0fU, 0x08U, 0x04U, 0x02U } },
	{ "ap_0f_b0", 16U, { 0x8eU, 0x1dU, 0xc9U, 0x03U, 0xa9U, 0xccU, 0x04U, 0x87U, 0x11U, 0x2cU, 0xa5U, 0xb1U, 0x0fU, 0x08U, 0x04U, 0x02U } },
	{ "ap_0f_d0", 16U, { 0x2eU, 0x02U, 0xc1U, 0x17U, 0x62U, 0xbcU, 0x81U, 0x1fU, 0x73U, 0xcbU, 0xc6U, 0xd2U, 0x0fU, 0x08U, 0x04U, 0x02U } },
};

static void load_custom_v22_v24(uint16_t a, uint16_t b)
{
	uint8_t stub[16];
	uint32_t regs[16];
	init_oracle_tcm_slots(regs);
	volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
	volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);
	uint32_t wa = ((uint32_t)a << 16) | (uint32_t)a;
	uint32_t wb = ((uint32_t)b << 16) | (uint32_t)b;
	for (uint32_t w = 0U; w < 16U; w++) { p2[w] = wa; p3[w] = wb; }
	u64_to_bytes(insn_vld64_ip(22U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(24U, 3U), stub + 8);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
}

static const struct oracle_cand g_q13_cands[] = {
	{ "q13_94f5", 16U, { 0x9eU, 0x1aU, 0x54U, 0x50U, 0x52U, 0x86U, 0x90U, 0xa0U, 0x0aU, 0x48U, 0x49U, 0xa8U, 0x1bU, 0x08U, 0x04U, 0x02U } },
	{ "q13_95dd", 16U, { 0x8eU, 0x14U, 0x2eU, 0x36U, 0x01U, 0x69U, 0x5cU, 0x40U, 0x00U, 0x2dU, 0xf0U, 0x20U, 0x0cU, 0x08U, 0x04U, 0x02U } },
	{ "q13_95f5", 16U, { 0x8eU, 0xd4U, 0x60U, 0x54U, 0x7cU, 0x26U, 0x80U, 0x03U, 0xb2U, 0x4bU, 0x46U, 0xdaU, 0x13U, 0x08U, 0x04U, 0x02U } },
	{ "q13_963d", 16U, { 0x6eU, 0x2fU, 0xbfU, 0x1dU, 0x36U, 0xe7U, 0xdcU, 0x0aU, 0xc1U, 0xd1U, 0x20U, 0xbeU, 0x15U, 0x5dU, 0x29U, 0x01U } },
	{ "q13_9650", 16U, { 0x3eU, 0x32U, 0x9fU, 0x4dU, 0xecU, 0xceU, 0xc9U, 0x0fU, 0x80U, 0x8bU, 0xceU, 0xc6U, 0x23U, 0x5dU, 0x39U, 0x01U } },
	{ "q13_9a20", 16U, { 0xaeU, 0xc1U, 0x4aU, 0x62U, 0xbdU, 0x08U, 0xffU, 0x17U, 0xc2U, 0x73U, 0x0aU, 0x4dU, 0x5cU, 0xedU, 0x78U, 0x01U } },
	{ "q13_9aa2", 16U, { 0x2eU, 0x24U, 0xe6U, 0x46U, 0x41U, 0x50U, 0x55U, 0x80U, 0x50U, 0xadU, 0xadU, 0xa7U, 0x0fU, 0x08U, 0x04U, 0x02U } },
	{ "q13_9b3a", 16U, { 0x8eU, 0x91U, 0x66U, 0x54U, 0xbcU, 0x24U, 0x80U, 0x82U, 0x0aU, 0x3aU, 0x44U, 0x1eU, 0x13U, 0x08U, 0x04U, 0x02U } },
	{ "q13_9ead", 16U, { 0x8eU, 0x14U, 0x4eU, 0x5cU, 0x05U, 0x60U, 0x14U, 0x80U, 0x00U, 0x2aU, 0x5eU, 0x48U, 0x1aU, 0x08U, 0x04U, 0x02U } },
	{ "q13_9f45", 16U, { 0x9eU, 0xcdU, 0x5aU, 0x50U, 0x0bU, 0xa1U, 0xacU, 0x0dU, 0x07U, 0x57U, 0xc0U, 0xbbU, 0xe0U, 0x8cU, 0x01U, 0x02U } },
	{ "q13_9f60", 16U, { 0x3eU, 0x33U, 0x2fU, 0x2aU, 0xbdU, 0xafU, 0x90U, 0x08U, 0x81U, 0xceU, 0x20U, 0xfeU, 0x23U, 0x5dU, 0x29U, 0x01U } },
};

struct var_chain {
	const char *name;
	uint8_t total_len;
	uint8_t bytes[96];
};

static const struct var_chain g_r5c_chains[] = {
	/* Ex 1: 700bc97f + 700bc98f + 700bc99f + 700bc9a7 (48B) */
	{ "bc97f", 48U, {
		0x9e,0x14,0x56,0x50,0x0b,0x07,0x40,0x08,0xc7,0x9c,0xc0,0xb7,0xe0,0x8c,0x01,0x02,
		0x9e,0x54,0x5a,0x50,0x2f,0x0c,0x61,0xfc,0xab,0xd6,0x8f,0xb3,0xe0,0x8c,0x01,0x02,
		0x0f,0x25,0x87,0x34,0x6d,0x15,0x5a,0x00,
		0x0f,0x25,0x87,0x74,0xe1,0x14,0x5a,0x00,
	}},
	/* Ex 3: 700bdb44 + 700bdb54 + 700bdb64 + 700bdb6c (48B) */
	{ "bdb44", 48U, {
		0x9e,0x75,0x68,0x50,0x0b,0x01,0x49,0x09,0x07,0xa5,0xc0,0xbf,0xe0,0x8c,0x01,0x02,
		0x8e,0x75,0x68,0x50,0x0b,0x01,0x39,0x07,0x07,0x84,0xc0,0xbf,0xe0,0x8c,0x01,0x02,
		0x0f,0x25,0x87,0x64,0xc5,0x14,0x5a,0x00,
		0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00,
	}},
	/* Ex 2: 700bcb24 + 700bcb34 + 700bcb44 + 700bcb5c + 700bcb64 (64B) */
	{ "bcb24", 64U, {
		0x9e,0x54,0x72,0x50,0xbf,0x15,0x41,0xe8,0x5f,0xad,0x8b,0xb3,0xe0,0x8c,0x01,0x02,
		0x9e,0x75,0x68,0x50,0x0b,0x01,0x30,0x06,0x87,0x73,0xc0,0xbf,0xe0,0x8c,0x01,0x02,
		0x0f,0x25,0x87,0x54,0xa1,0x14,0x5a,0x00,
		0x0f,0xca,0x81,0xdc,0xb4,0xc8,0x59,0x00,
		0x1e,0xf5,0x05,0xcb,0x5f,0x20,0x23,0x88,0x30,0xb0,0x05,0x51,0xf8,0x06,0x04,0x02,
	}},
	/* Ex 0 full: 700b24b3 + c3 + e3 + f3 + 2503 + 250b + 2513 + 251b (88B) */
	{ "b24b3", 96U, {
		0x9e,0x75,0x68,0x50,0x0b,0x21,0xc9,0x06,0x87,0x83,0xc0,0xbf,0xe0,0x8c,0x01,0x02,
		0x9e,0x75,0x68,0x50,0x0b,0xa1,0x4c,0x01,0x07,0x8b,0xc0,0xbf,0xe0,0x8c,0x01,0x02,
		0x9e,0x75,0x68,0x50,0x0b,0x21,0x4c,0x06,0x87,0x88,0xc0,0xbf,0xe0,0x8c,0x01,0x02,
		0x9e,0xf5,0x04,0x70,0xa2,0x60,0x12,0x00,0x8e,0xd5,0x09,0x51,0xf8,0x02,0x04,0x02,
		0x0f,0x80,0x01,0xd6,0x30,0x8c,0x83,0x00,
		0xcf,0x83,0x00,0xbe,0x30,0x8c,0x83,0x00,
		0x8f,0x25,0x46,0xca,0x15,0x14,0x62,0x00,
		0x0f,0x25,0x06,0xa1,0x55,0x15,0x52,0x00,
	}},
};

static void fill_const_32_vregs(uint32_t word_val)
{
	uint8_t stub[64];
	uint32_t regs[16];
	for (uint32_t q = 0U; q < 4U; q++) {
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 8U; s++) {
			uint32_t vr = q * 8U + s;
			volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + (s + 2U) * 0x100U);
			for (uint32_t w = 0U; w < 16U; w++) p[w] = word_val;
			u64_to_bytes(insn_vld64_ip(vr, s + 2U), stub + s * 8U);
		}
		(void)run_oracle_bundle(stub, 64U, 0x2U, regs);
	}
}

static void run_va_test(const uint8_t *code, uint32_t len, uint32_t off, uint32_t *vout_all)
{
	uint32_t regs[16];
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	static const uint8_t clear_b44[16] = { 0x9e,0x75,0x68,0x50,0x0b,0x01,0x49,0x09,0x07,0xa5,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	(void)run_oracle_bundle(clear_b44, 16U, 0x2U, regs);
	load_32_vregs_fmt(off, 0);
	init_oracle_tcm_slots(regs);
	int rc = run_oracle_bundle(code, len, 0x2U, regs);
	(void)rc;
	dump_32_vregs_w(vout_all, 0);
}

void flix_probe_run(void)
{
#ifdef PROBE_R5F
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands;
	(void)g_r5b2_cands; (void)g_q13_cands; (void)g_r5c_chains; (void)load_custom_v22_v24;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;
	(void)run_va_test;

	static const uint8_t b44[16] = { 0x9e,0x75,0x68,0x50,0x0b,0x01,0x49,0x09,0x07,0xa5,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	static const uint8_t b54[16] = { 0x8e,0x75,0x68,0x50,0x0b,0x01,0x39,0x07,0x07,0x84,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	static const uint8_t b6c[8]  = { 0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00 };
	static const uint8_t pk_cands[4][8] = {
		{ 0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00 }, /* b6c */
		{ 0x0f,0x80,0x01,0xd6,0x30,0x8c,0x83,0x00 }, /* 700b2503 */
		{ 0xcf,0x83,0x00,0xbe,0x30,0x8c,0x83,0x00 }, /* 700b250b */
		{ 0xcf,0xc2,0xe4,0xcd,0x94,0x8c,0x83,0x00 }, /* 700eef2b */
	};
	static const uint8_t vbrd[8] = { 0xef,0xf1,0x64,0x1d,0x7d,0x8e,0x83,0x00 };

	uint8_t buf[32], stub[64];
	uint32_t regs[16], vout[32], base_p[16] = { 0U };
	volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
	volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);

	trace_puts("=== FLIX_R5F2 START ===\n");

	/* Helper pattern: load_regs_only without clobbering TCM p2/p3: init slots ONCE then reuse regs via copy */
	/* 1. MOVVRW (b6c) bits [25:22] exhaustive (16 combos) on 32 distinct i16 lanes vr18=[100..131], vr20=[1..32] */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	for (uint32_t w = 0U; w < 16U; w++) {
		p2[w] = ((101U + 2U * w) << 16) | (100U + 2U * w);
		p3[w] = ((2U + 2U * w) << 16) | (1U + 2U * w);
	}
	u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
	(void)run_oracle_bundle(b44, 16U, 0x2U, regs);

	trace_puts("[1] MOVVRW bits [25:22] (16 combos) w0..15:\n");
	for (uint32_t m = 0U; m < 16U; m++) {
		uint32_t tmp_regs[16];
		for (uint32_t i = 0U; i < 16U; i++) tmp_regs[i] = regs[i];
		for (uint32_t j = 0U; j < 8U; j++) buf[j] = b6c[j];
		/* Clear bits 22..25 then set m << 22 */
		buf[2] = (uint8_t)((buf[2] & 0x3fU) | ((m & 3U) << 6));
		buf[3] = (uint8_t)((buf[3] & 0xfcU) | ((m >> 2) & 3U));
		fill_const_32_vregs(0U);
		int rc = run_oracle_bundle(buf, 8U, 0x2U, tmp_regs);
		init_oracle_tcm_slots(tmp_regs);
		u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, tmp_regs);
		trace_puts("  m="); put_u32_inline(m); trace_puts(" rc="); put_u32_inline((uint32_t)rc);
		trace_puts(" w0..7:");
		for (uint32_t w = 0U; w < 8U; w++) { trace_puts(" "); put_hex(p2[w], 8); }
		trace_puts(" | w8..15:");
		for (uint32_t w = 8U; w < 16U; w++) { trace_puts(" "); put_hex(p2[w], 8); }
		trace_puts("\n");
	}
	(void)pk_cands; (void)base_p; (void)vout;

	/* 2. Fixed b44 ZERO/ACC + va0..va3 sweep: init_oracle_tcm_slots FIRST, then write p2/p3! */
	trace_puts("[2] b44 ZERO vs ACC & single-bit sweep (seed=500, step=25):\n");
	uint32_t diff_va_bits[16];
	uint32_t diff_va_cnt = 0U;

	/* Verify ZERO=b44 vs ACC=b44^b4 with clean (10,20) and (3,4) */
	for (uint32_t step = 0U; step < 3U; step++) {
		fill_const_32_vregs(0U);
		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x000a000aU; p3[w] = 0x00140014U; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		(void)run_oracle_bundle(b44, 16U, 0x2U, regs);

		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x00030003U; p3[w] = 0x00040004U; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
		if (step >= 1U) buf[0] ^= (1U << 4);
		(void)run_oracle_bundle(buf, 16U, 0x2U, regs);
		if (step == 2U) (void)run_oracle_bundle(buf, 16U, 0x2U, regs);

		(void)run_oracle_bundle(b6c, 8U, 0x2U, regs);
		init_oracle_tcm_slots(regs);
		u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
		trace_puts("  acc_step"); put_u32_inline(step);
		trace_puts(": w0="); put_u32_inline(p2[0]); trace_puts(" w1="); put_hex(p2[1], 8); trace_puts("\n");
	}
	(void)b54;

	/* Sweep single-bit flips on b44 (seed=500, step=(3,4)->25) */
	for (uint32_t b = 4U; b < 128U; b++) {
		if ((b >= 50U && b <= 59U) || (b >= 70U && b <= 79U)) continue;
		fill_const_32_vregs(0U);
		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x000a000aU; p3[w] = 0x00140014U; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		(void)run_oracle_bundle(b44, 16U, 0x2U, regs);

		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x00030003U; p3[w] = 0x00040004U; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
		buf[b >> 3] ^= (1U << (b & 7U));
		int rc = run_oracle_bundle(buf, 16U, 0x2U, regs);
		if (rc != 0) continue;
		(void)run_oracle_bundle(b6c, 8U, 0x2U, regs);
		init_oracle_tcm_slots(regs);
		u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
		if (p2[0] != 25U || p2[1] != 0U) {
			trace_puts("  b44_b"); put_u32_inline(b);
			trace_puts(" w0="); put_u32_inline(p2[0]); trace_puts(" ("); put_hex(p2[0], 8);
			trace_puts(") w1="); put_hex(p2[1], 8); trace_puts("\n");
			if (p2[0] == 500U && diff_va_cnt < 16U)
				diff_va_bits[diff_va_cnt++] = b;
		}
	}

	/* 3. For any b44 bit that left base va=500 untouched (candidate other va!), sweep b6c flips to find its reader! */
	trace_puts("[3] Cross-check other-va candidates (cnt="); put_u32_inline(diff_va_cnt); trace_puts("):\n");
	for (uint32_t di = 0U; di < diff_va_cnt; di++) {
		uint32_t bf = diff_va_bits[di];
		/* Seed base va=500 and candidate va=170 (7^2+11^2) */
		fill_const_32_vregs(0U);
		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x000a000aU; p3[w] = 0x00140014U; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		(void)run_oracle_bundle(b44, 16U, 0x2U, regs);

		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x00070007U; p3[w] = 0x000b000bU; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
		buf[bf >> 3] ^= (1U << (bf & 7U));
		(void)run_oracle_bundle(buf, 16U, 0x2U, regs);

		for (uint32_t rb = 5U; rb < 64U; rb++) {
			if ((rb >= 28U && rb <= 31U) || rb == 34U) continue;
			for (uint32_t j = 0U; j < 8U; j++) buf[j] = b6c[j];
			buf[rb >> 3] ^= (1U << (rb & 7U));
			fill_const_32_vregs(0U);
			int rc = run_oracle_bundle(buf, 8U, 0x2U, regs);
			if (rc != 0) continue;
			init_oracle_tcm_slots(regs);
			u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
			(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
			if (p2[0] == 170U) {
				trace_puts("  PAIR: b44_b"); put_u32_inline(bf);
				trace_puts(" <-> b6c_b"); put_u32_inline(rb); trace_puts(" == 170!\n");
			}
		}
	}

	/* 4. Pure negative: (-7)*13 + (-7)*13 = -182 = 0xffffff4a, and VBRD16 (-7) */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0xfff9fff9U; p3[w] = 0x000d000dU; }
	u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
	for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
	buf[56 >> 3] ^= (1U << (56 & 7)); buf[57 >> 3] ^= (1U << (57 & 7)); /* B1: 18->20 */
	buf[71 >> 3] ^= (1U << (71 & 7)); buf[72 >> 3] ^= (1U << (72 & 7)); /* A2: 20->18 */
	(void)run_oracle_bundle(buf, 16U, 0x2U, regs);
	/* Read with both b6c and b6c^b25 */
	for (uint32_t pass = 0U; pass < 2U; pass++) {
		for (uint32_t j = 0U; j < 8U; j++) buf[j] = b6c[j];
		if (pass == 1U) buf[25 >> 3] ^= (1U << (25 & 7));
		(void)run_oracle_bundle(buf, 8U, 0x2U, regs);
		init_oracle_tcm_slots(regs);
		u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
		trace_puts("[4] PURE_NEG p="); put_u32_inline(pass);
		trace_puts(" w0="); put_hex(p2[0], 8);
		trace_puts(" w1="); put_hex(p2[1], 8);
		trace_puts(" w2="); put_hex(p2[2], 8);
		trace_puts(" w7="); put_hex(p2[7], 8);
		trace_puts(" w8="); put_hex(p2[8], 8); trace_puts("\n");
	}

	/* VBRD16 check (-7 = 0xfffffff9 -> 0xfff9fff9) */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	regs[5] = 0xfffffff9U;
	for (uint32_t j = 0U; j < 8U; j++) buf[j] = vbrd[j];
	buf[0] ^= (1U << 5); /* b5=0 => VBRD16 */
	(void)run_oracle_bundle(buf, 8U, 0x2U, regs);
	init_oracle_tcm_slots(regs);
	u64_to_bytes(insn_vst64_ip(17U, 2U), stub);
	(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
	trace_puts("[5] VBRD16(-7): w0="); put_hex(p2[0], 8);
	trace_puts(" w15="); put_hex(p2[15], 8); trace_puts("\n");

	trace_puts("=== FLIX_R5F END ===\n");
#elif defined(PROBE_R5E)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands;
	(void)g_r5b2_cands; (void)g_q13_cands; (void)g_r5c_chains; (void)load_custom_v22_v24;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;
	(void)run_va_test;

	static const uint8_t b44[16] = { 0x9e,0x75,0x68,0x50,0x0b,0x01,0x49,0x09,0x07,0xa5,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	static const uint8_t b6c[8]  = { 0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00 };
	static const uint8_t pk_candidates[4][8] = {
		{ 0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00 }, /* b6c */
		{ 0x0f,0x80,0x01,0xd6,0x30,0x8c,0x83,0x00 }, /* 700b2503 */
		{ 0xcf,0x83,0x00,0xbe,0x30,0x8c,0x83,0x00 }, /* 700b250b */
		{ 0xcf,0xc2,0xe4,0xcd,0x94,0x8c,0x83,0x00 }, /* 700eef2b */
	};
	uint8_t buf[32], stub[64];
	uint32_t regs[16], vout[32];

	trace_puts("=== FLIX_VA_LANE_R5E2 START ===\n");
	/* 1. Put 32 distinct i16 lanes [100..131] in vr18, [1..32] in vr20, 0 in all others! */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
	volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);
	for (uint32_t w = 0U; w < 16U; w++) {
		uint32_t a0 = 100U + 2U * w;
		uint32_t a1 = 101U + 2U * w;
		uint32_t b0 = 1U + 2U * w;
		uint32_t b1 = 2U + 2U * w;
		p2[w] = (a1 << 16) | a0;
		p3[w] = (b1 << 16) | b0;
	}
	u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);

	for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
	for (uint32_t j = 0U; j < 8U; j++) buf[16U + j] = b6c[j];
	init_oracle_tcm_slots(regs);
	(void)run_oracle_bundle(buf, 24U, 0x2U, regs);
	init_oracle_tcm_slots(regs);
	u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
	(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
	trace_puts("  V19_32LANES:");
	for (uint32_t w = 0U; w < 16U; w++) { trace_puts(" "); put_hex(p2[w], 8); }
	trace_puts("\n");

	/* 2. Signed check: vr18 = -7, vr20 = 13 (via b44 ^ flip vrB1 so vr18 * vr20!) */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	for (uint32_t w = 0U; w < 16U; w++) {
		p2[w] = 0xfff9fff9U; /* -7 */
		p3[w] = 0x000d000dU; /* +13 */
	}
	u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
	for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
	/* Flip srcB1 (b55..59 = 18 -> 20: 18 ^ 20 = 6 = b56 + b57!) */
	buf[56 >> 3] ^= (1U << (56 & 7));
	buf[57 >> 3] ^= (1U << (57 & 7));
	for (uint32_t j = 0U; j < 8U; j++) buf[16U + j] = b6c[j];
	init_oracle_tcm_slots(regs);
	(void)run_oracle_bundle(buf, 24U, 0x2U, regs);
	init_oracle_tcm_slots(regs);
	u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
	(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
	trace_puts("  NEG(-7*13 + 13*13 = 78?): w0="); put_hex(p2[0], 8); trace_puts(" w1="); put_hex(p2[1], 8); trace_puts("\n");

	/* 3. Big values (vr18 = 1000, vr20 = 1000 -> check 32-bit vs >65536!) */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x03e803e8U; p3[w] = 0x03e803e8U; }
	u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
	for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
	for (uint32_t j = 0U; j < 8U; j++) buf[16U + j] = b6c[j];
	init_oracle_tcm_slots(regs);
	(void)run_oracle_bundle(buf, 24U, 0x2U, regs);
	init_oracle_tcm_slots(regs);
	u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
	(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
	trace_puts("  BIG(1000^2 + 1000^2 = 2M=0x1e8480): w0="); put_hex(p2[0], 8); trace_puts(" w1="); put_hex(p2[1], 8); trace_puts("\n");

	/* 4. Check all pk_candidates after BIG(2M) */
	for (uint32_t pi = 0U; pi < 4U; pi++) {
		load_32_vregs_fmt(1U, 0); /* tag v0..v31 */
		/* re-run b44 with 1000 */
		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p2[w] = 0x03e803e8U; p3[w] = 0x03e803e8U; }
		u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
		u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
		(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
		init_oracle_tcm_slots(regs);
		(void)run_oracle_bundle(b44, 16U, 0x2U, regs);
		init_oracle_tcm_slots(regs);
		for (uint32_t j = 0U; j < 8U; j++) stub[j] = pk_candidates[pi][j];
		int rc = run_oracle_bundle(stub, 8U, 0x2U, regs);
		dump_32_vregs_w(vout, 0);
		trace_puts("  PK_"); put_u32_inline(pi); trace_puts(": ");
		if (rc) { trace_puts("TRAP\n"); continue; }
		for (uint32_t r = 0U; r < 32U; r++) {
			if (r == 18U || r == 20U) continue;
			if (vout[r] != vreg_tag_fmt(r, 1U, 0)) {
				trace_puts(" v"); put_u32_inline(r); trace_puts("="); put_hex(vout[r], 8);
			}
		}
		trace_puts("\n");
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_VA_LANE_R5E2 END ===\n");
#elif defined(PROBE_R5D)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands;
	(void)g_r5b2_cands; (void)g_q13_cands; (void)g_r5c_chains; (void)load_custom_v22_v24;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;

	static const uint8_t b44[16] = { 0x9e,0x75,0x68,0x50,0x0b,0x01,0x49,0x09,0x07,0xa5,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	static const uint8_t b54[16] = { 0x8e,0x75,0x68,0x50,0x0b,0x01,0x39,0x07,0x07,0x84,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	static const uint8_t b64[8]  = { 0x0f,0x25,0x87,0x64,0xc5,0x14,0x5a,0x00 };
	static const uint8_t b6c[8]  = { 0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00 };
	uint8_t buf[64];
	uint32_t regs[16], vout[32], vw1[32];

	trace_puts("=== FLIX_VA_SPLIT_R5D2 START ===\n");
	for (int mode = 0; mode < 8; mode++) {
		uint32_t off = (mode == 6) ? 10U : ((mode == 7) ? 50U : 1U);
		uint32_t len = 0U;
		fill_const_32_vregs(0U);
		init_oracle_tcm_slots(regs);
		(void)run_oracle_bundle(b44, 16U, 0x2U, regs); /* try clear */

		load_32_vregs_fmt(off, 0);
		if (mode == 0) {
			for (uint32_t j = 0U; j < 8U; j++) buf[j] = b6c[j];
			len = 8U;
		} else if (mode == 1) {
			for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
			for (uint32_t j = 0U; j < 8U; j++) buf[16U + j] = b6c[j];
			len = 24U;
		} else if (mode == 2) {
			for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
			for (uint32_t j = 0U; j < 16U; j++) buf[16U + j] = b44[j];
			for (uint32_t j = 0U; j < 8U; j++) buf[32U + j] = b6c[j];
			len = 40U;
		} else if (mode == 3) {
			for (uint32_t j = 0U; j < 16U; j++) buf[j] = b54[j];
			for (uint32_t j = 0U; j < 8U; j++) buf[16U + j] = b6c[j];
			len = 24U;
		} else if (mode == 4) {
			for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
			for (uint32_t j = 0U; j < 16U; j++) buf[16U + j] = b54[j];
			for (uint32_t j = 0U; j < 8U; j++) buf[32U + j] = b6c[j];
			len = 40U;
		} else {
			/* Full bdb44 original sequence (mode 5: o=1, mode 6: o=10, mode 7: o=50) */
			for (uint32_t j = 0U; j < 16U; j++) buf[j] = b44[j];
			for (uint32_t j = 0U; j < 16U; j++) buf[16U + j] = b54[j];
			for (uint32_t j = 0U; j < 8U; j++) buf[32U + j] = b64[j];
			for (uint32_t j = 0U; j < 8U; j++) buf[40U + j] = b6c[j];
			len = 48U;
		}
		init_oracle_tcm_slots(regs);
		int rc = run_oracle_bundle(buf, len, 0x2U, regs);
		dump_32_vregs_w(vout, vw1);
		trace_puts("  m="); put_u32_inline((uint32_t)mode);
		if (rc) { trace_puts(" TRAP\n"); continue; }
		for (uint32_t r = 0U; r < 32U; r++) {
			if (vout[r] != vreg_tag_fmt(r, off, 0) || vw1[r] != vreg_tag_fmt(r, off, 0)) {
				trace_puts(" v"); put_u32_inline(r);
				trace_puts("="); put_hex(vout[r], 8);
				if (vw1[r] != vout[r]) { trace_puts("/"); put_hex(vw1[r], 8); }
			}
		}
		trace_puts("\n");
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_VA_SPLIT_R5D2 END ===\n");
#elif defined(PROBE_R5C)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands;
	(void)g_r5b2_cands; (void)g_q13_cands; (void)load_custom_v22_v24;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;

	uint32_t regs[16], v1[32], v10[32], v50[32];
	trace_puts("=== FLIX_VA_EPILOGUE_R5C START ===\n");
	uint32_t n_c = (uint32_t)(sizeof(g_r5c_chains) / sizeof(g_r5c_chains[0]));
	for (int is_i8 = 0; is_i8 <= 1; is_i8++) {
		trace_puts(is_i8 ? "-- MODE I8 --\n" : "-- MODE I16 --\n");
		for (uint32_t ci = 0U; ci < n_c; ci++) {
			const struct var_chain *ch = &g_r5c_chains[ci];
			load_32_vregs_fmt(1U, is_i8); init_oracle_tcm_slots(regs);
			int rc1 = run_oracle_bundle(ch->bytes, ch->total_len, 0x2U, regs); dump_32_vregs_w(v1, 0);
			load_32_vregs_fmt(10U, is_i8); init_oracle_tcm_slots(regs);
			int rc10 = run_oracle_bundle(ch->bytes, ch->total_len, 0x2U, regs); dump_32_vregs_w(v10, 0);
			load_32_vregs_fmt(50U, is_i8); init_oracle_tcm_slots(regs);
			int rc50 = run_oracle_bundle(ch->bytes, ch->total_len, 0x2U, regs); dump_32_vregs_w(v50, 0);

			trace_puts("  "); trace_puts(ch->name); trace_puts(": ");
			if (rc1 || rc10 || rc50) { trace_puts("TRAP\n"); continue; }
			for (uint32_t r = 0U; r < 32U; r++) {
				if (v1[r] != vreg_tag_fmt(r, 1U, is_i8) || v50[r] != vreg_tag_fmt(r, 50U, is_i8)) {
					int32_t d10 = (int32_t)(int16_t)(v10[r] & 0xffffU) - (int32_t)(int16_t)(v1[r] & 0xffffU);
					int32_t d50 = (int32_t)(int16_t)(v50[r] & 0xffffU) - (int32_t)(int16_t)(v10[r] & 0xffffU);
					int is_q = (d50 * 9 != d10 * 40) && ((d10 != 0) || (d50 != 0));
					trace_puts(is_q ? " *QUAD* v" : " v"); put_u32_inline(r);
					trace_puts("=("); put_hex(v1[r], 8); trace_puts(","); put_hex(v10[r], 8);
					trace_puts(","); put_hex(v50[r], 8); trace_puts(")");
				}
			}
			trace_puts("\n");
		}
	}

	/* Quick bitflip map of ADD16 (alu128_11: 5e 43 18 95 96 67 12 44 96 d2 64 3f c8 06 04 02) */
	trace_puts("-- ADD16 alu128_11 BITFLIP --\n");
	static const uint8_t add_base[16] = {
		0x5eU, 0x43U, 0x18U, 0x95U, 0x96U, 0x67U, 0x12U, 0x44U,
		0x96U, 0xd2U, 0x64U, 0x3fU, 0xc8U, 0x06U, 0x04U, 0x02U
	};
	uint8_t insn[16];
	for (uint32_t b = 4U; b < 96U; b++) {
		for (uint32_t j = 0U; j < 16U; j++) insn[j] = add_base[j];
		insn[b >> 3] ^= (uint8_t)(1U << (b & 7U));
		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		if (run_oracle_bundle(insn, 16U, 0x2U, regs) != 0) continue;
		dump_32_vregs_w(v1, 0);
		if (v1[11] == 0x00110011U) {
			int other = 0;
			for (uint32_t r = 0U; r < 32U; r++) {
				if (r == 9U || r == 11U || r == 12U) continue;
				if (v1[r] != vreg_tag_fmt(r, 1U, 0)) other = 1;
			}
			if (!other) continue;
		}
		trace_puts("  b="); put_u32_inline(b); trace_puts(":");
		for (uint32_t r = 0U; r < 32U; r++) {
			if (r == 9U || r == 12U) continue;
			if (v1[r] != vreg_tag_fmt(r, 1U, 0)) {
				trace_puts(" v"); put_u32_inline(r); trace_puts("="); put_hex(v1[r], 8);
			}
		}
		trace_puts("\n");
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_VA_EPILOGUE_R5C END ===\n");
#elif defined(PROBE_R5B3)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands; (void)g_r5b2_cands;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;

	static const uint8_t mul_v31[16] = {
		0x8eU, 0x80U, 0x00U, 0x2dU, 0x05U, 0x20U, 0x48U, 0x80U,
		0x05U, 0x02U, 0x5bU, 0x7dU, 0x1bU, 0x08U, 0x04U, 0x02U
	};
	uint32_t regs[16], v1[32], v10[32], v50[32];
	uint8_t insn[16];

	trace_puts("=== FLIX_R5B3 START ===\n");
	/* 1. Sweep byte[11] = 0x00..0xff (step through MUL opcode space when byte[12]==0x1b, or byte[11] in 0x40..0xbf) with v22=1000, v24=1000 */
	trace_puts("-- MUL byte[11]=0x00..0xff (v22=1000, v24=1000) --\n");
	for (uint32_t op = 0U; op < 256U; op++) {
		for (uint32_t j = 0U; j < 16U; j++) insn[j] = mul_v31[j];
		insn[11] = (uint8_t)op;
		load_32_vregs_fmt(1U, 0);
		load_custom_v22_v24(1000U, 1000U);
		init_oracle_tcm_slots(regs);
		if (run_oracle_bundle(insn, 16U, 0x2U, regs) != 0) continue;
		dump_32_vregs_w(v1, 0);
		if (v1[22] != 0x03e803e8U || v1[23] != vreg_tag_fmt(23U, 1U, 0)) {
			trace_puts("  op11="); put_hex(op, 2);
			trace_puts(": v22="); put_hex(v1[22], 8);
			if (v1[23] != vreg_tag_fmt(23U, 1U, 0)) { trace_puts(" v23="); put_hex(v1[23], 8); }
			if (v1[27] != vreg_tag_fmt(27U, 1U, 0)) { trace_puts(" v27="); put_hex(v1[27], 8); }
			trace_puts("\n");
		}
	}

	/* 2. Also sweep byte[12] = 0x00..0x3f on mul_v31 with v22=1000, v24=1000 */
	trace_puts("-- MUL byte[12]=0x00..0x3f (v22=1000, v24=1000) --\n");
	for (uint32_t op12 = 0U; op12 < 64U; op12++) {
		for (uint32_t j = 0U; j < 16U; j++) insn[j] = mul_v31[j];
		insn[12] = (uint8_t)op12;
		load_32_vregs_fmt(1U, 0);
		load_custom_v22_v24(1000U, 1000U);
		init_oracle_tcm_slots(regs);
		if (run_oracle_bundle(insn, 16U, 0x2U, regs) != 0) continue;
		dump_32_vregs_w(v1, 0);
		if (v1[22] != 0x03e803e8U) {
			trace_puts("  op12="); put_hex(op12, 2);
			trace_puts(": v22="); put_hex(v1[22], 8);
			if (v1[23] != vreg_tag_fmt(23U, 1U, 0)) { trace_puts(" v23="); put_hex(v1[23], 8); }
			trace_puts("\n");
		}
	}

	/* 3. Scan Q13_18 candidates */
	trace_puts("-- SCAN Q13_18 cands --\n");
	uint32_t n_q = (uint32_t)(sizeof(g_q13_cands) / sizeof(g_q13_cands[0]));
	for (uint32_t ci = 0U; ci < n_q; ci++) {
		const struct oracle_cand *cand = &g_q13_cands[ci];
		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		int rc1 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs); dump_32_vregs_w(v1, 0);
		load_32_vregs_fmt(10U, 0); init_oracle_tcm_slots(regs);
		int rc10 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs); dump_32_vregs_w(v10, 0);
		load_32_vregs_fmt(50U, 0); init_oracle_tcm_slots(regs);
		int rc50 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs); dump_32_vregs_w(v50, 0);
		trace_puts("  "); trace_puts(cand->name); trace_puts(": ");
		if (rc1 || rc10 || rc50) { trace_puts("TRAP\n"); continue; }
		for (uint32_t r = 0U; r < 32U; r++) {
			if (v1[r] != vreg_tag_fmt(r, 1U, 0) || v50[r] != vreg_tag_fmt(r, 50U, 0)) {
				int32_t d10 = (int32_t)(int16_t)(v10[r] & 0xffffU) - (int32_t)(int16_t)(v1[r] & 0xffffU);
				int32_t d50 = (int32_t)(int16_t)(v50[r] & 0xffffU) - (int32_t)(int16_t)(v10[r] & 0xffffU);
				int is_q = (d50 * 9 != d10 * 40) && ((d10 != 0) || (d50 != 0));
				trace_puts(is_q ? " *QUAD* v" : " v"); put_u32_inline(r);
				trace_puts("=("); put_hex(v1[r], 8); trace_puts(","); put_hex(v10[r], 8);
				trace_puts(","); put_hex(v50[r], 8); trace_puts(")");
			}
		}
		trace_puts("\n");
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_R5B3 END ===\n");
#elif defined(PROBE_R5B2)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;

	static uint8_t mul_v31[16] = {
		0x8eU, 0x80U, 0x00U, 0x7dU, 0x05U, 0x20U, 0x48U, 0x80U,
		0x05U, 0x02U, 0x5bU, 0x7dU, 0x1bU, 0x08U, 0x04U, 0x02U
	};
	/* Move Slot 0 dst from v23 -> v31 (flip bits 28 and 30 -> byte[3] ^= 0x50) to expose v23 in Slot 1 */
	mul_v31[3] ^= 0x50U;
	uint32_t regs[16], v1[32], v10[32], v50[32];
	uint8_t insn[16];

	trace_puts("=== FLIX_R5B2 START ===\n");
	/* 1. Large & signed test on mul_v31 (0x7d) and 0x7f (b=89) */
	load_32_vregs_fmt(1U, 0);
	load_custom_v22_v24((uint16_t)(int16_t)-7, 13U);
	init_oracle_tcm_slots(regs);
	(void)run_oracle_bundle(mul_v31, 16U, 0x2U, regs);
	dump_32_vregs_w(v1, 0);
	trace_puts("  NEG(-7*13) 0x7d: v22="); put_hex(v1[22], 8);
	trace_puts(" v23="); put_hex(v1[23], 8); trace_puts("\n");

	load_32_vregs_fmt(1U, 0);
	load_custom_v22_v24(1000U, 1000U);
	init_oracle_tcm_slots(regs);
	(void)run_oracle_bundle(mul_v31, 16U, 0x2U, regs);
	dump_32_vregs_w(v1, 0);
	trace_puts("  BIG(1000*1000) 0x7d: v22="); put_hex(v1[22], 8);
	trace_puts(" v23="); put_hex(v1[23], 8); trace_puts("\n");

	for (uint32_t j = 0U; j < 16U; j++) insn[j] = mul_v31[j];
	insn[89 >> 3] ^= (1U << (89 & 7));
	load_32_vregs_fmt(1U, 0);
	load_custom_v22_v24(1000U, 1000U);
	init_oracle_tcm_slots(regs);
	(void)run_oracle_bundle(insn, 16U, 0x2U, regs);
	dump_32_vregs_w(v1, 0);
	trace_puts("  BIG(1000*1000) 0x7f: v22="); put_hex(v1[22], 8);
	trace_puts(" v23="); put_hex(v1[23], 8); trace_puts("\n");

	/* 2. Targeted bitflips on mul_v31 (missing dst bit0 & MULA candidates): b in 4..7,32..49,84..99 */
	trace_puts("-- TARGETED BITFLIPS mul_v31 --\n");
	for (uint32_t b = 4U; b < 128U; b++) {
		if (!((b <= 7U) || (b >= 32U && b <= 49U) || (b >= 84U && b <= 103U)))
			continue;
		for (uint32_t j = 0U; j < 16U; j++) insn[j] = mul_v31[j];
		insn[b >> 3] ^= (uint8_t)(1U << (b & 7U));
		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		if (run_oracle_bundle(insn, 16U, 0x2U, regs) != 0) continue;
		dump_32_vregs_w(v1, 0);
		if (v1[22] == 0x023f023fU && v1[23] == vreg_tag_fmt(23U, 1U, 0)) continue;
		trace_puts("  b="); put_u32_inline(b); trace_puts(":");
		for (uint32_t r = 0U; r < 32U; r++) {
			if (r == 31U) continue;
			if (v1[r] != vreg_tag_fmt(r, 1U, 0)) {
				trace_puts(" v"); put_u32_inline(r); trace_puts("="); put_hex(v1[r], 8);
			}
		}
		trace_puts("\n");
	}

	/* 3. Top cam_vpu2_0 frequency table scan */
	trace_puts("-- SCAN cam_vpu2_0 top families --\n");
	uint32_t n_cands = (uint32_t)(sizeof(g_r5b2_cands) / sizeof(g_r5b2_cands[0]));
	for (uint32_t ci = 0U; ci < n_cands; ci++) {
		const struct oracle_cand *cand = &g_r5b2_cands[ci];
		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		int rc1 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs); dump_32_vregs_w(v1, 0);
		load_32_vregs_fmt(10U, 0); init_oracle_tcm_slots(regs);
		int rc10 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs); dump_32_vregs_w(v10, 0);
		load_32_vregs_fmt(50U, 0); init_oracle_tcm_slots(regs);
		int rc50 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs); dump_32_vregs_w(v50, 0);
		trace_puts("  "); trace_puts(cand->name); trace_puts(": ");
		if (rc1 || rc10 || rc50) { trace_puts("TRAP\n"); continue; }
		for (uint32_t r = 0U; r < 32U; r++) {
			if (v1[r] != vreg_tag_fmt(r, 1U, 0) || v50[r] != vreg_tag_fmt(r, 50U, 0)) {
				int32_t d10 = (int32_t)(int16_t)(v10[r] & 0xffffU) - (int32_t)(int16_t)(v1[r] & 0xffffU);
				int32_t d50 = (int32_t)(int16_t)(v50[r] & 0xffffU) - (int32_t)(int16_t)(v10[r] & 0xffffU);
				int is_q = (d50 * 9 != d10 * 40) && ((d10 != 0) || (d50 != 0));
				trace_puts(is_q ? " *QUAD* v" : " v"); put_u32_inline(r);
				trace_puts("=("); put_hex(v1[r], 8); trace_puts(","); put_hex(v10[r], 8);
				trace_puts(","); put_hex(v50[r], 8); trace_puts(")");
			}
		}
		trace_puts("\n");
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_R5B2 END ===\n");
#elif defined(PROBE_R5B)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;

	static const uint8_t mul_base[16] = {
		0x8eU, 0x80U, 0x00U, 0x7dU, 0x05U, 0x20U, 0x48U, 0x80U,
		0x05U, 0x02U, 0x5bU, 0x7dU, 0x1bU, 0x08U, 0x04U, 0x02U
	};
	uint32_t regs[16], v1[32], v10[32], v50[32];
	uint8_t insn[16];

	trace_puts("=== FLIX_MUL_BITFLIP_R5B START ===\n");
	trace_puts("-- BITFLIP rsz_8e85 b=4..127 (off=1 vs off=10) --\n");
	for (uint32_t b = 4U; b < 128U; b++) {
		for (uint32_t j = 0U; j < 16U; j++) insn[j] = mul_base[j];
		insn[b >> 3] ^= (uint8_t)(1U << (b & 7U));

		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		int rc1 = run_oracle_bundle(insn, 16U, 0x2U, regs);
		dump_32_vregs_w(v1, 0);

		load_32_vregs_fmt(10U, 0); init_oracle_tcm_slots(regs);
		int rc10 = run_oracle_bundle(insn, 16U, 0x2U, regs);
		dump_32_vregs_w(v10, 0);

		if (rc1 || rc10)
			continue;

		/* Baseline has v22=(023f023f, 04400440) and v23=(04000400, 04000400) */
		if (v1[22] == 0x023f023fU && v10[22] == 0x04400440U &&
		    v1[23] == 0x04000400U && v10[23] == 0x04000400U) {
			/* Check if any OTHER vr changed */
			int other = 0;
			for (uint32_t r = 0U; r < 32U; r++) {
				if (r == 22U || r == 23U) continue;
				if (v1[r] != vreg_tag_fmt(r, 1U, 0) || v10[r] != vreg_tag_fmt(r, 10U, 0))
					other = 1;
			}
			if (!other) continue;
		}

		trace_puts("  b="); put_u32_inline(b); trace_puts(":");
		for (uint32_t r = 0U; r < 32U; r++) {
			if (v1[r] != vreg_tag_fmt(r, 1U, 0) || v10[r] != vreg_tag_fmt(r, 10U, 0)) {
				trace_puts(" v"); put_u32_inline(r);
				trace_puts("=("); put_hex(v1[r], 8);
				trace_puts(","); put_hex(v10[r], 8);
				trace_puts(")");
			}
		}
		trace_puts("\n");
	}

	trace_puts("-- SCAN rsz neighbors + cam_vpu2_0 (off=1,10,50) --\n");
	uint32_t n_cands = (uint32_t)(sizeof(g_r5b_cands) / sizeof(g_r5b_cands[0]));
	for (uint32_t ci = 0U; ci < n_cands; ci++) {
		const struct oracle_cand *cand = &g_r5b_cands[ci];
		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		int rc1 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs_w(v1, 0);
		load_32_vregs_fmt(10U, 0); init_oracle_tcm_slots(regs);
		int rc10 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs_w(v10, 0);
		load_32_vregs_fmt(50U, 0); init_oracle_tcm_slots(regs);
		int rc50 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs_w(v50, 0);

		trace_puts("  "); trace_puts(cand->name); trace_puts(": ");
		if (rc1 || rc10 || rc50) { trace_puts("TRAP\n"); continue; }
		for (uint32_t r = 0U; r < 32U; r++) {
			if (v1[r] != vreg_tag_fmt(r, 1U, 0) || v50[r] != vreg_tag_fmt(r, 50U, 0)) {
				int32_t d10 = (int32_t)(int16_t)(v10[r] & 0xffffU) - (int32_t)(int16_t)(v1[r] & 0xffffU);
				int32_t d50 = (int32_t)(int16_t)(v50[r] & 0xffffU) - (int32_t)(int16_t)(v10[r] & 0xffffU);
				int is_q = (d50 * 9 != d10 * 40) && ((d10 != 0) || (d50 != 0));
				trace_puts(is_q ? " *QUAD* v" : " v"); put_u32_inline(r);
				trace_puts("=("); put_hex(v1[r], 8);
				trace_puts(","); put_hex(v10[r], 8);
				trace_puts(","); put_hex(v50[r], 8);
				trace_puts(")");
			}
		}
		trace_puts("\n");
	}

	set_cpenable(0x0U);
	trace_puts("=== FLIX_MUL_BITFLIP_R5B END ===\n");
#elif defined(PROBE_R5A2)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)load_16_vregs; (void)dump_16_vregs;
	(void)load_32_vregs; (void)dump_32_vregs;
	uint32_t regs[16], v1[32], v10[32], v50[32];
	uint32_t n_cands = (uint32_t)(sizeof(g_r5a2_cands) / sizeof(g_r5a2_cands[0]));

	trace_puts("=== FLIX_MUL_SCAN_R5A2 START ===\n");
	for (uint32_t ci = 0U; ci < n_cands; ci++) {
		const struct oracle_cand *cand = &g_r5a2_cands[ci];
		load_32_vregs_fmt(1U, 0); init_oracle_tcm_slots(regs);
		int rc1 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs_w(v1, 0);

		load_32_vregs_fmt(10U, 0); init_oracle_tcm_slots(regs);
		int rc10 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs_w(v10, 0);

		load_32_vregs_fmt(50U, 0); init_oracle_tcm_slots(regs);
		int rc50 = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs_w(v50, 0);

		trace_puts("  "); trace_puts(cand->name); trace_puts(": ");
		if (rc1 || rc10 || rc50) { trace_puts("TRAP\n"); continue; }
		uint32_t cnt = 0U;
		for (uint32_t r = 0U; r < 32U; r++) {
			if (v1[r] != vreg_tag_fmt(r, 1U, 0) ||
			    v10[r] != vreg_tag_fmt(r, 10U, 0) ||
			    v50[r] != vreg_tag_fmt(r, 50U, 0)) {
				cnt++;
				int32_t d10 = (int32_t)(int16_t)(v10[r] & 0xffffU) - (int32_t)(int16_t)(v1[r] & 0xffffU);
				int32_t d50 = (int32_t)(int16_t)(v50[r] & 0xffffU) - (int32_t)(int16_t)(v10[r] & 0xffffU);
				int is_q = (d50 * 9 != d10 * 40) && ((d10 != 0) || (d50 != 0));
				trace_puts(is_q ? " *QUAD* v" : " v"); put_u32_inline(r);
				trace_puts("=("); put_hex(v1[r], 8);
				trace_puts(","); put_hex(v10[r], 8);
				trace_puts(","); put_hex(v50[r], 8);
				trace_puts(")");
			}
		}
		if (cnt == 0U) trace_puts("(none/va?)");
		trace_puts("\n");
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_MUL_SCAN_R5A2 END ===\n");
#elif defined(PROBE_R5A)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands; (void)g_r4e_cands;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;
	uint32_t regs[16], vr_w0[32], vr_w1[32];
	uint8_t chain_buf[128];
	static const uint32_t offs[3] = { 1U, 10U, 50U };
	uint32_t n_chains = (uint32_t)(sizeof(g_r5a_chains) / sizeof(g_r5a_chains[0]));

	trace_puts("=== FLIX_VMAC_R5A START ===\n");
	for (int is_i8 = 0; is_i8 <= 1; is_i8++) {
		trace_puts(is_i8 ? "-- MODE I8 --\n" : "-- MODE I16 --\n");
		for (uint32_t ci = 0U; ci < n_chains; ci++) {
			const struct r5a_chain *ch = &g_r5a_chains[ci];
			uint32_t blen = (uint32_t)ch->n_insns * 16U;
			for (uint32_t k = 0U; k < ch->n_insns; k++)
				for (uint32_t j = 0U; j < 16U; j++)
					chain_buf[k * 16U + j] = ch->insns[k][j];

			for (uint32_t oi = 0U; oi < 3U; oi++) {
				uint32_t off = offs[oi];
				load_32_vregs_fmt(off, is_i8);
				init_oracle_tcm_slots(regs);
				int rc = run_oracle_bundle(chain_buf, blen, 0x2U, regs);
				dump_32_vregs_w(vr_w0, vr_w1);

				trace_puts("  "); trace_puts(ch->name);
				trace_puts(" o="); put_u32_inline(off); trace_puts(": ");
				if (rc != 0) {
					trace_puts("TRAP C="); put_hex(apu_probe_cause, 2); trace_puts("\n");
					continue;
				}
				uint32_t chg = 0U;
				for (uint32_t r = 0U; r < 32U; r++) {
					uint32_t exp = vreg_tag_fmt(r, off, is_i8);
					if (vr_w0[r] != exp || vr_w1[r] != exp) {
						chg++;
						trace_puts(" v"); put_u32_inline(r);
						trace_puts("="); put_hex(vr_w0[r], 8);
						if (vr_w1[r] != vr_w0[r]) {
							trace_puts("/"); put_hex(vr_w1[r], 8);
						}
					}
				}
				if (chg == 0U)
					trace_puts("(none)");
				trace_puts("\n");
			}
		}
	}
	set_cpenable(0x0U);
	trace_puts("=== FLIX_VMAC_R5A END ===\n");
#elif defined(PROBE_R4E)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)load_16_vregs; (void)dump_16_vregs;
	uint32_t regs[16], before[16], vr_out[32];
	trace_puts("=== FLIX_ALU32_R4E START ===\n");
	load_32_vregs(1U);
	dump_32_vregs(vr_out);
	uint32_t ok32 = 0U;
	for (uint32_t r = 0U; r < 32U; r++)
		if (vr_out[r] == vreg_tag_off(r, 1U)) ok32++;
	trace_puts("  VREG_0_31_INDEP="); put_u32_inline(ok32); trace_puts("/32\n");

	uint32_t n_cands = (uint32_t)(sizeof(g_r4e_cands) / sizeof(g_r4e_cands[0]));
	for (uint32_t ci = 0U; ci < n_cands; ci++) {
		const struct oracle_cand *cand = &g_r4e_cands[ci];
		load_32_vregs(1U);
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 16U; s++) before[s] = regs[s];
		int rc = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs(vr_out);
		trace_puts("  "); trace_puts(cand->name); trace_puts(": ");
		if (rc != 0) { trace_puts("TRAP\n"); continue; }
		trace_puts("OK");
		for (uint32_t r = 0U; r < 32U; r++) {
			if (vr_out[r] != vreg_tag_off(r, 1U)) {
				trace_puts(" v"); put_u32_inline(r);
				trace_puts("="); put_hex(vr_out[r], 8);
			}
		}
		for (uint32_t r = 0U; r < 15U; r++) {
			if (regs[r] != before[r]) {
				trace_puts(" a"); put_u32_inline(r); trace_puts("*");
			}
		}
		trace_puts("\n");
	}

	/* Run alu128_11, alu128_12, alu128_16, cvt_c95 with offset=100 (vr[r]=100+r) */
	trace_puts("-- OFFSET=100 CHECK --\n");
	static const uint32_t probe_idxs[4] = { 2U, 16U, 17U, 19U }; /* cvt_c95, alu128_11, alu128_12, alu128_16 */
	for (uint32_t pi = 0U; pi < 4U; pi++) {
		const struct oracle_cand *cand = &g_r4e_cands[probe_idxs[pi]];
		load_32_vregs(100U);
		init_oracle_tcm_slots(regs);
		int rc = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_32_vregs(vr_out);
		trace_puts("  "); trace_puts(cand->name); trace_puts("_100: ");
		if (rc == 0) {
			for (uint32_t r = 0U; r < 32U; r++) {
				if (vr_out[r] != vreg_tag_off(r, 100U)) {
					trace_puts(" v"); put_u32_inline(r);
					trace_puts("="); put_hex(vr_out[r], 8);
				}
			}
		}
		trace_puts("\n");
	}

	set_cpenable(0x0U);
	trace_puts("=== FLIX_ALU32_R4E END ===\n");
#elif defined(PROBE_R4D)
	(void)summarize_exec;
	(void)bytes_to_u64;
	(void)g_vec_cands;
	uint32_t regs[16], before[16], vr_out[16];
	uint8_t stub[16];

	trace_puts("=== FLIX_ALU_SANDWICH_R4D START ===\n");
	/* 1. Check independence of vr0..vr15 and vr16 vs vr0 */
	load_16_vregs();
	dump_16_vregs(vr_out);
	uint32_t ind_ok = 0U;
	for (uint32_t r = 0U; r < 16U; r++)
		if (vr_out[r] == vreg_tag(r)) ind_ok++;
	trace_puts("  VREG_0_15_INDEP="); put_u32_inline(ind_ok); trace_puts("/16");

	/* Test whether vr16 aliases vr0 */
	init_oracle_tcm_slots(regs);
	volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);
	for (uint32_t w = 0U; w < 16U; w++) p3[w] = 0x55551616U;
	u64_to_bytes(insn_vld64_ip(16U, 3U), stub);
	(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
	dump_16_vregs(vr_out);
	trace_puts(" VR16->VR0_VAL="); put_hex(vr_out[0], 8); trace_puts("\n");

	/* 2. Run R4d ALU/MAC sandwich on all candidates */
	uint32_t n_cands = (uint32_t)(sizeof(g_r4d_cands) / sizeof(g_r4d_cands[0]));
	for (uint32_t ci = 0U; ci < n_cands; ci++) {
		const struct oracle_cand *cand = &g_r4d_cands[ci];
		load_16_vregs();
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 16U; s++) before[s] = regs[s];
		int rc = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		dump_16_vregs(vr_out);

		trace_puts("  "); trace_puts(cand->name); trace_puts(": ");
		if (rc != 0) {
			trace_puts("TRAP C="); put_hex(apu_probe_cause, 2); trace_puts("\n");
			continue;
		}
		trace_puts("OK");
		for (uint32_t r = 0U; r < 16U; r++) {
			if (vr_out[r] != vreg_tag(r)) {
				trace_puts(" v"); put_u32_inline(r);
				trace_puts("="); put_hex(vr_out[r], 8);
			}
		}
		for (uint32_t r = 0U; r < 15U; r++) {
			if (regs[r] != before[r]) {
				int32_t d = (int32_t)(regs[r] - before[r]);
				trace_puts(" a"); put_u32_inline(r);
				if (d >= -256 && d <= 256) {
					trace_puts(d >= 0 ? "+" : "-");
					put_u32_inline((uint32_t)(d >= 0 ? d : -d));
				} else {
					trace_puts("="); put_hex(regs[r], 8);
				}
			}
		}
		trace_puts("\n");
	}

	set_cpenable(0x0U);
	trace_puts("=== FLIX_ALU_SANDWICH_R4D END ===\n");
#elif defined(PROBE_R4C)
	(void)summarize_exec;
	const uint64_t vld = bytes_to_u64(g_vec_cands[0].bytes); /* mc_740: 4f 03 81 05 80 09 5a 00 */
	const uint64_t vst = bytes_to_u64(g_vec_cands[1].bytes); /* mc_748: 4f 52 81 05 81 09 5a 00 */
	uint8_t stub[24];
	uint32_t regs[16], before[16];

	trace_puts("=== FLIX_BITFLIP_R4C START ===\n");
	trace_puts("-- VLD_BITS (pre-load v_base=A4, then VLD_mut(a3=B0+iter), then VST_clean(a2)) --\n");
	for (uint32_t b = 5U; b < 64U; b++) {
		/* Clean v_base load from slot 4 (regs[3] points to slot 4 first!) */
		init_oracle_tcm_slots(regs);
		volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);
		volatile uint32_t *p4 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 4U * 0x100U);
		uint32_t tag3 = 0xB0000000U | (b << 16);
		uint32_t tag4 = 0xF4000000U | (b << 16);
		for (uint32_t w = 0U; w < 16U; w++) {
			p3[w] = tag3 | w;
			p4[w] = tag4 | w;
		}
		/* Stub1: run VLD_clean on a3=slot4 */
		regs[3] = (uint32_t)(uintptr_t)p4;
		u64_to_bytes(vld, stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);

		/* Stub2: run VLD_mut(a3=slot3) + VST_clean(a2=slot2) */
		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p3[w] = tag3 | w; p4[w] = tag4 | w; }
		for (uint32_t s = 0U; s < 16U; s++) before[s] = regs[s];
		u64_to_bytes(vld ^ (1ULL << b), stub);
		u64_to_bytes(vst, stub + 8);
		int rc = run_oracle_bundle(stub, 16U, 0x2U, regs);
		volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
		uint32_t m_new = 0U, m_pre = 0U;
		for (uint32_t w = 0U; w < 16U; w++) {
			if (p2[w] == (tag3 | w)) m_new++;
			if (p2[w] == (tag4 | w)) m_pre++;
		}
		if (rc != 0) {
			/* ignore pure opcode traps unless interesting */
		} else if (!(m_new == 16U && regs[2] == before[2] + 64U && regs[3] == before[3] + 64U)) {
			trace_puts("  VLD b="); put_u32_inline(b);
			trace_puts(": m3="); put_u32_inline(m_new);
			trace_puts(" m4="); put_u32_inline(m_pre);
			trace_puts(" w0="); put_hex(p2[0], 8);
			for (uint32_t r = 0U; r < 15U; r++) {
				if (regs[r] != before[r]) {
					int32_t d = (int32_t)(regs[r] - before[r]);
					trace_puts(" a"); put_u32_inline(r);
					if (d >= -512 && d <= 512) {
						trace_puts(d >= 0 ? "+" : "-");
						put_u32_inline((uint32_t)(d >= 0 ? d : -d));
					} else { trace_puts("*"); }
				}
			}
			trace_puts("\n");
		}
	}

	trace_puts("-- BOTH_VREG_TEST (unique tag3 per b, check BOTH flip restores m3==16) --\n");
	for (uint32_t b = 5U; b < 64U; b++) {
		init_oracle_tcm_slots(regs);
		volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);
		volatile uint32_t *p4 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 4U * 0x100U);
		uint32_t tag3 = 0xC3000000U | (b << 16);
		uint32_t tag4 = 0xD4000000U | (b << 16);
		for (uint32_t w = 0U; w < 16U; w++) { p3[w] = tag3 | w; p4[w] = tag4 | w; }
		/* Set v_base to tag4 first */
		regs[3] = (uint32_t)(uintptr_t)p4;
		u64_to_bytes(vld, stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);

		/* Run (VLD ^ b, VST ^ b) on slot 3 -> slot 2 */
		init_oracle_tcm_slots(regs);
		for (uint32_t w = 0U; w < 16U; w++) { p3[w] = tag3 | w; p4[w] = tag4 | w; }
		for (uint32_t s = 0U; s < 16U; s++) before[s] = regs[s];
		u64_to_bytes(vld ^ (1ULL << b), stub);
		u64_to_bytes(vst ^ (1ULL << b), stub + 8);
		int rc = run_oracle_bundle(stub, 16U, 0x2U, regs);
		volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
		uint32_t m_new = 0U;
		for (uint32_t w = 0U; w < 16U; w++)
			if (p2[w] == (tag3 | w)) m_new++;
		if (rc == 0 && m_new == 16U) {
			trace_puts("  BOTH_EXACT b="); put_u32_inline(b);
			trace_puts(" da2="); put_u32_inline((uint32_t)(regs[2] - before[2]));
			trace_puts(" da3="); put_u32_inline((uint32_t)(regs[3] - before[3]));
			trace_puts("\n");
		}
	}

	set_cpenable(0x0U);
	trace_puts("=== FLIX_BITFLIP_R4C END ===\n");
#elif defined(PROBE_R4B)
	const uint64_t vld = bytes_to_u64(g_vec_cands[0].bytes); /* mc_740: 4f 03 81 05 80 09 5a 00 */
	const uint64_t vst = bytes_to_u64(g_vec_cands[1].bytes); /* mc_748: 4f 52 81 05 81 09 5a 00 */

	trace_puts("=== FLIX_BITFLIP_R4B START ===\n");
	/* Verify VLD+VST proof (both slot 3->2 and mca_680+mca_688 aligned) */
	summarize_exec(vld, vst, "BASE_MC", 0U, 1);
	const uint64_t vld_al = bytes_to_u64(g_vec_cands[8].bytes); /* mca_680: 4f 13 81 05 81 f9 59 00 */
	const uint64_t vst_al = bytes_to_u64(g_vec_cands[9].bytes); /* mca_688: 4f 12 81 05 82 fb 59 00 */
	summarize_exec(vld_al, vst_al, "BASE_AL", 0U, 1);

	/* Test dual-run: first copy slot 3->2, then with custom slot 7->6 using byte flips */
	trace_puts("-- SWEEP VLD bits 5..63 --\n");
	for (uint32_t b = 5U; b < 64U; b++)
		summarize_exec(vld ^ (1ULL << b), vst, "VLD", b, 1);

	trace_puts("-- SWEEP VST bits 5..63 --\n");
	for (uint32_t b = 5U; b < 64U; b++)
		summarize_exec(vld, vst ^ (1ULL << b), "VST", b, 1);

	trace_puts("-- SWEEP BOTH bits 5..63 --\n");
	for (uint32_t b = 5U; b < 64U; b++) {
		uint64_t m = 1ULL << b;
		/* Only print cases where m23 == 16 (matched vReg change!) */
		uint8_t stub[16];
		uint32_t regs[16], before[16];
		u64_to_bytes(vld ^ m, stub);
		u64_to_bytes(vst ^ m, stub + 8);
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 16U; s++) before[s] = regs[s];
		if (run_oracle_bundle(stub, 16U, 0x2U, regs) == 0) {
			volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
			uint32_t m23 = 0U;
			for (uint32_t w = 0U; w < 16U; w++)
				if (p2[w] == expected_slot_word(3U, w)) m23++;
			if (m23 == 16U && regs[2] == before[2] + 64U && regs[3] == before[3] + 64U) {
				trace_puts("  BOTH_PASS b="); put_u32_inline(b); trace_puts("\n");
			}
		}
	}

	set_cpenable(0x0U);
	trace_puts("=== FLIX_BITFLIP_R4B END ===\n");
#elif defined(PROBE_FLIX_R3)
	trace_puts("=== FLIX_VECTOR_ORACLE_R3 START ===\n");
	uint32_t regs[16];
	uint32_t n_cands = (uint32_t)(sizeof(g_vec_cands) / sizeof(g_vec_cands[0]));

	for (uint32_t ci = 0U; ci < n_cands; ci++) {
		const struct oracle_cand *cand = &g_vec_cands[ci];
		uint32_t before[16];
		init_oracle_tcm_slots(regs);
		for (uint32_t s = 0U; s < 16U; s++)
			before[s] = regs[s];

		int rc = run_oracle_bundle(cand->bytes, cand->len, 0x2U, regs);
		trace_puts("  "); put_u32_inline(ci); trace_puts(" "); trace_puts(cand->name); trace_puts(": ");
		if (rc == 0) {
			trace_puts("OK");
			for (uint32_t r = 0U; r < 15U; r++) {
				if (regs[r] != before[r]) {
					int32_t diff = (int32_t)(regs[r] - before[r]);
					trace_puts(" a"); put_u32_inline(r);
					if (diff >= -256 && diff <= 256) {
						trace_puts(diff >= 0 ? "+" : "-");
						put_u32_inline((uint32_t)(diff >= 0 ? diff : -diff));
					} else {
						trace_puts("="); put_hex(regs[r], 8);
					}
				}
			}
			for (uint32_t s = 0U; s < 16U; s++) {
				volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + s * 0x100U);
				int first_w = -1, last_w = -1;
				for (uint32_t w = 0U; w < 64U; w++) {
					if (p[w] != expected_slot_word(s, w)) {
						if (first_w < 0)
							first_w = (int)w;
						last_w = (int)w;
					}
				}
				if (first_w >= 0) {
					trace_puts(" WR["); put_u32_inline(s);
					trace_puts(" w"); put_u32_inline((uint32_t)first_w);
					trace_puts(".."); put_u32_inline((uint32_t)last_w);
					trace_puts("]="); put_hex(p[first_w], 8);
					if (last_w != first_w) {
						trace_puts(".."); put_hex(p[last_w], 8);
					}
				}
			}
			trace_puts("\n");
		} else {
			trace_puts("TRAP C="); put_hex(apu_probe_cause, 2); trace_puts("\n");
		}
	}

	set_cpenable(0x0U);
	trace_puts("=== FLIX_VECTOR_ORACLE_R3 END ===\n");
#elif defined(PROBE_R5G)
	(void)summarize_exec; (void)bytes_to_u64; (void)g_vec_cands; (void)g_r4d_cands;
	(void)g_r4e_cands; (void)g_r5a_chains; (void)g_r5a2_cands; (void)g_r5b_cands;
	(void)g_r5b2_cands; (void)g_q13_cands; (void)g_r5c_chains; (void)load_custom_v22_v24;
	(void)load_16_vregs; (void)dump_16_vregs; (void)load_32_vregs; (void)dump_32_vregs;
	(void)load_32_vregs_fmt; (void)dump_32_vregs_w; (void)run_va_test;

	static const uint8_t mulpa_neg[16] = { 0x9e,0x75,0x68,0x50,0x0b,0x01,0x49,0x09,0x07,0xa5,0xc0,0xbf,0xe0,0x8c,0x01,0x02 };
	static const uint8_t b6c_base[8]   = { 0xcf,0xf1,0xe4,0x37,0x7d,0xae,0x83,0x00 };
	uint8_t stub[64], buf[16];
	uint32_t regs[16];
	volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 2U * 0x100U);
	volatile uint32_t *p3 = (volatile uint32_t *)(uintptr_t)(ORACLE_TCM_SLOTS_BASE + 3U * 0x100U);

	/* Put +1000^2+1000^2 = +2,000,000 (0x001e8480) in lanes 0..15, and -2,000,000 (0xffe17b80) in lanes 16..31! */
	/* Make vr18 = +1000 (0..15), -1000 (16..31); vr20 = +1000 (0..31); MULPA.ZERO with A1=18,B1=20,A2=18,B2=20 */
	fill_const_32_vregs(0U);
	init_oracle_tcm_slots(regs);
	for (uint32_t w = 0U; w < 8U; w++)  { p2[w] = 0x03e803e8U; p3[w] = 0x03e803e8U; }
	for (uint32_t w = 8U; w < 16U; w++) { p2[w] = 0xfc18fc18U; p3[w] = 0x03e803e8U; }
	u64_to_bytes(insn_vld64_ip(18U, 2U), stub);
	u64_to_bytes(insn_vld64_ip(20U, 3U), stub + 8U);
	(void)run_oracle_bundle(stub, 16U, 0x2U, regs);
	for (uint32_t j = 0U; j < 16U; j++) buf[j] = mulpa_neg[j];
	buf[56 >> 3] ^= (1U << (56 & 7)); buf[57 >> 3] ^= (1U << (57 & 7)); /* B1: 18->20 */
	buf[71 >> 3] ^= (1U << (71 & 7)); buf[72 >> 3] ^= (1U << (72 & 7)); /* A2: 20->18 */
	(void)run_oracle_bundle(buf, 16U, 0x2U, regs);

	trace_puts("=== MOVVRW_L_DECODE (±2M = 0x001e8480 / 0xffe17b80) ===\n");
	for (uint32_t m = 0U; m < 16U; m++) {
		for (uint32_t j = 0U; j < 8U; j++) buf[j] = b6c_base[j];
		buf[2] = (uint8_t)((buf[2] & 0x3fU) | ((m & 3U) << 6));
		buf[3] = (uint8_t)((buf[3] & 0xfcU) | ((m >> 2) & 3U));
		fill_const_32_vregs(0U);
		int rc = run_oracle_bundle(buf, 8U, 0x2U, regs);
		init_oracle_tcm_slots(regs);
		u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
		trace_puts("  m="); put_u32_inline(m); trace_puts(" rc="); put_u32_inline((uint32_t)rc);
		trace_puts(" w0="); put_hex(p2[0], 8); trace_puts(" w1="); put_hex(p2[1], 8);
		trace_puts(" w8="); put_hex(p2[8], 8); trace_puts(" w15="); put_hex(p2[15], 8); trace_puts("\n");
	}
	/* Also flip single bits of b6c with m=2 to check saturation/other fields */
	trace_puts("  flips on m=2:\n");
	for (uint32_t b = 5U; b < 64U; b++) {
		if ((b >= 28U && b <= 31U) || b == 34U) continue;
		for (uint32_t j = 0U; j < 8U; j++) buf[j] = b6c_base[j];
		buf[2] = (uint8_t)((buf[2] & 0x3fU) | (2U << 6));
		buf[3] = (uint8_t)(buf[3] & 0xfcU);
		buf[b >> 3] ^= (1U << (b & 7U));
		fill_const_32_vregs(0U);
		int rc = run_oracle_bundle(buf, 8U, 0x2U, regs);
		if (rc != 0) continue;
		init_oracle_tcm_slots(regs);
		u64_to_bytes(insn_vst64_ip(19U, 2U), stub);
		(void)run_oracle_bundle(stub, 8U, 0x2U, regs);
		if (p2[0] != 0x00007fffU && p2[0] != 0U) {
			trace_puts("    b"); put_u32_inline(b);
			trace_puts(" w0="); put_hex(p2[0], 8); trace_puts(" w1="); put_hex(p2[1], 8);
			trace_puts(" w8="); put_hex(p2[8], 8); trace_puts("\n");
		}
	}
#else
	(void)g_vec_cands;
	(void)init_oracle_tcm_slots;
	(void)run_oracle_bundle;
	(void)summarize_exec;
	(void)bytes_to_u64;
	(void)g_r4d_cands;
	(void)g_r4e_cands;
	(void)g_r5a_chains;
	(void)g_r5a2_cands;
	(void)g_r5b_cands;
	(void)g_r5b2_cands;
	(void)g_q13_cands;
	(void)g_r5c_chains;
	(void)load_custom_v22_v24;
	(void)load_16_vregs;
	(void)dump_16_vregs;
	(void)load_32_vregs;
	(void)dump_32_vregs;
	(void)load_32_vregs_fmt;
	(void)dump_32_vregs_w;
	(void)u64_to_bytes;
	(void)insn_vld64_ip;
	(void)insn_vst64_ip;
	(void)fill_const_32_vregs;
	(void)run_va_test;
#endif
}

#ifdef PROBE_R5G
extern void tcm_gemm_2x2_pair_asm(const int16_t *a0, const int16_t *a1,
				  const int16_t *B_tcm, uint32_t bk,
				  int32_t *cr0, int32_t *cr1, uint32_t bn_pairs);

extern void probe_vec_gemm_4x32(const int16_t *A, const int16_t *B_k32,
				int32_t *C, uint32_t k_pairs);

__asm__ (
"	.section .text\n"
"	.align 4\n"
"	.global probe_vec_gemm_4x32\n"
"	.type probe_vec_gemm_4x32, @function\n"
"probe_vec_gemm_4x32:\n"
"	addi	a1, a1, -16\n"
"	s32i	a12, a1, 0\n"
"	s32i	a13, a1, 4\n"
"	s32i	a14, a1, 8\n"
"	s32i	a15, a1, 12\n"
"	slli	a15, a5, 2\n"		/* row stride in bytes = 4 * k_pairs = 2 * K */
"	mov	a6, a2\n"		/* row 0 */
"	add	a7, a6, a15\n"		/* row 1 */
"	add	a8, a7, a15\n"		/* row 2 */
"	add	a9, a8, a15\n"		/* row 3 */
"	/* Peel k=0,1 with MULPA.ZERO */\n"
"	.byte 0x4f,0x03,0x81,0x05,0x80,0x09,0x5a,0x00\n" /* VLD64.IP vr0, a3 */
"	.byte 0x4f,0x03,0x83,0x05,0x80,0x09,0x5a,0x00\n" /* VLD64.IP vr1, a3 */
"	l16si	a10, a6, 0\n"
"	l16si	a11, a6, 2\n"
"	addi	a6, a6, 4\n"
"	l16si	a12, a7, 0\n"
"	l16si	a13, a7, 2\n"
"	addi	a7, a7, 4\n"
"	l16si	a14, a8, 0\n"
"	l16si	a15, a8, 2\n"
"	addi	a8, a8, 4\n"
"	.byte 0xcf,0xf1,0xa4,0x2e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr2, a10 */
"	.byte 0xcf,0xf1,0xe4,0x3e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr3, a11 */
"	.byte 0xcf,0xf1,0x24,0x4f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr4, a12 */
"	.byte 0xcf,0xf1,0x64,0x5f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr5, a13 */
"	.byte 0xcf,0xf1,0xa4,0x6f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr6, a14 */
"	.byte 0xcf,0xf1,0xe4,0x7f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr7, a15 */
"	l16si	a10, a9, 0\n"
"	l16si	a11, a9, 2\n"
"	addi	a9, a9, 4\n"
"	.byte 0xcf,0xf1,0xa4,0x8e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr8, a10 */
"	.byte 0xcf,0xf1,0xe4,0x9e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr9, a11 */
"	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x08,0x00,0xc7,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ZERO va0 */
"	.byte 0x9e,0x75,0x68,0x50,0x0b,0x81,0x10,0x00,0x47,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ZERO va1 */
"	.byte 0x9e,0x75,0x68,0x50,0x0b,0x01,0x19,0x00,0xc7,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ZERO va2 */
"	.byte 0x9e,0x75,0x68,0x50,0x0b,0x81,0x21,0x00,0x47,0x0a,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ZERO va3 */
"	addi	a5, a5, -1\n"
"	beqz	a5, .Lr5g_store\n"
".Lr5g_loop:\n"
"	.byte 0x4f,0x03,0x81,0x05,0x80,0x09,0x5a,0x00\n" /* VLD64.IP vr0, a3 */
"	.byte 0x4f,0x03,0x83,0x05,0x80,0x09,0x5a,0x00\n" /* VLD64.IP vr1, a3 */
"	l16si	a10, a6, 0\n"
"	l16si	a11, a6, 2\n"
"	addi	a6, a6, 4\n"
"	l16si	a12, a7, 0\n"
"	l16si	a13, a7, 2\n"
"	addi	a7, a7, 4\n"
"	l16si	a14, a8, 0\n"
"	l16si	a15, a8, 2\n"
"	addi	a8, a8, 4\n"
"	.byte 0xcf,0xf1,0xa4,0x2e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr2, a10 */
"	.byte 0xcf,0xf1,0xe4,0x3e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr3, a11 */
"	.byte 0xcf,0xf1,0x24,0x4f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr4, a12 */
"	.byte 0xcf,0xf1,0x64,0x5f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr5, a13 */
"	.byte 0xcf,0xf1,0xa4,0x6f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr6, a14 */
"	.byte 0xcf,0xf1,0xe4,0x7f,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr7, a15 */
"	l16si	a10, a9, 0\n"
"	l16si	a11, a9, 2\n"
"	addi	a9, a9, 4\n"
"	.byte 0xcf,0xf1,0xa4,0x8e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr8, a10 */
"	.byte 0xcf,0xf1,0xe4,0x9e,0x79,0x8e,0x83,0x00\n" /* VBRD16 vr9, a11 */
"	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x08,0x00,0xc7,0x08,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ACC va0 */
"	.byte 0x8e,0x75,0x68,0x50,0x0b,0x81,0x10,0x00,0x47,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ACC va1 */
"	.byte 0x8e,0x75,0x68,0x50,0x0b,0x01,0x19,0x00,0xc7,0x09,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ACC va2 */
"	.byte 0x8e,0x75,0x68,0x50,0x0b,0x81,0x21,0x00,0x47,0x0a,0xc0,0xbf,0xe0,0x8c,0x01,0x02\n" /* MULPA.ACC va3 */
"	addi	a5, a5, -1\n"
"	bnez	a5, .Lr5g_loop\n"
".Lr5g_store:\n"
"	.byte 0x8f,0xf1,0x64,0xa5,0x79,0xae,0x83,0x00\n" /* MOVVRW.L vr10, va0 (m=5) */
"	.byte 0x8f,0xf1,0xe4,0xb5,0x79,0xae,0x83,0x00\n" /* MOVVRW.H vr11, va0 (m=7) */
"	.byte 0xaf,0xf1,0x64,0xc5,0x79,0xae,0x83,0x00\n" /* MOVVRW.L vr12, va1 (m=5) */
"	.byte 0xaf,0xf1,0xe4,0xd5,0x79,0xae,0x83,0x00\n" /* MOVVRW.H vr13, va1 (m=7) */
"	.byte 0xcf,0xf1,0x64,0xe5,0x79,0xae,0x83,0x00\n" /* MOVVRW.L vr14, va2 (m=5) */
"	.byte 0xcf,0xf1,0xe4,0xf5,0x79,0xae,0x83,0x00\n" /* MOVVRW.H vr15, va2 (m=7) */
"	.byte 0xef,0xf1,0x64,0x05,0x7d,0xae,0x83,0x00\n" /* MOVVRW.L vr16, va3 (m=5) */
"	.byte 0xef,0xf1,0xe4,0x15,0x7d,0xae,0x83,0x00\n" /* MOVVRW.H vr17, va3 (m=7) */
"	.byte 0x4f,0x54,0x95,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr10, a4 */
"	.byte 0x4f,0x54,0x97,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr11, a4 */
"	.byte 0x4f,0x54,0x99,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr12, a4 */
"	.byte 0x4f,0x54,0x9b,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr13, a4 */
"	.byte 0x4f,0x54,0x9d,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr14, a4 */
"	.byte 0x4f,0x54,0x9f,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr15, a4 */
"	.byte 0x4f,0x54,0xa1,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr16, a4 */
"	.byte 0x4f,0x54,0xa3,0x05,0x81,0x09,0x5a,0x00\n" /* VST64.IP vr17, a4 */
"	l32i	a12, a1, 0\n"
"	l32i	a13, a1, 4\n"
"	l32i	a14, a1, 8\n"
"	l32i	a15, a1, 12\n"
"	addi	a1, a1, 16\n"
"	ret\n"
"	.size probe_vec_gemm_4x32, . - probe_vec_gemm_4x32\n"
);
#endif

#define IDMA_DESC_TCM	0x7ff1e000U
#define IDMA_DATA_TCM	0x7ff20040U

static void run_idma_transfer(uint32_t desc_ctrl, int do_reset_init,
			      uint32_t src, uint32_t dst, uint32_t bpr, uint32_t spitch, uint32_t dpitch, uint32_t rows,
			      uint32_t *out_rem, uint32_t *out_status, uint32_t *out_cyc)
{
	volatile struct idma_desc_2d *d = (volatile struct idma_desc_2d *)(uintptr_t)IDMA_DESC_TCM;
	d->control = desc_ctrl;
	d->src = src;
	d->dst = dst;
	d->bytes_per_row = bpr;
	d->src_pitch = spitch;
	d->dst_pitch = dpitch;
	d->row_count = rows;
	d->reserved = 0U;
	__asm__ __volatile__("memw" ::: "memory");

	uint32_t t0 = ccount_now();
	if (do_reset_init) {
		wer_raw(0x110014U, 0x2U);
		wer_raw(0x110014U, 0x0U);
		wer_raw(0x110000U, 0x000000c8U);
	}
	wer_raw(0x110008U, IDMA_DESC_TCM);
	wer_raw(0x110010U, 1U);
	wer_raw(0x110014U, 1U);

	uint32_t rem = 0U, st = 0U;
	for (uint32_t spin = 0U; spin < 200000U; spin++) {
		rem = rer_raw(0x11000cU);
		st = rer_raw(0x110040U);
		uint32_t s3 = st & 0x7U;
		if (rem == 0U && (s3 == 0U || s3 == 3U))
			break;
		if ((st & 0xffff0000U) != 0U)
			break;
	}
	uint32_t dt = ccount_now() - t0;

	*out_rem = rem;
	*out_status = st;
	*out_cyc = dt;
}

static uint32_t check_1d_case(uint32_t len, uint32_t src_off, uint32_t dst_off, int t_to_d, int do_reset_init)
{
	volatile uint8_t *dram_base = (volatile uint8_t *)(idma_dram_bytes + 64U);
	volatile uint8_t *tcm_base = (volatile uint8_t *)(uintptr_t)IDMA_DATA_TCM;
	volatile uint8_t *sbuf = t_to_d ? (tcm_base + src_off) : (dram_base + src_off);
	volatile uint8_t *dbuf_base = t_to_d ? dram_base : tcm_base;
	volatile uint8_t *dbuf_pre = (volatile uint8_t *)((uintptr_t)(t_to_d ? dram_base : tcm_base) + dst_off - 4U);
	volatile uint8_t *dbuf = dbuf_base + dst_off;
	uint32_t clear_n = len + 32U;

	for (uint32_t i = 0U; i < clear_n; i++)
		sbuf[i] = 0xAAU;
	for (uint32_t k = 0U; k < len + 8U; k++)
		dbuf_pre[k] = 0xCCU;
	for (uint32_t i = 0U; i < len; i++)
		sbuf[i] = (uint8_t)((i * 37U + 13U + src_off + dst_off) & 0xffU);
	__asm__ __volatile__("memw" ::: "memory");

	uint32_t rem = 0U, st = 0U, cyc = 0U;
	run_idma_transfer(0x00000003U, do_reset_init,
			  (uint32_t)(uintptr_t)sbuf, (uint32_t)(uintptr_t)dbuf,
			  len, len, len, 1U, &rem, &st, &cyc);

	uint32_t ok = 0U, canary_bad = 0U;
	for (uint32_t i = 0U; i < len; i++) {
		if (dbuf[i] == sbuf[i])
			ok++;
	}
	for (uint32_t k = 0U; k < 4U; k++) {
		if (dbuf_pre[k] != 0xCCU)
			canary_bad++;
	}
	for (uint32_t k = len + 4U; k < len + 8U; k++) {
		if (dbuf_pre[k] != 0xCCU)
			canary_bad++;
	}
	if (ok != len || canary_bad != 0U || (st & 0xffff0000U) != 0U || rem != 0U || len >= 4096U) {
		trace_puts("  1D "); trace_puts(t_to_d ? "T->D " : "D->T ");
		trace_puts("len="); put_u32_inline(len);
		trace_puts(" so="); put_u32_inline(src_off);
		trace_puts(" do="); put_u32_inline(dst_off);
		trace_puts(" ok="); put_u32_inline(ok); trace_puts("/"); put_u32_inline(len);
		trace_puts(" can_bad="); put_u32_inline(canary_bad);
		trace_puts(" cyc="); put_u32_inline(cyc);
		trace_puts(" st="); put_hex(st, 8); trace_puts("\n");
	}
	return (ok == len && canary_bad == 0U && (st & 0xffff0000U) == 0U && rem == 0U) ? 1U : 0U;
}

void flix_probe_post_mpu(void)
{
#ifdef PROBE_IDMA_A1
	trace_puts("=== IDMA_EDGE_A1 START ===\n");
	static const uint32_t lens[] = { 1U, 3U, 9U, 27U, 32U, 33U, 63U, 64U, 65U, 96U, 100U, 4096U, 65536U };
	uint32_t pass_1d = 0U, tot_1d = 0U;

	for (uint32_t li = 0U; li < (uint32_t)(sizeof(lens) / sizeof(lens[0])); li++) {
		pass_1d += check_1d_case(lens[li], 0U, 0U, 0, 1); tot_1d++;
		pass_1d += check_1d_case(lens[li], 0U, 0U, 1, 1); tot_1d++;
	}

	static const uint32_t offs[6][2] = { {0U,0U}, {1U,0U}, {0U,1U}, {1U,1U}, {3U,2U}, {4U,4U} };
	static const uint32_t ulens[2] = { 27U, 100U };
	for (uint32_t ui = 0U; ui < 2U; ui++) {
		for (uint32_t oi = 0U; oi < 6U; oi++) {
			pass_1d += check_1d_case(ulens[ui], offs[oi][0], offs[oi][1], 0, 1); tot_1d++;
			pass_1d += check_1d_case(ulens[ui], offs[oi][0], offs[oi][1], 1, 1); tot_1d++;
		}
	}
	trace_puts("  1D SUMMARY: "); put_u32_inline(pass_1d); trace_puts("/"); put_u32_inline(tot_1d); trace_puts(" passed\n");

	/* 2D Strided tests with gap canaries */
	volatile uint8_t *dram = (volatile uint8_t *)(idma_dram_bytes + 64U);
	volatile uint8_t *tcm = (volatile uint8_t *)(uintptr_t)IDMA_DATA_TCM;
	uint32_t rem = 0U, st = 0U, cyc = 0U;

	/* 2D #1: D->T unaligned bpr=27, sp=81, dp=27, rows=16 */
	volatile uint8_t *tcm_pre = (volatile uint8_t *)(uintptr_t)(IDMA_DATA_TCM - 4U);
	for (uint32_t i = 0U; i < 81U * 16U + 16U; i++)
		dram[i] = (uint8_t)((i * 19U + 7U) & 0xffU);
	for (uint32_t i = 0U; i < 27U * 16U + 20U; i++)
		tcm_pre[i] = 0xCCU;
	__asm__ __volatile__("memw" ::: "memory");
	run_idma_transfer(0x00000007U, 1, (uint32_t)(uintptr_t)dram, (uint32_t)(uintptr_t)tcm,
			  27U, 81U, 27U, 16U, &rem, &st, &cyc);
	uint32_t ok2d = 0U, bad2d = 0U;
	for (uint32_t r = 0U; r < 16U; r++)
		for (uint32_t c = 0U; c < 27U; c++)
			if (tcm[r * 27U + c] == dram[r * 81U + c]) ok2d++;
	for (uint32_t k = 0U; k < 4U; k++) if (tcm_pre[k] != 0xCCU) bad2d++;
	for (uint32_t k = 27U * 16U; k < 27U * 16U + 8U; k++) if (tcm[k] != 0xCCU) bad2d++;
	trace_puts("  2D D->T 16x27(sp=81,dp=27): ok="); put_u32_inline(ok2d); trace_puts("/432 bad="); put_u32_inline(bad2d);
	trace_puts(" cyc="); put_u32_inline(cyc); trace_puts(" st="); put_hex(st, 8); trace_puts("\n");

	/* 2D #2: T->D unaligned bpr=27, sp=27, dp=81, rows=16 with gap canaries */
	for (uint32_t i = 0U; i < 27U * 16U; i++)
		tcm[i] = (uint8_t)((i * 53U + 3U) & 0xffU);
	for (uint32_t i = 0U; i < 81U * 16U + 8U; i++)
		dram[i] = 0xCCU;
	__asm__ __volatile__("memw" ::: "memory");
	run_idma_transfer(0x00000007U, 1, (uint32_t)(uintptr_t)tcm, (uint32_t)(uintptr_t)dram,
			  27U, 27U, 81U, 16U, &rem, &st, &cyc);
	ok2d = 0U; bad2d = 0U;
	for (uint32_t r = 0U; r < 16U; r++) {
		for (uint32_t c = 0U; c < 27U; c++)
			if (dram[r * 81U + c] == tcm[r * 27U + c]) ok2d++;
		for (uint32_t c = 27U; c < 81U; c++)
			if (dram[r * 81U + c] != 0xCCU) bad2d++;
	}
	trace_puts("  2D T->D 16x27(sp=27,dp=81): ok="); put_u32_inline(ok2d); trace_puts("/432 gap_bad="); put_u32_inline(bad2d);
	trace_puts(" cyc="); put_u32_inline(cyc); trace_puts(" st="); put_hex(st, 8); trace_puts("\n");

	/* 2D #3: Standard GEMM tile 64x32 (sp=64, dp=32) */
	for (uint32_t i = 0U; i < 64U * 64U; i++) dram[i] = (uint8_t)(i & 0xffU);
	for (uint32_t i = 0U; i < 32U * 64U; i++) tcm[i] = 0xCCU;
	__asm__ __volatile__("memw" ::: "memory");
	run_idma_transfer(0x00000007U, 1, (uint32_t)(uintptr_t)dram, (uint32_t)(uintptr_t)tcm,
			  32U, 64U, 32U, 64U, &rem, &st, &cyc);
	ok2d = 0U;
	for (uint32_t r = 0U; r < 64U; r++)
		for (uint32_t c = 0U; c < 32U; c++)
			if (tcm[r * 32U + c] == dram[r * 64U + c]) ok2d++;
	trace_puts("  2D D->T 64x32(sp=64,dp=32): ok="); put_u32_inline(ok2d); trace_puts("/2048 cyc="); put_u32_inline(cyc);
	trace_puts(" st="); put_hex(st, 8); trace_puts("\n");

	/* Back-to-back no-reset test (4 consecutive 4KB transfers without intermediate reset) */
	wer_raw(0x110014U, 0x2U);
	wer_raw(0x110014U, 0x0U);
	wer_raw(0x110000U, 0x000000c8U);
	for (int iter = 0; iter < 4; iter++) {
		uint32_t off = (uint32_t)iter * 4096U;
		for (uint32_t i = 0U; i < 4096U; i++) {
			dram[off + i] = (uint8_t)((i + (uint32_t)iter * 17U) & 0xffU);
			tcm[off + i] = 0xCCU;
		}
		__asm__ __volatile__("memw" ::: "memory");
		run_idma_transfer(0x00000003U, 0,
				  (uint32_t)(uintptr_t)(dram + off),
				  (uint32_t)(uintptr_t)(tcm + off),
				  4096U, 4096U, 4096U, 1U, &rem, &st, &cyc);
		uint32_t ok = 0U;
		for (uint32_t i = 0U; i < 4096U; i++)
			if (tcm[off + i] == dram[off + i]) ok++;
		trace_puts("  NORESET #"); put_u32_inline((uint32_t)iter);
		trace_puts(": ok="); put_u32_inline(ok); trace_puts("/4096 cyc="); put_u32_inline(cyc);
		trace_puts(" rem="); put_u32_inline(rem); trace_puts(" st="); put_hex(st, 8); trace_puts("\n");
	}
	wer_raw(0x110014U, 0x2U);
	wer_raw(0x110014U, 0x0U);

	trace_puts("=== IDMA_EDGE_A1 END ===\n");
#elif defined(PROBE_R5G)
	(void)check_1d_case;
	(void)run_idma_transfer;

	int16_t * const A_tcm    = (int16_t *)(uintptr_t)0x7ff20000U;
	int16_t * const B_vec    = (int16_t *)(uintptr_t)0x7ff21000U;
	int16_t * const B_sca    = (int16_t *)(uintptr_t)0x7ff26000U;
	int32_t * const C_vec    = (int32_t *)(uintptr_t)0x7ff2b000U;
	int32_t * const C_sca    = (int32_t *)(uintptr_t)0x7ff2b400U;
	int32_t * const C_ref    = (int32_t *)(uintptr_t)0x7ff2b800U;

	set_cpenable(0x2U);
	trace_puts("=== VEC_GEMM_4x32_R5G START ===\n");

	static const uint32_t ks[3] = { 2U, 64U, 256U };
	for (uint32_t ki = 0U; ki < 3U; ki++) {
		uint32_t K = ks[ki];
		for (uint32_t r = 0U; r < 4U; r++) {
			for (uint32_t k = 0U; k < K; k++) {
				int32_t s = ((r & 1U) ? -1 : 1) * (int32_t)(95U + ((r * 19U + k * 7U) % 63U));
				if (K == 2U)
					s = ((r == 0U) ? -17 : (r == 1U) ? 23 : (r == 2U) ? -31 : 41) + (int32_t)(k * 7U);
				A_tcm[r * K + k] = (int16_t)s;
			}
		}
		for (uint32_t k = 0U; k < K; k++) {
			for (uint32_t n = 0U; n < 32U; n++) {
				int32_t b = ((n & 1U) ? -1 : 1) * (int32_t)(101U + ((k * 11U + n * 17U) % 57U));
				if (K == 2U)
					b = (int32_t)(n + 1U) * ((n & 1U) ? -11 : 13) + (int32_t)(k * 19U);
				B_vec[k * 32U + n] = (int16_t)b;
				B_sca[n * K + k]   = (int16_t)b;
			}
		}
		for (uint32_t i = 0U; i < 128U; i++) {
			C_vec[i] = 0x5a5a5a5a;
			C_sca[i] = 0x3c3c3c3c;
			int32_t acc = 0;
			uint32_t r = i >> 5, n = i & 31U;
			for (uint32_t k = 0U; k < K; k++)
				acc += (int32_t)A_tcm[r * K + k] * (int32_t)B_vec[k * 32U + n];
			C_ref[i] = acc;
		}
		__asm__ __volatile__("memw" ::: "memory");

		/* Warmup + measure scalar */
		for (uint32_t i = 0U; i < 128U; i++) C_sca[i] = 0;
		tcm_gemm_2x2_pair_asm(A_tcm + 0U * K, A_tcm + 1U * K, B_sca, K, C_sca + 0U, C_sca + 32U, 16U);
		tcm_gemm_2x2_pair_asm(A_tcm + 2U * K, A_tcm + 3U * K, B_sca, K, C_sca + 64U, C_sca + 96U, 16U);
		for (uint32_t i = 0U; i < 128U; i++) C_sca[i] = 0;
		uint32_t t0 = ccount_now();
		tcm_gemm_2x2_pair_asm(A_tcm + 0U * K, A_tcm + 1U * K, B_sca, K, C_sca + 0U, C_sca + 32U, 16U);
		tcm_gemm_2x2_pair_asm(A_tcm + 2U * K, A_tcm + 3U * K, B_sca, K, C_sca + 64U, C_sca + 96U, 16U);
		uint32_t sca_cyc = ccount_now() - t0;

		/* Warmup + measure FLIX vec_gemm_4x32 */
		probe_vec_gemm_4x32(A_tcm, B_vec, C_vec, K >> 1);
		probe_vec_gemm_4x32(A_tcm, B_vec, C_vec, K >> 1);
		t0 = ccount_now();
		probe_vec_gemm_4x32(A_tcm, B_vec, C_vec, K >> 1);
		uint32_t vec_cyc = ccount_now() - t0;

		uint32_t max_err_v = 0U, bad_v = 0U, max_err_s = 0U;
		int32_t min_v = 0x7fffffff, max_v = -0x7fffffff;
		for (uint32_t i = 0U; i < 128U; i++) {
			int32_t dv = C_vec[i] - C_ref[i];
			uint32_t adv = (uint32_t)(dv < 0 ? -dv : dv);
			if (adv > max_err_v) max_err_v = adv;
			if (adv != 0U) bad_v++;
			int32_t ds = C_sca[i] - C_ref[i];
			uint32_t ads = (uint32_t)(ds < 0 ? -ds : ds);
			if (ads > max_err_s) max_err_s = ads;
			if (C_ref[i] < min_v) min_v = C_ref[i];
			if (C_ref[i] > max_v) max_v = C_ref[i];
		}

		trace_puts("  GEMM_4x32 K="); put_u32_inline(K);
		trace_puts(" vec_max_err="); put_u32_inline(max_err_v);
		trace_puts(" bad="); put_u32_inline(bad_v);
		trace_puts("/128 sca_err="); put_u32_inline(max_err_s);
		trace_puts(" range=["); put_hex((uint32_t)min_v, 8); trace_puts(","); put_hex((uint32_t)max_v, 8); trace_puts("]");
		trace_puts(" sca_cyc="); put_u32_inline(sca_cyc);
		trace_puts(" vec_cyc="); put_u32_inline(vec_cyc);
		trace_puts(" speedup_x100="); put_u32_inline(vec_cyc ? (sca_cyc * 100U) / vec_cyc : 0U);
		trace_puts("\n");

		if (bad_v != 0U) {
			for (uint32_t r = 0U; r < 4U; r++) {
				trace_puts("    r"); put_u32_inline(r); trace_puts(" ref/vec:");
				for (uint32_t n = 0U; n < 4U; n++) {
					trace_puts(" "); put_hex((uint32_t)C_ref[r * 32U + n], 8);
					trace_puts("/"); put_hex((uint32_t)C_vec[r * 32U + n], 8);
				}
				trace_puts(" | c16:");
				trace_puts(" "); put_hex((uint32_t)C_ref[r * 32U + 16U], 8);
				trace_puts("/"); put_hex((uint32_t)C_vec[r * 32U + 16U], 8);
				trace_puts("\n");
			}
		}
	}

	set_cpenable(0x0U);
	trace_puts("=== VEC_GEMM_4x32_R5G END ===\n");
#else
	(void)check_1d_case;
	(void)run_idma_transfer;
#endif
}
