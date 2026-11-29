#ifndef APU_IDMA_H
#define APU_IDMA_H

#include "apu_config.h"
#include <stdint.h>

/*
 * Xtensa MVPU6_0226 iDMA controller interface via External Registers (ER).
 * Verified on MT8183 VP6 silicon (SETTINGS = 0x000000c8 avoids >= 4 KiB
 * truncation; descType=3 1D and descType=7 2D support arbitrary byte lengths
 * and alignments between DRAM/GEM-IOVA and local 256 KiB TCM).
 */
#define IDMA_ER_SETTINGS	0x110000U
#define IDMA_ER_STARTADDR	0x110008U
#define IDMA_ER_NUMDESC_R	0x11000cU
#define IDMA_ER_NUMDESC_W	0x110010U
#define IDMA_ER_CONTROL		0x110014U
#define IDMA_ER_STATUS		0x110040U

#define IDMA_SETTINGS_VAL	0x000000c8U
#define IDMA_CTRL_DESC_1D	0x00000003U
#define IDMA_CTRL_DESC_2D	0x00000007U

/*
 * 64B-aligned descriptor slot inside lower 128 KiB TCM, safely above all kernel
 * compute/staging buffers ([0x00000..0x1DFFF]) and safely below the TCM stack
 * below APU_TCM_STACK_TOP (0x7ff1fff0).
 */
#define IDMA_DESC_TCM_ADDR	(APU_TCM_BASE + 0x1E000U)
#define IDMA_MAX_CHUNK_BYTES	65536U
#define IDMA_MIN_BYTES		64U
#define IDMA_POLL_LIMIT		500000U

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

static inline uint32_t idma_rer(uint32_t reg_addr)
{
	uint32_t v;
	__asm__ __volatile__("rer %0, %1" : "=a"(v) : "a"(reg_addr));
	return v;
}

static inline void idma_wer(uint32_t val, uint32_t reg_addr)
{
	__asm__ __volatile__("wer %0, %1\n\trsync" : : "a"(val), "a"(reg_addr) : "memory");
}

static inline int idma_is_tcm(uint32_t addr)
{
	return addr >= APU_TCM_BASE && addr < (APU_TCM_BASE + APU_TCM_SIZE);
}

static inline void idma_hw_reset_init(void)
{
	idma_wer(0x2U, IDMA_ER_CONTROL);
	idma_wer(0x0U, IDMA_ER_CONTROL);
	idma_wer(IDMA_SETTINGS_VAL, IDMA_ER_SETTINGS);
}

static __attribute__((noinline)) void
idma_start_desc(uint32_t ctrl, uint32_t dst, uint32_t src,
		uint32_t bpr, uint32_t spitch, uint32_t dpitch, uint32_t rows)
{
	uint32_t desc_addr = IDMA_DESC_TCM_ADDR;
	__asm__("" : "+r"(desc_addr));
	volatile struct idma_desc_2d *d =
		(volatile struct idma_desc_2d *)(uintptr_t)desc_addr;

	d->control = ctrl;
	d->src = src;
	d->dst = dst;
	d->bytes_per_row = bpr;
	d->src_pitch = spitch;
	d->dst_pitch = dpitch;
	d->row_count = rows;
	d->reserved = 0U;
	__asm__ __volatile__("memw" ::: "memory");

	/* MT8183 silicon requires reset + SETTINGS=0xc8 before issuing a descriptor */
	idma_hw_reset_init();
	idma_wer(desc_addr, IDMA_ER_STARTADDR);
	idma_wer(1U, IDMA_ER_NUMDESC_W);
	idma_wer(1U, IDMA_ER_CONTROL);
}

static __attribute__((noinline)) int idma_wait(void)
{
	for (uint32_t spin = 0U; spin < IDMA_POLL_LIMIT; spin++) {
		uint32_t rem = idma_rer(IDMA_ER_NUMDESC_R);
		uint32_t st = idma_rer(IDMA_ER_STATUS);
		uint32_t s3 = st & 0x7U;

		if ((st & 0xffff0000U) != 0U) {
			idma_hw_reset_init();
			return 0;
		}
		if (rem == 0U && (s3 == 0U || s3 == 3U)) {
			__asm__ __volatile__("memw" ::: "memory");
			return 1;
		}
	}

	idma_hw_reset_init();
	return 0;
}

static __attribute__((noinline)) int
idma_exec_desc(uint32_t ctrl, uint32_t dst, uint32_t src,
	       uint32_t bpr, uint32_t spitch, uint32_t dpitch, uint32_t rows)
{
	idma_start_desc(ctrl, dst, src, bpr, spitch, dpitch, rows);
	return idma_wait();
}

static inline int idma_start_1d(uint32_t dst, uint32_t src, uint32_t len)
{
	if (len < IDMA_MIN_BYTES || len > IDMA_MAX_CHUNK_BYTES)
		return 0;
	if (idma_is_tcm(dst) == idma_is_tcm(src))
		return 0;

	idma_start_desc(IDMA_CTRL_DESC_1D, dst, src, len, len, len, 1U);
	return 1;
}

static inline int idma_start_2d(uint32_t dst, uint32_t src, uint32_t bpr,
				uint32_t src_pitch, uint32_t dst_pitch,
				uint32_t rows)
{
	if (rows == 0U || bpr == 0U)
		return 0;

	uint32_t total = bpr * rows;
	if (total < IDMA_MIN_BYTES)
		return 0;
	if (idma_is_tcm(dst) == idma_is_tcm(src))
		return 0;

	if (rows == 1U || (src_pitch == bpr && dst_pitch == bpr))
		return idma_start_1d(dst, src, total);

	idma_start_desc(IDMA_CTRL_DESC_2D, dst, src, bpr, src_pitch, dst_pitch, rows);
	return 1;
}

static inline int idma_copy_1d_sync(uint32_t dst, uint32_t src, uint32_t len)
{
	if (len == 0U)
		return 1;
	if (len < IDMA_MIN_BYTES)
		return 0;

	int dst_tcm = idma_is_tcm(dst);
	int src_tcm = idma_is_tcm(src);
	if (dst_tcm == src_tcm)
		return 0;

	while (len > 0U) {
		uint32_t chunk = (len > IDMA_MAX_CHUNK_BYTES) ? IDMA_MAX_CHUNK_BYTES : len;
		if (!idma_exec_desc(IDMA_CTRL_DESC_1D, dst, src, chunk, chunk, chunk, 1U))
			return 0;
		dst += chunk;
		src += chunk;
		len -= chunk;
	}
	return 1;
}

static inline int idma_copy_2d_sync(uint32_t dst, uint32_t src, uint32_t bpr,
				    uint32_t src_pitch, uint32_t dst_pitch,
				    uint32_t rows)
{
	if (rows == 0U || bpr == 0U)
		return 1;

	uint32_t total = bpr * rows;
	if (total < IDMA_MIN_BYTES)
		return 0;

	int dst_tcm = idma_is_tcm(dst);
	int src_tcm = idma_is_tcm(src);
	if (dst_tcm == src_tcm)
		return 0;

	if (rows == 1U || (src_pitch == bpr && dst_pitch == bpr))
		return idma_copy_1d_sync(dst, src, total);

	return idma_exec_desc(IDMA_CTRL_DESC_2D, dst, src, bpr, src_pitch, dst_pitch, rows);
}

#endif
