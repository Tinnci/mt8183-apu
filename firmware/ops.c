#include "ops.h"
#include "apu_config.h"
#include "apu_cmd.h"
#include "idma.h"
#include "virtio_rpmsg.h"
#include "trace.h"

#include <stdint.h>
#include <stddef.h>

/*
 * Must match kernel mtk_apu.c struct apu_dev_request byte-for-byte.
 */
struct apu_dev_request {
	uint16_t id;
	uint16_t cmd;
	uint16_t result;
	uint16_t size_in;
	uint16_t size_out;
	uint16_t count;
	uint8_t data[];
} __attribute__((packed));

static uint32_t jobs_done;

extern uint32_t apu_call_on_stack(uint32_t new_sp, uint32_t (*fn)(void *), void *ctx);
#define APU_TCM_STACK_TOP (APU_TCM_BASE + 0x1fff0U)

static inline uint32_t read_ccount(void)
{
	uint32_t c;
	__asm__ __volatile__("rsr.ccount %0" : "=a"(c));
	return c;
}

static inline void dcache_invalidate_range(const void *addr, uint32_t len)
{
	(void)addr;
	(void)len;
	/* At reset XEA2 uses default cache attr; memw orders uncached/bypass reads */
	__asm__ __volatile__("memw" ::: "memory");
}

static inline void dcache_flush_range(const void *addr, uint32_t len)
{
	(void)addr;
	(void)len;
	__asm__ __volatile__("memw" ::: "memory");
}

static void mem_copy_u8(uint8_t *dst, const uint8_t *src, uint32_t len)
{
	if ((((uintptr_t)dst | (uintptr_t)src) & 3U) == 0U) {
		uint32_t *d = (uint32_t *)dst;
		const uint32_t *s = (const uint32_t *)src;
		while (len >= 32U) {
			uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
			uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
			d[0] = v0; d[1] = v1; d[2] = v2; d[3] = v3;
			d[4] = v4; d[5] = v5; d[6] = v6; d[7] = v7;
			d += 8;
			s += 8;
			len -= 32U;
		}
		while (len >= 4U) {
			*d++ = *s++;
			len -= 4U;
		}
		dst = (uint8_t *)d;
		src = (const uint8_t *)s;
	}
	while (len--)
		*dst++ = *src++;
}

static inline void dma_copy_u8(uint8_t *dst, const uint8_t *src, uint32_t len)
{
	if (!idma_copy_1d_sync((uint32_t)(uintptr_t)dst, (uint32_t)(uintptr_t)src, len))
		mem_copy_u8(dst, src, len);
}

static void dma_copy_dram_slab(uint8_t *dst, const uint8_t *src, uint32_t len)
{
	uintptr_t d = (uintptr_t)dst;
	uintptr_t s = (uintptr_t)src;
	if (len >= 128U && !idma_is_tcm((uint32_t)d) && !idma_is_tcm((uint32_t)s) &&
	    (d + len <= s || s + len <= d)) {
		uint8_t *tcm_slab = (uint8_t *)(uintptr_t)(APU_TCM_BASE + 0x20000U);
		while (len > 0U) {
			uint32_t ch = (len > 65536U) ? 65536U : len;
			if (!idma_copy_1d_sync((uint32_t)(uintptr_t)tcm_slab, (uint32_t)s, ch) ||
			    !idma_copy_1d_sync((uint32_t)d, (uint32_t)(uintptr_t)tcm_slab, ch)) {
				mem_copy_u8((uint8_t *)d, (const uint8_t *)s, len);
				return;
			}
			d += ch;
			s += ch;
			len -= ch;
		}
		return;
	}
	mem_copy_u8(dst, src, len);
}

static void mem_fill_u8(uint8_t *dst, uint8_t val, uint32_t len)
{
	uint32_t w = ((uint32_t)val << 24) | ((uint32_t)val << 16) |
		     ((uint32_t)val << 8) | (uint32_t)val;
	if (((uintptr_t)dst & 3U) == 0U) {
		uint32_t *d = (uint32_t *)dst;
		while (len >= 32U) {
			d[0] = w; d[1] = w; d[2] = w; d[3] = w;
			d[4] = w; d[5] = w; d[6] = w; d[7] = w;
			d += 8;
			len -= 32U;
		}
		while (len >= 4U) {
			*d++ = w;
			len -= 4U;
		}
		dst = (uint8_t *)d;
	}
	while (len--)
		*dst++ = val;
}

void *memcpy(void *dst, const void *src, size_t n)
{
	mem_copy_u8((uint8_t *)dst, (const uint8_t *)src, (uint32_t)n);
	return dst;
}

void *memset(void *dst, int v, size_t n)
{
	mem_fill_u8((uint8_t *)dst, (uint8_t)v, (uint32_t)n);
	return dst;
}

static inline int32_t hw_mul16s(int32_t a, int32_t b)
{
	int32_t r;
	__asm__("mul16s %0, %1, %2" : "=a"(r) : "a"(a), "a"(b));
	return r;
}

static inline uint32_t hw_mul16u(uint32_t a, uint32_t b)
{
	uint32_t r;
	__asm__("mul16u %0, %1, %2" : "=a"(r) : "a"(a), "a"(b));
	return r;
}

static inline int32_t hw_min_i32(int32_t a, int32_t b)
{
	int32_t r;
	__asm__("min %0, %1, %2" : "=a"(r) : "a"(a), "a"(b));
	return r;
}

static inline int32_t hw_max_i32(int32_t a, int32_t b)
{
	int32_t r;
	__asm__("max %0, %1, %2" : "=a"(r) : "a"(a), "a"(b));
	return r;
}

/* Low 32 bits of 32x32 multiply (MULL), verified on MVPU6_0226 silicon */
static inline uint32_t hw_mull_u32(uint32_t a, uint32_t b)
{
	uint32_t r;
	__asm__("mull %0, %1, %2" : "=a"(r) : "a"(a), "a"(b));
	return r;
}

/* Signed 32x32->upper-32 multiply (MULSH), verified on MVPU6_0226 silicon */
static inline int32_t hw_mulsh(int32_t a, int32_t b)
{
	int32_t res;
	__asm__(
		"mov.n a3, %1\n\t"
		"mov.n a4, %2\n\t"
		".byte 0x40, 0x23, 0xb2\n\t"
		"mov.n %0, a2"
		: "=&a"(res)
		: "a"(a), "a"(b)
		: "a2", "a3", "a4");
	return res;
}

/* Sign-extend 8-bit lane from bit 7 (SEXT r, a, 7), verified on MVPU6_0226 */
static inline int32_t hw_sext8(int32_t v)
{
	int32_t r;
	__asm__("sext %0, %1, 7" : "=a"(r) : "a"(v));
	return r;
}

/* Base-ISA / MVPU6 hardware integer multiply helpers */
static inline int32_t mul_i32(int32_t a, int32_t b)
{
#ifdef USE_HW_MUL32
	return a * b;
#else
	uint32_t neg = 0;
	uint32_t ua, ub, res = 0;

	if (a < 0) {
		ua = 0U - (uint32_t)a;
		neg ^= 1U;
	} else {
		ua = (uint32_t)a;
	}
	if (b < 0) {
		ub = 0U - (uint32_t)b;
		neg ^= 1U;
	} else {
		ub = (uint32_t)b;
	}
	while (ub) {
		if (ub & 1U)
			res += ua;
		ua <<= 1;
		ub >>= 1;
	}
	return neg ? -(int32_t)res : (int32_t)res;
#endif
}

static inline uint32_t umul_u32(uint32_t a, uint32_t b)
{
#ifdef USE_HW_MUL32
	return a * b;
#else
	uint32_t res = 0;
	while (b) {
		if (b & 1U)
			res += a;
		a <<= 1;
		b >>= 1;
	}
	return res;
#endif
}

static inline uint64_t umul64_32x32(uint32_t a, uint32_t b)
{
#ifdef USE_HW_MUL32
	uint32_t al = a & 0xffffU, ah = a >> 16;
	uint32_t bl = b & 0xffffU, bh = b >> 16;
	uint32_t p0 = hw_mul16u(al, bl);
	uint32_t p1 = hw_mul16u(al, bh);
	uint32_t p2 = hw_mul16u(ah, bl);
	uint32_t p3 = hw_mul16u(ah, bh);
	uint32_t mid = (p0 >> 16) + (p1 & 0xffffU) + (p2 & 0xffffU);
	uint32_t lo = (p0 & 0xffffU) | (mid << 16);
	uint32_t hi = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16);
	return ((uint64_t)hi << 32) | lo;
#else
	uint32_t alo = a, ahi = 0;
	uint32_t rlo = 0, rhi = 0;

	while (b) {
		if (b & 1U) {
			uint32_t old = rlo;
			rlo += alo;
			rhi += ahi + (rlo < old ? 1U : 0U);
		}
		ahi = (ahi << 1) | (alo >> 31);
		alo <<= 1;
		b >>= 1;
	}
	return ((uint64_t)rhi << 32) | rlo;
#endif
}

static inline int64_t mul_i64(int32_t a, int32_t b)
{
	uint32_t neg = 0;
	uint32_t ua, ub;

	if (a < 0) {
		ua = 0U - (uint32_t)a;
		neg ^= 1U;
	} else {
		ua = (uint32_t)a;
	}
	if (b < 0) {
		ub = 0U - (uint32_t)b;
		neg ^= 1U;
	} else {
		ub = (uint32_t)b;
	}
	uint64_t res = umul64_32x32(ua, ub);
	return neg ? -(int64_t)res : (int64_t)res;
}

static inline uint32_t udiv_u32(uint32_t num, uint32_t den)
{
	if (den == 0U)
		return 0U;
	uint32_t q;
	__asm__("quou %0, %1, %2" : "=a"(q) : "a"(num), "a"(den));
	return q;
}

/*
 * Exact round-half-up (away from zero) of (acc * mult) / 2^(31 + rshift)
 * for rshift in [0, 31], using single-cycle MVPU6_0226 MULSH (+ MULL when needed).
 * For the common rshift >= 2 case with non-negative product, bits [31:0] are
 * completely shifted away with zero carry, so hw_mull_u32 is omitted.
 */
static inline int32_t requant_scale_i32(int32_t acc, int32_t mult, int32_t rshift)
{
	int32_t m_hi = hw_mulsh(acc, mult);
	if (__builtin_expect(rshift >= 2, 1)) {
		uint32_t r = (uint32_t)rshift;
		uint32_t round = 1U << (r - 2U);
		if (m_hi >= 0)
			return (int32_t)(((uint32_t)m_hi + round) >> (r - 1U));
		uint32_t m_lo = hw_mull_u32((uint32_t)acc, (uint32_t)mult);
		uint32_t u_hi = (uint32_t)(~m_hi) + (m_lo == 0U ? 1U : 0U);
		return -(int32_t)((u_hi + round) >> (r - 1U));
	}
	uint32_t m_lo = hw_mull_u32((uint32_t)acc, (uint32_t)mult);
	uint32_t u_hi, u_lo, mag;

	if (m_hi < 0) {
		u_lo = 0U - m_lo;
		u_hi = (uint32_t)(~m_hi) + (m_lo == 0U ? 1U : 0U);
	} else {
		u_lo = m_lo;
		u_hi = (uint32_t)m_hi;
	}

	if (rshift == 1) {
		mag = u_hi + (u_lo >> 31);
	} else {
		uint32_t sum_lo = u_lo + 0x40000000U;
		uint32_t carry = (sum_lo < u_lo) ? 1U : 0U;
		mag = (u_hi << 1) + (sum_lo >> 31) + (carry << 1);
	}
	return (m_hi < 0) ? -(int32_t)mag : (int32_t)mag;
}

static inline int8_t requant_i32_to_i8_clamp(int32_t acc, int32_t mult, int32_t rshift,
					     int32_t zp_out, int32_t act_min, int32_t act_max)
{
	int32_t val;

	if (rshift < 0) {
		int32_t lshift = -rshift;
		if (lshift > 30)
			lshift = 30;
		acc = (int32_t)((uint32_t)acc << lshift);
		rshift = 0;
	}
	if (rshift >= 32)
		val = zp_out;
	else
		val = requant_scale_i32(acc, mult, rshift) + zp_out;

	val = hw_max_i32(val, act_min);
	val = hw_min_i32(val, act_max);
	return (int8_t)val;
}

static inline int8_t requant_i32_to_i8(int32_t acc, int32_t mult, int32_t shift,
				       int32_t zp_out, int relu)
{
	int32_t act_min = relu ? hw_max_i32(zp_out, -128) : -128;
	return requant_i32_to_i8_clamp(acc, mult, shift, zp_out, act_min, 127);
}

/* Pure IEEE-754 single-precision float arithmetic in integer regs (no libgcc needed) */
static uint32_t f32_add_bits(uint32_t a, uint32_t b)
{
	uint32_t sign_a = a >> 31, sign_b = b >> 31;
	int32_t exp_a = (int32_t)((a >> 23) & 0xffU);
	int32_t exp_b = (int32_t)((b >> 23) & 0xffU);
	uint32_t mant_a = a & 0x7fffffU;
	uint32_t mant_b = b & 0x7fffffU;

	if ((a & 0x7fffffffU) == 0U) return b;
	if ((b & 0x7fffffffU) == 0U) return a;
	if (exp_a == 255) return a;
	if (exp_b == 255) return b;

	if (exp_a != 0) mant_a |= 0x800000U; else exp_a = 1;
	if (exp_b != 0) mant_b |= 0x800000U; else exp_b = 1;

	/* Align with 3 guard bits */
	mant_a <<= 3;
	mant_b <<= 3;
	if (exp_a < exp_b) {
		uint32_t diff = (uint32_t)(exp_b - exp_a);
		uint32_t sticky = (diff >= 32U) ? (mant_a != 0U) : ((mant_a & ((1U << diff) - 1U)) != 0U);
		mant_a = (diff >= 32U) ? 0U : (mant_a >> diff);
		mant_a |= sticky;
		exp_a = exp_b;
	} else if (exp_b < exp_a) {
		uint32_t diff = (uint32_t)(exp_a - exp_b);
		uint32_t sticky = (diff >= 32U) ? (mant_b != 0U) : ((mant_b & ((1U << diff) - 1U)) != 0U);
		mant_b = (diff >= 32U) ? 0U : (mant_b >> diff);
		mant_b |= sticky;
	}

	uint32_t sign_r;
	uint32_t mant_r;
	if (sign_a == sign_b) {
		sign_r = sign_a;
		mant_r = mant_a + mant_b;
		if (mant_r & (1U << 27)) {
			uint32_t st = mant_r & 1U;
			mant_r = (mant_r >> 1) | st;
			exp_a++;
		}
	} else {
		if (mant_a >= mant_b) {
			sign_r = sign_a;
			mant_r = mant_a - mant_b;
		} else {
			sign_r = sign_b;
			mant_r = mant_b - mant_a;
		}
		if (mant_r == 0U)
			return 0U;
		while (!(mant_r & (1U << 26)) && exp_a > 1) {
			mant_r <<= 1;
			exp_a--;
		}
	}

	/* Round to nearest even */
	uint32_t guard = mant_r & 7U;
	mant_r >>= 3;
	if (guard > 4U || (guard == 4U && (mant_r & 1U))) {
		mant_r++;
		if (mant_r & (1U << 24)) {
			mant_r >>= 1;
			exp_a++;
		}
	}
	if (exp_a >= 255)
		return (sign_r << 31) | 0x7f800000U;
	if ((mant_r & 0x800000U) == 0U)
		return (sign_r << 31) | (mant_r & 0x7fffffU);
	return (sign_r << 31) | ((uint32_t)exp_a << 23) | (mant_r & 0x7fffffU);
}

static uint32_t f32_mul_bits(uint32_t a, uint32_t b)
{
	uint32_t sign_r = (a ^ b) & 0x80000000U;
	int32_t exp_a = (int32_t)((a >> 23) & 0xffU);
	int32_t exp_b = (int32_t)((b >> 23) & 0xffU);
	uint32_t mant_a = a & 0x7fffffU;
	uint32_t mant_b = b & 0x7fffffU;

	if ((a & 0x7fffffffU) == 0U || (b & 0x7fffffffU) == 0U)
		return sign_r;
	if (exp_a == 255 || exp_b == 255)
		return sign_r | 0x7f800000U;

	if (exp_a != 0) mant_a |= 0x800000U; else exp_a = 1;
	if (exp_b != 0) mant_b |= 0x800000U; else exp_b = 1;

	uint64_t prod = umul64_32x32(mant_a, mant_b);

	int32_t exp_r = exp_a + exp_b - 127;
	uint32_t mant_r;
	if (prod & (1ULL << 47)) {
		uint32_t round_bit = (uint32_t)((prod >> 23) & 1U);
		uint32_t sticky = ((prod & ((1ULL << 23) - 1U)) != 0ULL) ? 1U : 0U;
		mant_r = (uint32_t)(prod >> 24);
		exp_r++;
		if (round_bit && (sticky || (mant_r & 1U))) {
			mant_r++;
			if (mant_r & (1U << 24)) {
				mant_r >>= 1;
				exp_r++;
			}
		}
	} else {
		uint32_t round_bit = (uint32_t)((prod >> 22) & 1U);
		uint32_t sticky = ((prod & ((1ULL << 22) - 1U)) != 0ULL) ? 1U : 0U;
		mant_r = (uint32_t)(prod >> 23);
		if (round_bit && (sticky || (mant_r & 1U))) {
			mant_r++;
			if (mant_r & (1U << 24)) {
				mant_r >>= 1;
				exp_r++;
			}
		}
	}

	if (exp_r >= 255)
		return sign_r | 0x7f800000U;
	if (exp_r <= 0)
		return sign_r;
	return sign_r | ((uint32_t)exp_r << 23) | (mant_r & 0x7fffffU);
}

static int f32_is_neg(uint32_t a)
{
	return ((a >> 31) != 0U) && ((a & 0x7fffffffU) != 0U);
}

static int f32_gt_bits(uint32_t a, uint32_t b)
{
	int sa = (int)(a >> 31), sb = (int)(b >> 31);
	if ((a & 0x7fffffffU) == 0U && (b & 0x7fffffffU) == 0U)
		return 0;
	if (sa != sb)
		return sa < sb;
	if (sa == 0)
		return a > b;
	return a < b;
}

static uint32_t f32_div_bits(uint32_t a, uint32_t b)
{
	uint32_t sign_r = (a ^ b) & 0x80000000U;
	int32_t exp_a = (int32_t)((a >> 23) & 0xffU);
	int32_t exp_b = (int32_t)((b >> 23) & 0xffU);
	uint32_t ma = a & 0x7fffffU;
	uint32_t mb = b & 0x7fffffU;
	int32_t exp_r;

	if ((b & 0x7fffffffU) == 0U) return sign_r | 0x7f800000U;
	if ((a & 0x7fffffffU) == 0U) return sign_r;
	if (exp_a != 0) ma |= 0x800000U; else exp_a = 1;
	if (exp_b != 0) mb |= 0x800000U; else exp_b = 1;

	exp_r = exp_a - exp_b + 127;
	if (ma < mb) {
		ma <<= 1;
		exp_r--;
	}

	/* mb <= ma < 2*mb, so (ma << 23) / mb is strictly in [0x800000, 0xffffff] */
	uint64_t num = ((uint64_t)ma) << 23;
	uint64_t den = (uint64_t)mb;
	uint32_t q = 0;
	for (int i = 23; i >= 0; i--) {
		uint64_t d = den << i;
		if (num >= d) {
			num -= d;
			q |= (1U << i);
		}
	}
	if ((num << 1) > den || ((num << 1) == den && (q & 1U))) {
		q++;
		if (q & 0x1000000U) {
			q >>= 1;
			exp_r++;
		}
	}
	if (exp_r >= 255) return sign_r | 0x7f800000U;
	if (exp_r <= 0) return sign_r;
	return sign_r | ((uint32_t)exp_r << 23) | (q & 0x7fffffU);
}

/* Fast Taylor exp approximation around small values for Sigmoid / Softmax */
static uint32_t f32_exp_bits(uint32_t x)
{
	/* Clamp to [-10, 10] ~ [-0x41200000, 0x41200000] */
	const uint32_t one = 0x3f800000U;
	const uint32_t half = 0x3f000000U;
	const uint32_t sixth = 0x3e2aaaabU;
	const uint32_t twenty4th = 0x3d2aaaabU;
	/* exp(x) ~= (1 + x/8 + (x/8)^2/2 + ...)^8 for huge stability */
	const uint32_t eighth = 0x3e000000U;
	uint32_t z = f32_mul_bits(x, eighth);
	uint32_t z2 = f32_mul_bits(z, z);
	uint32_t z3 = f32_mul_bits(z2, z);
	uint32_t z4 = f32_mul_bits(z2, z2);
	uint32_t e = f32_add_bits(one, z);
	e = f32_add_bits(e, f32_mul_bits(z2, half));
	e = f32_add_bits(e, f32_mul_bits(z3, sixth));
	e = f32_add_bits(e, f32_mul_bits(z4, twenty4th));
	if (f32_is_neg(e))
		return 0x38d1b717U; /* 1e-4 */
	e = f32_mul_bits(e, e); /* ^2 */
	e = f32_mul_bits(e, e); /* ^4 */
	e = f32_mul_bits(e, e); /* ^8 */
	return e;
}

static uint16_t handle_cmd_info(uint8_t *out, uint16_t max_out, uint16_t *actual_out)
{
	struct apu_info_reply rep;

	if (max_out < sizeof(rep)) {
		*actual_out = 0;
		return 22; /* EINVAL */
	}
	rep.magic = APU_FW_MAGIC;
	rep.core_id = CORE_ID;
	rep.fw_version = APU_FW_VERSION;
	rep.ccount = read_ccount();
	rep.jobs_done = jobs_done;
	rep.sram_base = SRAM_BASE;

	mem_copy_u8(out, (const uint8_t *)&rep, sizeof(rep));
	*actual_out = (uint16_t)sizeof(rep);
	return 0;
}

static uint16_t handle_cmd_copy_shared(const uint32_t *da, const uint32_t *sz,
				       uint16_t count)
{
	if (count == 1) {
		uint32_t half = sz[0] >> 1;
		uint8_t *p = (uint8_t *)(uintptr_t)da[0];
		dcache_invalidate_range(p, half);
		dma_copy_dram_slab(p + half, p, half);
		dcache_flush_range(p + half, half);
		return 0;
	} else if (count >= 2 && sz[0] <= sz[1]) {
		const uint8_t *src = (const uint8_t *)(uintptr_t)da[0];
		uint8_t *dst = (uint8_t *)(uintptr_t)da[1];
		dcache_invalidate_range(src, sz[0]);
		dma_copy_dram_slab(dst, src, sz[0]);
		dcache_flush_range(dst, sz[0]);
		return 0;
	}
	return 22;
}

static inline void unpack_i8_raw(const int8_t *src, int16_t *dst, uint32_t len)
{
	if (len == 3U) {
		dst[0] = (int16_t)src[0];
		dst[1] = (int16_t)src[1];
		dst[2] = (int16_t)src[2];
		return;
	}
	if (len == 9U) {
		dst[0] = (int16_t)src[0];
		dst[1] = (int16_t)src[1];
		dst[2] = (int16_t)src[2];
		dst[3] = (int16_t)src[3];
		dst[4] = (int16_t)src[4];
		dst[5] = (int16_t)src[5];
		dst[6] = (int16_t)src[6];
		dst[7] = (int16_t)src[7];
		dst[8] = (int16_t)src[8];
		return;
	}
	uint32_t i = 0;
	if (((uintptr_t)src & 3U) == 0U) {
		const uint32_t *s32 = (const uint32_t *)src;
		for (; i + 4U <= len; i += 4U) {
			uint32_t w = *s32++;
			dst[i + 0U] = (int16_t)hw_sext8((int32_t)w);
			dst[i + 1U] = (int16_t)hw_sext8((int32_t)(w >> 8));
			dst[i + 2U] = (int16_t)hw_sext8((int32_t)(w >> 16));
			dst[i + 3U] = (int16_t)hw_sext8((int32_t)(w >> 24));
		}
	}
	for (; i < len; i++)
		dst[i] = (int16_t)src[i];
}

static inline void unpack_i8_sub_zp(const int8_t *src, int16_t *dst, uint32_t len, int32_t zp)
{
	uint32_t i = 0;
	if (((uintptr_t)src & 3U) == 0U) {
		const uint32_t *s32 = (const uint32_t *)src;
		for (; i + 4U <= len; i += 4U) {
			uint32_t w = *s32++;
			dst[i + 0U] = (int16_t)(hw_sext8((int32_t)w) - zp);
			dst[i + 1U] = (int16_t)(hw_sext8((int32_t)(w >> 8)) - zp);
			dst[i + 2U] = (int16_t)(hw_sext8((int32_t)(w >> 16)) - zp);
			dst[i + 3U] = (int16_t)(hw_sext8((int32_t)(w >> 24)) - zp);
		}
	}
	for (; i < len; i++)
		dst[i] = (int16_t)((int32_t)src[i] - zp);
}

extern void requant_row_i32_to_i8_asm(const int32_t *src, int8_t *dst, uint32_t len,
				      int32_t mult, int32_t rshift, int32_t zp_out,
				      int32_t act_min, int32_t act_max);

static inline void requant_row_i32_to_i8(const int32_t *src, int8_t *dst, uint32_t len,
					 int32_t mult, int32_t shift, int32_t zp_out, int relu)
{
	int32_t act_min = relu ? hw_max_i32(zp_out, -128) : -128;
	requant_row_i32_to_i8_asm(src, dst, len, mult, shift, zp_out, act_min, 127);
}

extern void requant_row_i32_to_i8_per_ch_asm(const int32_t *src, int8_t *dst, uint32_t len,
					     const int32_t *qparams, int32_t zp_out,
					     int32_t act_min, int32_t act_max);

static inline void requant_row_i32_to_i8_per_ch(const int32_t *src, int8_t *dst, uint32_t len,
						const int32_t *qparams, int32_t zp_out,
						int32_t act_min, int32_t act_max)
{
	requant_row_i32_to_i8_per_ch_asm(src, dst, len, qparams, zp_out, act_min, act_max);
}

extern void tcm_dw1x3_row_asm(const int16_t *r, const int16_t *f,
			      const int32_t *acc_in, int32_t *acc_out, uint32_t in_c);

extern void tcm_dw3x3_pixel_asm(const int16_t *r0, const int16_t *r1, const int16_t *r2,
				const int16_t *F_packed, const int32_t *bias_tcm,
				int32_t *C_tcm, uint32_t in_c);

extern void tcm_gemm_2x2_pair_asm(const int16_t *a0, const int16_t *a1,
				   const int16_t *B_tcm, uint32_t bk,
				   int32_t *cr0, int32_t *cr1, uint32_t bn_pairs);

extern void tcm_vec_gemm_4x32_asm(const int16_t *a0, const int16_t *a1,
				  const int16_t *a2, const int16_t *a3,
				  const int16_t *B_panel, int32_t *C_out, uint32_t bk);

extern void tcm_vec_dw3x3_block32_asm(const int16_t *r0, const int16_t *r1,
				      const int16_t *r2, const int16_t *f_base,
				      int32_t *C_out, uint32_t in_c_bytes);

static __attribute__((noinline)) int32_t
tcm_dot_1x1(const int16_t *ap, const int16_t *bp, uint32_t bk, int32_t acc)
{
	const int16_t *ap_end4 = ap + (bk & ~3U);
	const int16_t *ap_end = ap + bk;
	while (ap < ap_end4) {
		int32_t a0 = ap[0], b0 = bp[0], a1 = ap[1], b1 = bp[1];
		int32_t p0 = hw_mul16s(a0, b0), p1 = hw_mul16s(a1, b1);
		int32_t a2 = ap[2], b2 = bp[2], a3 = ap[3], b3 = bp[3];
		int32_t p2 = hw_mul16s(a2, b2), p3 = hw_mul16s(a3, b3);
		acc += p0 + p1 + p2 + p3;
		ap += 4;
		bp += 4;
	}
	while (ap < ap_end)
		acc += hw_mul16s(*ap++, *bp++);
	return acc;
}

/* TCM tile helper: assembly 2x2 outer-column kernel + 1x1 tail for signed int16 */
static void gemm_i16_tcm_accum(const int16_t *A_tcm, const int16_t *B_tcm,
			       int32_t *C_tcm, uint32_t bm, uint32_t bn, uint32_t bk)
{
	uint32_t bn_pairs = bn >> 1;
	uint32_t r = 0;
	for (; r + 2U <= bm; r += 2U) {
		const int16_t *a0p = A_tcm + umul_u32(r, bk);
		const int16_t *a1p = a0p + bk;
		int32_t *cr0 = C_tcm + umul_u32(r, bn);
		int32_t *cr1 = cr0 + bn;

		if (bn_pairs)
			tcm_gemm_2x2_pair_asm(a0p, a1p, B_tcm, bk, cr0, cr1, bn_pairs);
		if (bn & 1U) {
			uint32_t c = bn - 1U;
			const int16_t *bp = B_tcm + umul_u32(c, bk);
			cr0[c] = tcm_dot_1x1(a0p, bp, bk, cr0[c]);
			cr1[c] = tcm_dot_1x1(a1p, bp, bk, cr1[c]);
		}
	}
	for (; r < bm; r++) {
		const int16_t *ap = A_tcm + umul_u32(r, bk);
		int32_t *cr = C_tcm + umul_u32(r, bn);
		for (uint32_t c = 0; c < bn; c++)
			cr[c] = tcm_dot_1x1(ap, B_tcm + umul_u32(c, bk), bk, cr[c]);
	}
}

static __attribute__((unused)) void pack_B_tcm_tile(const int8_t *B, int16_t *B_tcm,
			    uint32_t k0, uint32_t bk, uint32_t n0, uint32_t bn,
			    uint32_t n, int32_t zp_b)
{
	for (uint32_t p = 0; p < bk; p++) {
		const int8_t *br = B + umul_u32(k0 + p, n) + n0;
		int16_t *bt = B_tcm + p;
		uint32_t c = 0;
		if (((uintptr_t)br & 3U) == 0U) {
			const uint32_t *b32 = (const uint32_t *)br;
			for (; c + 4U <= bn; c += 4U) {
				uint32_t w = *b32++;
				bt[0] = (int16_t)(hw_sext8((int32_t)w) - zp_b);
				bt += bk;
				bt[0] = (int16_t)(hw_sext8((int32_t)(w >> 8)) - zp_b);
				bt += bk;
				bt[0] = (int16_t)(hw_sext8((int32_t)(w >> 16)) - zp_b);
				bt += bk;
				bt[0] = (int16_t)(hw_sext8((int32_t)(w >> 24)) - zp_b);
				bt += bk;
			}
		}
		for (; c < bn; c++) {
			*bt = (int16_t)((int32_t)br[c] - zp_b);
			bt += bk;
		}
	}
}

static __attribute__((noinline)) void
pack_B_vec_panels(const int8_t *B, int16_t *B_panels,
		  uint32_t k0, uint32_t bk, uint32_t n0, uint32_t bn,
		  uint32_t n, int32_t zp_b)
{
	__asm__("" : "+r"(B_panels));
	uint32_t num_panels = (bn + 31U) >> 5;
	for (uint32_t p = 0; p < bk; p++) {
		const int8_t *br = B + umul_u32(k0 + p, n) + n0;
		for (uint32_t panel = 0; panel < num_panels; panel++) {
			uint32_t col0 = panel << 5;
			uint32_t c_cnt = (bn - col0 < 32U) ? (bn - col0) : 32U;
			const int8_t *src = br + col0;
			int16_t *d = B_panels + umul_u32(panel, bk << 5) + (p << 5);
			int16_t *d_end = d + 32U;
			uint32_t c = 0;
			if (((uintptr_t)src & 3U) == 0U) {
				const uint32_t *b32 = (const uint32_t *)src;
				for (; c + 4U <= c_cnt; c += 4U) {
					uint32_t w = *b32++;
					d[0] = (int16_t)(hw_sext8((int32_t)w) - zp_b);
					d[1] = (int16_t)(hw_sext8((int32_t)(w >> 8)) - zp_b);
					d[2] = (int16_t)(hw_sext8((int32_t)(w >> 16)) - zp_b);
					d[3] = (int16_t)(hw_sext8((int32_t)(w >> 24)) - zp_b);
					d += 4;
				}
			}
			for (; c < c_cnt; c++)
				*d++ = (int16_t)((int32_t)src[c] - zp_b);
			while (d < d_end)
				*d++ = 0;
		}
	}
}

static __attribute__((noinline)) void
pack_F_vec_panels(const int8_t *flt_src, int16_t *F_panels,
		  uint32_t boc, uint32_t patch_k, int32_t zp_filt,
		  int fold_zp, int32_t zp_in,
		  const int32_t *bias_tcm, int32_t *bias_int_tcm)
{
	__asm__("" : "+r"(F_panels));
	uint32_t num_panels = (boc + 31U) >> 5;
	for (uint32_t c = 0; c < boc; c++) {
		const int8_t *fr = flt_src + umul_u32(c, patch_k);
		int16_t *fp = F_panels + umul_u32(c >> 5, patch_k << 5) + (c & 31U);
		int32_t f_sum = 0;
		uint32_t k = 0;
		if (((uintptr_t)fr & 3U) == 0U) {
			const uint32_t *f32 = (const uint32_t *)fr;
			for (; k + 4U <= patch_k; k += 4U) {
				uint32_t w = *f32++;
				int32_t v0 = hw_sext8((int32_t)w) - zp_filt;
				int32_t v1 = hw_sext8((int32_t)(w >> 8)) - zp_filt;
				int32_t v2 = hw_sext8((int32_t)(w >> 16)) - zp_filt;
				int32_t v3 = hw_sext8((int32_t)(w >> 24)) - zp_filt;
				fp[0] = (int16_t)v0;
				fp[32] = (int16_t)v1;
				fp[64] = (int16_t)v2;
				fp[96] = (int16_t)v3;
				fp += 128;
				f_sum += v0 + v1 + v2 + v3;
			}
		}
		for (; k < patch_k; k++) {
			int32_t v = (int32_t)fr[k] - zp_filt;
			*fp = (int16_t)v;
			fp += 32;
			f_sum += v;
		}
		if (fold_zp)
			bias_int_tcm[c] = bias_tcm[c] - mul_i32(zp_in, f_sum);
	}
	if ((boc & 31U) != 0U && num_panels > 0U) {
		uint32_t last_panel = num_panels - 1U;
		uint32_t tail_start = boc & 31U;
		int16_t *lp = F_panels + umul_u32(last_panel, patch_k << 5);
		for (uint32_t k = 0; k < patch_k; k++) {
			for (uint32_t lane = tail_start; lane < 32U; lane++)
				lp[lane] = 0;
			lp += 32;
		}
	}
}

static __attribute__((noinline)) void
gemm_i16_tcm_vec_accum(const int16_t *A_tcm, const int16_t *B_panels,
		       int32_t *C_tcm, uint32_t bm, uint32_t bn, uint32_t bk)
{
	if (bk == 0U || bm == 0U || bn == 0U)
		return;
	/* 64B-aligned 512B scratch at 0x7ff1e040 (strictly above 32B IDMA desc @ 0x7ff1e000, well below stack top @ 0x7ff1fff0) */
	int32_t *tmp_C = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x1E040U);
	__asm__("" : "+r"(tmp_C));
	for (uint32_t c0 = 0; c0 < bn; c0 += 32U) {
		const int16_t *B_panel = B_panels + umul_u32(c0 >> 5, bk << 5);
		uint32_t c_cnt = (bn - c0 < 32U) ? (bn - c0) : 32U;
		for (uint32_t r = 0; r < bm; r += 4U) {
			uint32_t r_cnt = (bm - r < 4U) ? (bm - r) : 4U;
			const int16_t *a0 = A_tcm + umul_u32(r, bk);
			const int16_t *a1 = (r_cnt > 1U) ? (a0 + bk) : a0;
			const int16_t *a2 = (r_cnt > 2U) ? (a0 + umul_u32(2U, bk)) : a0;
			const int16_t *a3 = (r_cnt > 3U) ? (a0 + umul_u32(3U, bk)) : a0;
			tcm_vec_gemm_4x32_asm(a0, a1, a2, a3, B_panel, tmp_C, bk);
			for (uint32_t rr = 0; rr < r_cnt; rr++) {
				int32_t *cd = C_tcm + umul_u32(r + rr, bn) + c0;
				const int32_t *cs = tmp_C + (rr << 5);
				uint32_t cc = 0;
				for (; cc + 4U <= c_cnt; cc += 4U) {
					cd[cc + 0U] += cs[cc + 0U];
					cd[cc + 1U] += cs[cc + 1U];
					cd[cc + 2U] += cs[cc + 2U];
					cd[cc + 3U] += cs[cc + 3U];
				}
				for (; cc < c_cnt; cc++)
					cd[cc] += cs[cc];
			}
		}
	}
}

static void store_C_tcm_tile(int32_t *C_tcm, void *C_void,
			     uint32_t m0, uint32_t bm, uint32_t n0, uint32_t bn,
			     uint32_t n, const int32_t *qparam_tcm,
			     const struct apu_gemm_i8_args *args,
			     int out_i32, int per_ch, int relu)
{
	if (out_i32) {
		int32_t *C = (int32_t *)C_void;
		if (relu) {
			uint32_t tot = umul_u32(bm, bn);
			for (uint32_t idx = 0; idx < tot; idx++)
				C_tcm[idx] = hw_max_i32(C_tcm[idx], 0);
		}
		if (!idma_is_tcm((uint32_t)(uintptr_t)C) &&
		    idma_copy_2d_sync((uint32_t)(uintptr_t)(C + umul_u32(m0, n) + n0),
				      (uint32_t)(uintptr_t)C_tcm,
				      bn << 2, bn << 2, n << 2, bm))
			return;
		for (uint32_t r = 0; r < bm; r++) {
			const int32_t *cr = C_tcm + umul_u32(r, bn);
			int32_t *cd = C + umul_u32(m0 + r, n) + n0;
			for (uint32_t c = 0; c < bn; c++)
				cd[c] = cr[c];
		}
	} else {
		int8_t *C = (int8_t *)C_void;
		uint32_t tot = umul_u32(bm, bn);
		if (!idma_is_tcm((uint32_t)(uintptr_t)C) && tot <= 4096U) {
			int8_t *out_tcm = (int8_t *)(uintptr_t)(APU_TCM_BASE + 0x1D000U);
			for (uint32_t r = 0; r < bm; r++) {
				const int32_t *cr = C_tcm + umul_u32(r, bn);
				int8_t *od = out_tcm + umul_u32(r, bn);
				if (per_ch)
					requant_row_i32_to_i8_per_ch(cr, od, bn, qparam_tcm,
								     args->zp_out, args->mult, args->shift);
				else
					requant_row_i32_to_i8(cr, od, bn, args->mult,
							      args->shift, args->zp_out, relu);
			}
			if (idma_copy_2d_sync((uint32_t)(uintptr_t)(C + umul_u32(m0, n) + n0),
					      (uint32_t)(uintptr_t)out_tcm,
					      bn, bn, n, bm))
				return;
			for (uint32_t r = 0; r < bm; r++)
				mem_copy_u8((uint8_t *)(C + umul_u32(m0 + r, n) + n0),
					    (const uint8_t *)(out_tcm + umul_u32(r, bn)), bn);
			return;
		}
		for (uint32_t r = 0; r < bm; r++) {
			const int32_t *cr = C_tcm + umul_u32(r, bn);
			int8_t *cd = C + umul_u32(m0 + r, n) + n0;
			if (per_ch)
				requant_row_i32_to_i8_per_ch(cr, cd, bn, qparam_tcm,
							     args->zp_out, args->mult, args->shift);
			else
				requant_row_i32_to_i8(cr, cd, bn, args->mult,
						      args->shift, args->zp_out, relu);
		}
	}
}

static uint16_t run_gemm_i8_core(const struct apu_gemm_i8_args *args,
				 const int8_t *A, const int8_t *B, void *C_void,
				 const int32_t *bias, const int32_t *qparams)
{
	int relu = (args->flags & APU_GEMM_FLAG_RELU) != 0;
	int out_i32 = (args->flags & APU_GEMM_FLAG_OUT_I32) != 0;
	int per_ch = (args->flags & APU_GEMM_FLAG_PER_CHANNEL) != 0;
	uint32_t m = args->m, n = args->n, k = args->k;

	if (!A || !B || !C_void || (per_ch && !qparams))
		return 22;

	dcache_invalidate_range(A, umul_u32(m, k));
	dcache_invalidate_range(B, umul_u32(k, n));
	if (bias)
		dcache_invalidate_range(bias, n << 2);
	if (qparams)
		dcache_invalidate_range(qparams, n << 3);

	int use_tcm = (args->zp_a >= -32640 && args->zp_a <= 32639 &&
		       args->zp_b >= -32640 && args->zp_b <= 32639);

	if (use_tcm) {
		/* Scratch strictly within lower 115 KiB [0x00000..0x1CBFF] so [0x1E000..0x1FFFF] stack + upper 128 KiB ping-pong stay untouched */
		enum { TM = 32U, TN = 32U, TK = 256U };
		uintptr_t tcm = (uintptr_t)APU_TCM_BASE;
		__asm__("" : "+r"(tcm));
		int16_t *B_tcm = (int16_t *)(tcm + 0x00000U);       /* 64 KiB = 32768 i16 */
		int16_t *A_tcm = (int16_t *)(tcm + 0x10000U);       /* 32 KiB = 16384 i16 */
		int32_t *C_tcm = (int32_t *)(tcm + 0x18000U);       /* 16 KiB =  4096 i32 */
		int32_t *bias_tcm = (int32_t *)(tcm + 0x1C000U);    /*  1 KiB =  256 i32 */
		int32_t *qparam_tcm = (int32_t *)(tcm + 0x1C400U);  /*  2 KiB =  512 i32 */
		int8_t *out_ping = (int8_t *)(tcm + 0x1D000U);
		int8_t *out_pong = (int8_t *)(tcm + 0x1D800U);

		if (k <= TK) {
			uint32_t k_nz = (k > 0U) ? k : 1U;
			uint32_t tn_max = udiv_u32(32768U, k_nz);
			if (tn_max > n)
				tn_max = n;
			if (tn_max > 256U)
				tn_max = 256U;
			if (tn_max >= 32U)
				tn_max &= ~31U;
			if (tn_max == 0U)
				tn_max = 1U;
			uint32_t tm_max = udiv_u32(16384U, k_nz);
			uint32_t tm_c = udiv_u32(4096U, tn_max);
			if (tm_c < tm_max)
				tm_max = tm_c;
			if (tm_max > 64U)
				tm_max = 64U;
			if (tm_max >= 4U)
				tm_max &= ~3U;
			else if (tm_max >= 2U)
				tm_max &= ~1U;
			else
				tm_max = 1U;

			/* Outer-N hoists B/bias/qparams unpack once per N-tile across all M-tiles */
			for (uint32_t n0 = 0; n0 < n; n0 += tn_max) {
				uint32_t bn = (n - n0 < tn_max) ? (n - n0) : tn_max;
				if (bias && !idma_is_tcm((uint32_t)(uintptr_t)bias)) {
					dma_copy_u8((uint8_t *)bias_tcm, (const uint8_t *)(bias + n0), bn << 2);
				} else {
					for (uint32_t c = 0; c < bn; c++)
						bias_tcm[c] = bias ? bias[n0 + c] : 0;
				}
				if (qparams) {
					if (!idma_is_tcm((uint32_t)(uintptr_t)qparams)) {
						dma_copy_u8((uint8_t *)qparam_tcm,
							    (const uint8_t *)(qparams + (n0 << 1)), bn << 3);
					} else {
						for (uint32_t c = 0; c < bn; c++) {
							qparam_tcm[c * 2U + 0U] = qparams[(n0 + c) * 2U + 0U];
							qparam_tcm[c * 2U + 1U] = qparams[(n0 + c) * 2U + 1U];
						}
					}
				}
				if (!idma_is_tcm((uint32_t)(uintptr_t)B) && umul_u32(k, bn) <= 32768U &&
				    idma_copy_2d_sync((uint32_t)(uintptr_t)A_tcm,
						      (uint32_t)(uintptr_t)(B + n0),
						      bn, n, bn, k)) {
					pack_B_vec_panels((const int8_t *)A_tcm, B_tcm, 0U, k, 0U, bn, bn, args->zp_b);
				} else {
					pack_B_vec_panels(B, B_tcm, 0U, k, n0, bn, n, args->zp_b);
				}

				uint32_t out_idx = 0U;
				int out_dma_inflight = 0;
				for (uint32_t m0 = 0; m0 < m; m0 += tm_max) {
					uint32_t bm = (m - m0 < tm_max) ? (m - m0) : tm_max;
					uint32_t a_bytes = umul_u32(bm, k);
					int8_t *a_raw = (int8_t *)A_tcm + 16384U;
					if (!idma_is_tcm((uint32_t)(uintptr_t)A) &&
					    a_bytes >= IDMA_MIN_BYTES && a_bytes <= 16384U) {
						if (out_dma_inflight) {
							(void)idma_wait();
							out_dma_inflight = 0;
						}
						if (idma_copy_1d_sync((uint32_t)(uintptr_t)a_raw,
								      (uint32_t)(uintptr_t)(A + umul_u32(m0, k)),
								      a_bytes)) {
							for (uint32_t r = 0; r < bm; r++) {
								int32_t *cr = C_tcm + umul_u32(r, bn);
								for (uint32_t c = 0; c < bn; c++)
									cr[c] = bias_tcm[c];
							}
							unpack_i8_sub_zp(a_raw, A_tcm, a_bytes, args->zp_a);
						} else {
							for (uint32_t r = 0; r < bm; r++) {
								int32_t *cr = C_tcm + umul_u32(r, bn);
								const int8_t *ar = A + umul_u32(m0 + r, k);
								int16_t *at = A_tcm + umul_u32(r, k);
								for (uint32_t c = 0; c < bn; c++)
									cr[c] = bias_tcm[c];
								unpack_i8_sub_zp(ar, at, k, args->zp_a);
							}
						}
					} else {
						for (uint32_t r = 0; r < bm; r++) {
							int32_t *cr = C_tcm + umul_u32(r, bn);
							const int8_t *ar = A + umul_u32(m0 + r, k);
							int16_t *at = A_tcm + umul_u32(r, k);
							for (uint32_t c = 0; c < bn; c++)
								cr[c] = bias_tcm[c];
							unpack_i8_sub_zp(ar, at, k, args->zp_a);
						}
					}
					gemm_i16_tcm_vec_accum(A_tcm, B_tcm, C_tcm, bm, bn, k);
					if (!out_i32 && !idma_is_tcm((uint32_t)(uintptr_t)C_void) &&
					    umul_u32(bm, bn) <= 2048U) {
						int8_t *cur_out = out_idx ? out_pong : out_ping;
						int8_t *C8 = (int8_t *)C_void;
						for (uint32_t r = 0; r < bm; r++) {
							const int32_t *cr = C_tcm + umul_u32(r, bn);
							int8_t *od = cur_out + umul_u32(r, bn);
							if (per_ch)
								requant_row_i32_to_i8_per_ch(cr, od, bn, qparam_tcm,
											     args->zp_out, args->mult, args->shift);
							else
								requant_row_i32_to_i8(cr, od, bn, args->mult,
										      args->shift, args->zp_out, relu);
						}
						if (out_dma_inflight) {
							(void)idma_wait();
							out_dma_inflight = 0;
						}
						if (idma_start_2d((uint32_t)(uintptr_t)(C8 + umul_u32(m0, n) + n0),
								  (uint32_t)(uintptr_t)cur_out,
								  bn, bn, n, bm)) {
							out_dma_inflight = 1;
							out_idx ^= 1U;
						} else {
							for (uint32_t r = 0; r < bm; r++)
								mem_copy_u8((uint8_t *)(C8 + umul_u32(m0 + r, n) + n0),
									    (const uint8_t *)(cur_out + umul_u32(r, bn)), bn);
						}
					} else {
						if (out_dma_inflight) {
							(void)idma_wait();
							out_dma_inflight = 0;
						}
						store_C_tcm_tile(C_tcm, C_void, m0, bm, n0, bn, n,
								 qparam_tcm, args, out_i32, per_ch, relu);
					}
				}
				if (out_dma_inflight)
					(void)idma_wait();
			}
		} else {
			for (uint32_t m0 = 0; m0 < m; m0 += TM) {
				uint32_t bm = (m - m0 < TM) ? (m - m0) : TM;
				for (uint32_t n0 = 0; n0 < n; n0 += TN) {
					uint32_t bn = (n - n0 < TN) ? (n - n0) : TN;

					if (bias && !idma_is_tcm((uint32_t)(uintptr_t)bias)) {
						dma_copy_u8((uint8_t *)bias_tcm, (const uint8_t *)(bias + n0), bn << 2);
					} else {
						for (uint32_t c = 0; c < bn; c++)
							bias_tcm[c] = bias ? bias[n0 + c] : 0;
					}
					if (qparams) {
						if (!idma_is_tcm((uint32_t)(uintptr_t)qparams)) {
							dma_copy_u8((uint8_t *)qparam_tcm,
								    (const uint8_t *)(qparams + (n0 << 1)), bn << 3);
						} else {
							for (uint32_t c = 0; c < bn; c++) {
								qparam_tcm[c * 2U + 0U] = qparams[(n0 + c) * 2U + 0U];
								qparam_tcm[c * 2U + 1U] = qparams[(n0 + c) * 2U + 1U];
							}
						}
					}
					for (uint32_t r = 0; r < bm; r++) {
						int32_t *cr = C_tcm + umul_u32(r, bn);
						for (uint32_t c = 0; c < bn; c++)
							cr[c] = bias_tcm[c];
					}

					for (uint32_t k0 = 0; k0 < k; k0 += TK) {
						uint32_t bk = (k - k0 < TK) ? (k - k0) : TK;

						/* Pack B first using free A_tcm as raw staging buffer */
						if (!idma_is_tcm((uint32_t)(uintptr_t)B) &&
						    idma_copy_2d_sync((uint32_t)(uintptr_t)A_tcm,
								      (uint32_t)(uintptr_t)(B + umul_u32(k0, n) + n0),
								      bn, n, bn, bk)) {
							pack_B_vec_panels((const int8_t *)A_tcm, B_tcm,
									  0U, bk, 0U, bn, bn, args->zp_b);
						} else {
							pack_B_vec_panels(B, B_tcm, k0, bk, n0, bn, n, args->zp_b);
						}

						int8_t *a_raw = (int8_t *)A_tcm + 16384U;
						if (!idma_is_tcm((uint32_t)(uintptr_t)A) &&
						    idma_copy_2d_sync((uint32_t)(uintptr_t)a_raw,
								      (uint32_t)(uintptr_t)(A + umul_u32(m0, k) + k0),
								      bk, k, bk, bm)) {
							unpack_i8_sub_zp(a_raw, A_tcm, umul_u32(bm, bk), args->zp_a);
						} else {
							for (uint32_t r = 0; r < bm; r++) {
								const int8_t *ar = A + umul_u32(m0 + r, k) + k0;
								int16_t *at = A_tcm + umul_u32(r, bk);
								unpack_i8_sub_zp(ar, at, bk, args->zp_a);
							}
						}
						gemm_i16_tcm_vec_accum(A_tcm, B_tcm, C_tcm, bm, bn, bk);
					}

					store_C_tcm_tile(C_tcm, C_void, m0, bm, n0, bn, n,
							 qparam_tcm, args, out_i32, per_ch, relu);
				}
			}
		}
		if (out_i32)
			dcache_flush_range(C_void, umul_u32(m, n) << 2);
		else
			dcache_flush_range(C_void, umul_u32(m, n));
	} else if (out_i32) {
		int32_t *C = (int32_t *)C_void;
		for (uint32_t i = 0; i < m; i++) {
			uint32_t a_row = umul_u32(i, k);
			uint32_t c_row = umul_u32(i, n);
			for (uint32_t j = 0; j < n; j++) {
				int32_t acc = bias ? bias[j] : 0;
				uint32_t b_idx = j;
				for (uint32_t p = 0; p < k; p++) {
					acc += mul_i32((int32_t)A[a_row + p] - args->zp_a,
						       (int32_t)B[b_idx] - args->zp_b);
					b_idx += n;
				}
				if (relu && acc < 0)
					acc = 0;
				C[c_row + j] = acc;
			}
		}
		dcache_flush_range(C, umul_u32(m, n) << 2);
	} else {
		int8_t *C = (int8_t *)C_void;
		for (uint32_t i = 0; i < m; i++) {
			uint32_t a_row = umul_u32(i, k);
			uint32_t c_row = umul_u32(i, n);
			for (uint32_t j = 0; j < n; j++) {
				int32_t acc = bias ? bias[j] : 0;
				uint32_t b_idx = j;
				for (uint32_t p = 0; p < k; p++) {
					acc += mul_i32((int32_t)A[a_row + p] - args->zp_a,
						       (int32_t)B[b_idx] - args->zp_b);
					b_idx += n;
				}
				C[c_row + j] = per_ch
					? requant_i32_to_i8_clamp(acc, qparams[j * 2U], qparams[j * 2U + 1U],
								  args->zp_out, args->mult, args->shift)
					: requant_i32_to_i8(acc, args->mult, args->shift, args->zp_out, relu);
			}
		}
		dcache_flush_range(C, umul_u32(m, n));
	}
	return 0;
}

static uint16_t handle_cmd_gemm_i8(const uint8_t *in, uint16_t size_in,
				   uint8_t *out, uint16_t max_out, uint16_t *actual_out,
				   const uint32_t *da, uint16_t count)
{
	struct apu_gemm_i8_args args;
	if (size_in < sizeof(args) || count < 3)
		return 22;
	mem_copy_u8((uint8_t *)&args, in, sizeof(args));
	int per_ch = (args.flags & APU_GEMM_FLAG_PER_CHANNEL) != 0;
	uint32_t req_bos = 3U + (args.has_bias ? 1U : 0U) + (per_ch ? 1U : 0U);
	if (count < req_bos)
		return 22;

	const int8_t *A = (const int8_t *)(uintptr_t)da[0];
	const int8_t *B = (const int8_t *)(uintptr_t)da[1];
	void *C_void = (void *)(uintptr_t)da[2];
	const int32_t *bias = args.has_bias ? (const int32_t *)(uintptr_t)da[3] : NULL;
	const int32_t *qparams = per_ch ? (const int32_t *)(uintptr_t)da[args.has_bias ? 4 : 3] : NULL;
	uint32_t t0 = read_ccount();

	uint16_t rc = run_gemm_i8_core(&args, A, B, C_void, bias, qparams);
	if (rc != 0U)
		return rc;

	uint32_t t1 = read_ccount();
	if (max_out >= sizeof(struct apu_gemm_i8_reply)) {
		struct apu_gemm_i8_reply rep = {
			.cycles = t1 - t0,
			.status = 0,
		};
		mem_copy_u8(out, (const uint8_t *)&rep, sizeof(rep));
		*actual_out = (uint16_t)sizeof(rep);
	}
	return 0;
}

static uint16_t handle_cmd_gemm_f32(const uint8_t *in, uint16_t size_in,
				    uint8_t *out, uint16_t max_out, uint16_t *actual_out,
				    const uint32_t *da, uint16_t count)
{
	struct apu_gemm_f32_args args;
	if (size_in < sizeof(args) || count < 3)
		return 22;
	mem_copy_u8((uint8_t *)&args, in, sizeof(args));
	if (args.has_bias && count < 4)
		return 22;

	const uint32_t *A = (const uint32_t *)(uintptr_t)da[0];
	const uint32_t *B = (const uint32_t *)(uintptr_t)da[1];
	uint32_t *C = (uint32_t *)(uintptr_t)da[2];
	const uint32_t *bias = args.has_bias ? (const uint32_t *)(uintptr_t)da[3] : NULL;
	uint32_t m = args.m, n = args.n, k = args.k;
	int relu = (args.flags & APU_GEMM_FLAG_RELU) != 0;
	uint32_t t0 = read_ccount();

	dcache_invalidate_range(A, umul_u32(m, k) << 2);
	dcache_invalidate_range(B, umul_u32(k, n) << 2);
	if (bias)
		dcache_invalidate_range(bias, n << 2);

	enum { TM = 32U, TN = 32U, TK = 64U };
	uint32_t *A_tcm = (uint32_t *)(uintptr_t)(APU_TCM_BASE + 0x00000U);
	uint32_t *B_tcm = (uint32_t *)(uintptr_t)(APU_TCM_BASE + 0x04000U);
	uint32_t *C_tcm = (uint32_t *)(uintptr_t)(APU_TCM_BASE + 0x08000U);
	uint32_t *bias_tcm = (uint32_t *)(uintptr_t)(APU_TCM_BASE + 0x09000U);

	for (uint32_t m0 = 0; m0 < m; m0 += TM) {
		uint32_t bm = (m - m0 < TM) ? (m - m0) : TM;
		for (uint32_t n0 = 0; n0 < n; n0 += TN) {
			uint32_t bn = (n - n0 < TN) ? (n - n0) : TN;

			for (uint32_t c = 0; c < bn; c++)
				bias_tcm[c] = bias ? bias[n0 + c] : 0U;
			for (uint32_t r = 0; r < bm; r++) {
				uint32_t *cr = C_tcm + umul_u32(r, bn);
				for (uint32_t c = 0; c < bn; c++)
					cr[c] = bias_tcm[c];
			}

			for (uint32_t k0 = 0; k0 < k; k0 += TK) {
				uint32_t bk = (k - k0 < TK) ? (k - k0) : TK;

				for (uint32_t r = 0; r < bm; r++) {
					const uint32_t *ar = A + umul_u32(m0 + r, k) + k0;
					uint32_t *at = A_tcm + umul_u32(r, bk);
					for (uint32_t p = 0; p < bk; p++)
						at[p] = ar[p];
				}
				for (uint32_t p = 0; p < bk; p++) {
					const uint32_t *br = B + umul_u32(k0 + p, n) + n0;
					uint32_t *bt = B_tcm + p;
					for (uint32_t c = 0; c < bn; c++) {
						*bt = br[c];
						bt += bk;
					}
				}

				for (uint32_t r = 0; r < bm; r++) {
					const uint32_t *at = A_tcm + umul_u32(r, bk);
					uint32_t *cr = C_tcm + umul_u32(r, bn);
					for (uint32_t c = 0; c < bn; c++) {
						const uint32_t *bt = B_tcm + umul_u32(c, bk);
						uint32_t acc = cr[c];
						for (uint32_t p = 0; p < bk; p++)
							acc = f32_add_bits(acc, f32_mul_bits(at[p], bt[p]));
						cr[c] = acc;
					}
				}
			}

			for (uint32_t r = 0; r < bm; r++) {
				const uint32_t *cr = C_tcm + umul_u32(r, bn);
				uint32_t *cd = C + umul_u32(m0 + r, n) + n0;
				for (uint32_t c = 0; c < bn; c++) {
					uint32_t acc = cr[c];
					if (relu && f32_is_neg(acc))
						acc = 0U;
					cd[c] = acc;
				}
			}
		}
	}
	dcache_flush_range(C, umul_u32(m, n) << 2);

	uint32_t t1 = read_ccount();
	if (max_out >= sizeof(struct apu_gemm_i8_reply)) {
		struct apu_gemm_i8_reply rep = {
			.cycles = t1 - t0,
			.status = 0,
		};
		mem_copy_u8(out, (const uint8_t *)&rep, sizeof(rep));
		*actual_out = (uint16_t)sizeof(rep);
	}
	return 0;
}

struct conv2d_u32 {
	uint32_t in_h;
	uint32_t in_w;
	uint32_t in_c;
	uint32_t out_h;
	uint32_t out_w;
	uint32_t out_c;
	uint32_t kh;
	uint32_t kw;
	uint32_t stride_h;
	uint32_t stride_w;
	uint32_t pad_top;
	uint32_t pad_left;
	int32_t zp_in;
	int32_t zp_filt;
	int32_t zp_out;
	int32_t mult;
	int32_t shift;
};

static __attribute__((noinline)) void
run_conv2d_dense_tcm(const struct conv2d_u32 *ap,
		     const int8_t *inp, const int8_t *flt, int8_t *dst,
		     const int32_t *bias, const int32_t *qparams,
		     uint32_t in_row_stride, uint32_t patch_k, int relu, int per_ch)
{
	int use_vec = (patch_k <= 1024U);
	uint32_t out_ch = ap->out_c;
	uint32_t toc_max = udiv_u32(32768U, patch_k);
	if (toc_max > out_ch)
		toc_max = out_ch;
	if (toc_max > 256U)
		toc_max = 256U;
	if (use_vec && toc_max >= 32U)
		toc_max &= ~31U;
	if (toc_max == 0U)
		toc_max = 1U;
	uint32_t bp_max = udiv_u32(16384U, patch_k);
	uint32_t bp_c = udiv_u32(4096U, toc_max);
	if (bp_c < bp_max)
		bp_max = bp_c;
	if (bp_max > 64U)
		bp_max = 64U;
	if (use_vec && bp_max >= 4U)
		bp_max &= ~3U;
	else if (bp_max >= 2U)
		bp_max &= ~1U;
	else
		bp_max = 1U;

	/* Strictly within lower 116 KiB [0x00000..0x1CFFF], plus 0x1D000..0x1DFFF output ping-pong */
	uintptr_t tcm = (uintptr_t)APU_TCM_BASE;
	__asm__("" : "+r"(tcm));
	int16_t *F_tcm = (int16_t *)(tcm + 0x00000U);       /* 64 KiB */
	int16_t *P_tcm = (int16_t *)(tcm + 0x10000U);       /* 32 KiB */
	int32_t *C_tcm = (int32_t *)(tcm + 0x18000U);       /* 16 KiB */
	int32_t *bias_tcm = (int32_t *)(tcm + 0x1C000U);    /*  1 KiB */
	int32_t *bias_int_tcm = (int32_t *)(tcm + 0x1C400U);/*  1 KiB */
	int32_t *qparam_tcm = (int32_t *)(tcm + 0x1C800U);  /*  2 KiB */
	int8_t *out_ping = (int8_t *)(tcm + 0x1D000U);
	int8_t *out_pong = (int8_t *)(tcm + 0x1D800U);
	uint32_t total_pix = umul_u32(ap->out_h, ap->out_w);
	uint32_t kw_ic = umul_u32(ap->kw, ap->in_c);
	uint32_t kh = ap->kh, kw = ap->kw, in_h = ap->in_h, in_w = ap->in_w, in_c = ap->in_c;
	uint32_t stride_h = ap->stride_h, stride_w = ap->stride_w, out_w = ap->out_w;
	int32_t pad_top = (int32_t)ap->pad_top, pad_left = (int32_t)ap->pad_left;
	int32_t zp_in = ap->zp_in, zp_filt = ap->zp_filt;
	int32_t zp_out = ap->zp_out, mult = ap->mult, shift = ap->shift;
	int fold_zp = (zp_filt == 0);

	/* For standalone DRAM CONV2D calls, stage inp once into unused upper 128 KiB TCM */
	uint32_t inp_bytes = umul_u32(in_h, in_row_stride);
	if (!idma_is_tcm((uint32_t)(uintptr_t)inp) && !idma_is_tcm((uint32_t)(uintptr_t)dst) &&
	    inp_bytes <= 0x20000U) {
		int8_t *inp_tcm = (int8_t *)(tcm + 0x20000U);
		dma_copy_u8((uint8_t *)inp_tcm, (const uint8_t *)inp, inp_bytes);
		inp = inp_tcm;
	}

	int is_1x1_fast = (kh == 1U && kw == 1U && stride_h == 1U && stride_w == 1U &&
			   pad_top == 0 && pad_left == 0 && fold_zp &&
			   out_w == in_w && ap->out_h <= in_h);
	int inp_in_tcm = idma_is_tcm((uint32_t)(uintptr_t)inp);

	for (uint32_t oc0 = 0; oc0 < out_ch; oc0 += toc_max) {
		uint32_t boc = (out_ch - oc0 < toc_max) ? (out_ch - oc0) : toc_max;
		uint32_t flt_bytes = umul_u32(boc, patch_k);
		int8_t *flt_raw = NULL;

		if (bias && !idma_is_tcm((uint32_t)(uintptr_t)bias)) {
			dma_copy_u8((uint8_t *)bias_tcm, (const uint8_t *)(bias + oc0), boc << 2);
		} else {
			for (uint32_t c = 0; c < boc; c++)
				bias_tcm[c] = bias ? bias[oc0 + c] : 0;
		}
		if (qparams) {
			if (!idma_is_tcm((uint32_t)(uintptr_t)qparams)) {
				dma_copy_u8((uint8_t *)qparam_tcm,
					    (const uint8_t *)(qparams + (oc0 << 1)), boc << 3);
			} else {
				for (uint32_t c = 0; c < boc; c++) {
					qparam_tcm[c * 2U + 0U] = qparams[(oc0 + c) * 2U + 0U];
					qparam_tcm[c * 2U + 1U] = qparams[(oc0 + c) * 2U + 1U];
				}
			}
		}
		if (!idma_is_tcm((uint32_t)(uintptr_t)flt) && flt_bytes <= 32768U) {
			/* Stage raw filters into P_tcm (32 KiB, dead until pixel loop) so panel packing into F_tcm never overwrites flt_raw */
			flt_raw = (int8_t *)P_tcm;
			dma_copy_u8((uint8_t *)flt_raw,
				    (const uint8_t *)(flt + umul_u32(oc0, patch_k)), flt_bytes);
		}

		if (use_vec) {
			const int8_t *flt_src = flt_raw ? flt_raw : (flt + umul_u32(oc0, patch_k));
			pack_F_vec_panels(flt_src, F_tcm, boc, patch_k, zp_filt,
					  fold_zp, zp_in, bias_tcm, bias_int_tcm);
		} else {
			for (uint32_t c = 0; c < boc; c++) {
				const int8_t *fr = flt_raw ? (flt_raw + umul_u32(c, patch_k))
							   : (flt + umul_u32(oc0 + c, patch_k));
				int16_t *ft = F_tcm + umul_u32(c, patch_k);
				unpack_i8_sub_zp(fr, ft, patch_k, zp_filt);
				if (fold_zp) {
					int32_t f_sum = 0;
					for (uint32_t k = 0; k < patch_k; k++)
						f_sum += ft[k];
					bias_int_tcm[c] = bias_tcm[c] - mul_i32(zp_in, f_sum);
				}
			}
		}

		uint32_t oy = 0, ox = 0;
		uint32_t out_idx = 0U;
		int out_dma_inflight = 0;
		for (uint32_t pix = 0; pix < total_pix; ) {
			uint32_t bp = (total_pix - pix < bp_max) ? (total_pix - pix) : bp_max;

			if (is_1x1_fast && inp_in_tcm) {
				unpack_i8_raw(inp + umul_u32(pix, in_c), P_tcm, umul_u32(bp, in_c));
				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					for (uint32_t c = 0; c < boc; c++)
						cr[c] = bias_int_tcm[c];
				}
			} else if (is_1x1_fast) {
				uint32_t batch_bytes = umul_u32(bp, in_c);
				int8_t *p_raw = (int8_t *)P_tcm + 16384U;
				if (out_dma_inflight) {
					(void)idma_wait();
					out_dma_inflight = 0;
				}
				dma_copy_u8((uint8_t *)p_raw,
					    (const uint8_t *)(inp + umul_u32(pix, in_c)),
					    batch_bytes);
				unpack_i8_raw(p_raw, P_tcm, batch_bytes);
				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					for (uint32_t c = 0; c < boc; c++)
						cr[c] = bias_int_tcm[c];
				}
			} else {
				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					int32_t iy0 = (int32_t)umul_u32(oy, stride_h) - pad_top;
					int32_t ix0 = (int32_t)umul_u32(ox, stride_w) - pad_left;
					int16_t *pt = P_tcm + umul_u32(k_idx, patch_k);
					int32_t *cr = C_tcm + umul_u32(k_idx, boc);

					if (fold_zp &&
					    iy0 >= 0 && (uint32_t)iy0 + kh <= in_h &&
					    ix0 >= 0 && (uint32_t)ix0 + kw <= in_w) {
						const int8_t *in_row = inp +
							umul_u32((uint32_t)iy0, in_row_stride) +
							umul_u32((uint32_t)ix0, in_c);
						uint32_t pos = 0;
						for (uint32_t ky = 0; ky < kh; ky++) {
							unpack_i8_raw(in_row, pt + pos, kw_ic);
							in_row += in_row_stride;
							pos += kw_ic;
						}
						for (uint32_t c = 0; c < boc; c++)
							cr[c] = bias_int_tcm[c];
					} else {
						uint32_t pos = 0;

						for (uint32_t ky = 0; ky < kh; ky++) {
							int32_t iy = iy0 + (int32_t)ky;
							if (iy < 0 || (uint32_t)iy >= in_h) {
								for (uint32_t z = 0; z < kw_ic; z++)
									pt[pos++] = 0;
								continue;
							}
							uint32_t in_y_off = umul_u32((uint32_t)iy, in_row_stride);
							for (uint32_t kx = 0; kx < kw; kx++) {
								int32_t ix = ix0 + (int32_t)kx;
								if (ix < 0 || (uint32_t)ix >= in_w) {
									for (uint32_t ic = 0; ic < in_c; ic++)
										pt[pos++] = 0;
									continue;
								}
								const int8_t *in_px = inp + in_y_off + umul_u32((uint32_t)ix, in_c);
								if (in_c == 1U) {
									pt[pos] = (int16_t)((int32_t)in_px[0] - zp_in);
								} else if (in_c == 3U) {
									pt[pos + 0U] = (int16_t)((int32_t)in_px[0] - zp_in);
									pt[pos + 1U] = (int16_t)((int32_t)in_px[1] - zp_in);
									pt[pos + 2U] = (int16_t)((int32_t)in_px[2] - zp_in);
								} else {
									unpack_i8_sub_zp(in_px, pt + pos, in_c, zp_in);
								}
								pos += in_c;
							}
						}
						for (uint32_t c = 0; c < boc; c++)
							cr[c] = bias_tcm[c];
					}

					if (++ox == out_w) {
						ox = 0;
						oy++;
					}
				}
			}

			if (use_vec)
				gemm_i16_tcm_vec_accum(P_tcm, F_tcm, C_tcm, bp, boc, patch_k);
			else
				gemm_i16_tcm_accum(P_tcm, F_tcm, C_tcm, bp, boc, patch_k);

			uint32_t out_bytes = umul_u32(bp, boc);
			if (!idma_is_tcm((uint32_t)(uintptr_t)dst) && out_bytes <= 2048U) {
				int8_t *cur_out = out_idx ? out_pong : out_ping;
				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					const int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					int8_t *od = cur_out + umul_u32(k_idx, boc);
					if (per_ch)
						requant_row_i32_to_i8_per_ch(cr, od, boc, qparam_tcm,
									     zp_out, mult, shift);
					else
						requant_row_i32_to_i8(cr, od, boc, mult,
								      shift, zp_out, relu);
				}
				if (out_dma_inflight) {
					(void)idma_wait();
					out_dma_inflight = 0;
				}
				if (idma_start_2d((uint32_t)(uintptr_t)(dst + umul_u32(pix, out_ch) + oc0),
						  (uint32_t)(uintptr_t)cur_out,
						  boc, boc, out_ch, bp)) {
					out_dma_inflight = 1;
					out_idx ^= 1U;
				} else {
					for (uint32_t k_idx = 0; k_idx < bp; k_idx++)
						mem_copy_u8((uint8_t *)(dst + umul_u32(pix + k_idx, out_ch) + oc0),
							    (const uint8_t *)(cur_out + umul_u32(k_idx, boc)), boc);
				}
			} else if (!idma_is_tcm((uint32_t)(uintptr_t)dst) && out_bytes <= 4096U) {
				if (out_dma_inflight) {
					(void)idma_wait();
					out_dma_inflight = 0;
				}
				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					const int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					int8_t *od = out_ping + umul_u32(k_idx, boc);
					if (per_ch)
						requant_row_i32_to_i8_per_ch(cr, od, boc, qparam_tcm,
									     zp_out, mult, shift);
					else
						requant_row_i32_to_i8(cr, od, boc, mult,
								      shift, zp_out, relu);
				}
				if (!idma_copy_2d_sync((uint32_t)(uintptr_t)(dst + umul_u32(pix, out_ch) + oc0),
						       (uint32_t)(uintptr_t)out_ping,
						       boc, boc, out_ch, bp)) {
					for (uint32_t k_idx = 0; k_idx < bp; k_idx++)
						mem_copy_u8((uint8_t *)(dst + umul_u32(pix + k_idx, out_ch) + oc0),
							    (const uint8_t *)(out_ping + umul_u32(k_idx, boc)), boc);
				}
			} else {
				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					const int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					int8_t *dp = dst + umul_u32(pix + k_idx, out_ch) + oc0;
					if (per_ch)
						requant_row_i32_to_i8_per_ch(cr, dp, boc, qparam_tcm,
									     zp_out, mult, shift);
					else
						requant_row_i32_to_i8(cr, dp, boc, mult,
								      shift, zp_out, relu);
				}
			}

			pix += bp;
		}
		if (out_dma_inflight)
			(void)idma_wait();
	}
}

static __attribute__((noinline)) void
run_conv2d_dw_tcm(const struct conv2d_u32 *ap,
		  const int8_t *inp, const int8_t *flt, int8_t *dst,
		  const int32_t *bias, const int32_t *qparams,
		  uint32_t flt_elems, uint32_t in_row_stride, uint32_t out_row_stride,
		  int relu, int per_ch)
{
	uintptr_t tcm = (uintptr_t)APU_TCM_BASE;
	__asm__("" : "+r"(tcm));
	int16_t *F_tcm = (int16_t *)(tcm + 0x00000U);
	int16_t *F_packed = F_tcm + 0x2000U;
	int16_t *R_tcm = (int16_t *)(tcm + 0x08000U);
	int32_t *C_tcm = (int32_t *)(tcm + 0x18000U);
	int32_t *bias_tcm = (int32_t *)(tcm + 0x18400U);
	int32_t *qparam_tcm = (int32_t *)(tcm + 0x18800U);
	uint32_t in_c = ap->in_c, kh = ap->kh, kw = ap->kw;
	uint32_t in_h = ap->in_h, in_w = ap->in_w, out_h = ap->out_h, out_w = ap->out_w;
	uint32_t stride_h = ap->stride_h, stride_w = ap->stride_w;
	int32_t pad_top = (int32_t)ap->pad_top, pad_left = (int32_t)ap->pad_left;
	int32_t zp_in = ap->zp_in, zp_filt = ap->zp_filt;
	int32_t zp_out = ap->zp_out, mult = ap->mult, shift = ap->shift;
	uint32_t kw_ic = umul_u32(kw, in_c);
	int32_t slot_iy[25];
	const int16_t *r_rows[25];
	for (uint32_t k = 0; k < 25U; k++)
		slot_iy[k] = -999;

	int use_vec_dw = (kh == 3U && kw == 3U && in_c > 0U && (in_c & 31U) == 0U);
	if (!idma_is_tcm((uint32_t)(uintptr_t)flt) && flt_elems <= 8192U &&
	    flt_elems >= IDMA_MIN_BYTES) {
		int8_t *flt_raw = (int8_t *)F_tcm + 8192U;
		dma_copy_u8((uint8_t *)flt_raw, (const uint8_t *)flt, flt_elems);
		unpack_i8_sub_zp(flt_raw, F_tcm, flt_elems, zp_filt);
	} else {
		unpack_i8_sub_zp(flt, F_tcm, flt_elems, zp_filt);
	}
	if (kh == 3U && kw == 3U && !use_vec_dw) {
		for (uint32_t oc = 0; oc < in_c; oc++) {
			int16_t *fp = F_packed + umul_u32(oc, 9U);
			for (uint32_t k = 0; k < 9U; k++)
				fp[k] = F_tcm[umul_u32(k, in_c) + oc];
		}
	}
	if (bias && !idma_is_tcm((uint32_t)(uintptr_t)bias)) {
		dma_copy_u8((uint8_t *)bias_tcm, (const uint8_t *)bias, in_c << 2);
	} else {
		for (uint32_t oc = 0; oc < in_c; oc++)
			bias_tcm[oc] = bias ? bias[oc] : 0;
	}
	if (qparams) {
		if (!idma_is_tcm((uint32_t)(uintptr_t)qparams)) {
			dma_copy_u8((uint8_t *)qparam_tcm, (const uint8_t *)qparams, in_c << 3);
		} else {
			for (uint32_t oc = 0; oc < in_c; oc++) {
				qparam_tcm[oc * 2U + 0U] = qparams[oc * 2U + 0U];
				qparam_tcm[oc * 2U + 1U] = qparams[oc * 2U + 1U];
			}
		}
	}

	int use_out_dma = !idma_is_tcm((uint32_t)(uintptr_t)dst) &&
			  out_row_stride >= IDMA_MIN_BYTES && out_row_stride <= 0x5000U;
	int use_async_out_dma = use_out_dma && out_row_stride <= 0x2800U;
	int8_t *out_row_ping = (int8_t *)(tcm + 0x19000U);
	int8_t *out_row_pong = (int8_t *)(tcm + 0x1B800U);
	uint32_t out_idx = 0U;
	int out_dma_inflight = 0;

	for (uint32_t oy = 0; oy < out_h; oy++) {
		int8_t *out_row_cur = (use_async_out_dma && out_idx) ? out_row_pong : out_row_ping;
		int32_t iy0 = (int32_t)umul_u32(oy, stride_h) - pad_top;
		for (uint32_t ky = 0; ky < kh; ky++) {
			int32_t iy = iy0 + (int32_t)ky;
			if (iy < 0 || (uint32_t)iy >= in_h) {
				r_rows[ky] = NULL;
				continue;
			}
			uint32_t slot = udiv_u32((uint32_t)iy, kh);
			slot = (uint32_t)iy - umul_u32(slot, kh);
			int16_t *row_tcm = R_tcm + umul_u32(slot, in_row_stride);
			r_rows[ky] = row_tcm;
			if (slot_iy[slot] != iy) {
				slot_iy[slot] = iy;
				const int8_t *in_row = inp + umul_u32((uint32_t)iy, in_row_stride);
				if (!idma_is_tcm((uint32_t)(uintptr_t)inp) && in_row_stride >= IDMA_MIN_BYTES) {
					int8_t *raw_row = (int8_t *)row_tcm + in_row_stride;
					if (out_dma_inflight) {
						(void)idma_wait();
						out_dma_inflight = 0;
					}
					dma_copy_u8((uint8_t *)raw_row, (const uint8_t *)in_row, in_row_stride);
					unpack_i8_sub_zp(raw_row, row_tcm, in_row_stride, zp_in);
				} else {
					unpack_i8_sub_zp(in_row, row_tcm, in_row_stride, zp_in);
				}
			}
		}

		for (uint32_t ox = 0; ox < out_w; ox++) {
			int32_t ix0 = (int32_t)umul_u32(ox, stride_w) - pad_left;
			if (kh == 3U && kw == 3U && r_rows[0] && r_rows[1] && r_rows[2] &&
			    ix0 >= 0 && (uint32_t)(ix0 + 3) <= in_w) {
				uint32_t xoff = umul_u32((uint32_t)ix0, in_c);
				if (use_vec_dw) {
					for (uint32_t oc = 0; oc < in_c; oc += 32U) {
						tcm_vec_dw3x3_block32_asm(r_rows[0] + xoff + oc,
									  r_rows[1] + xoff + oc,
									  r_rows[2] + xoff + oc,
									  F_tcm + oc, C_tcm + oc, in_c << 1);
						for (uint32_t j = 0; j < 32U; j++)
							C_tcm[oc + j] += bias_tcm[oc + j];
					}
				} else {
					tcm_dw3x3_pixel_asm(r_rows[0] + xoff, r_rows[1] + xoff, r_rows[2] + xoff,
							    F_packed, bias_tcm, C_tcm, in_c);
				}
			} else {
				for (uint32_t oc = 0; oc < in_c; oc++)
					C_tcm[oc] = bias_tcm[oc];

				for (uint32_t ky = 0; ky < kh; ky++) {
					const int16_t *row_tcm = r_rows[ky];
					if (!row_tcm)
						continue;
					const int16_t *f_ky = F_tcm + umul_u32(ky, kw_ic);
					for (uint32_t kx = 0; kx < kw; kx++) {
						int32_t ix = ix0 + (int32_t)kx;
						if (ix < 0 || (uint32_t)ix >= in_w)
							continue;
						const int16_t *rp = row_tcm + umul_u32((uint32_t)ix, in_c);
						const int16_t *fp = f_ky + umul_u32(kx, in_c);
						uint32_t oc = 0;
						for (; oc + 4U <= in_c; oc += 4U) {
							C_tcm[oc + 0U] += hw_mul16s(rp[oc + 0U], fp[oc + 0U]);
							C_tcm[oc + 1U] += hw_mul16s(rp[oc + 1U], fp[oc + 1U]);
							C_tcm[oc + 2U] += hw_mul16s(rp[oc + 2U], fp[oc + 2U]);
							C_tcm[oc + 3U] += hw_mul16s(rp[oc + 3U], fp[oc + 3U]);
						}
						for (; oc < in_c; oc++)
							C_tcm[oc] += hw_mul16s(rp[oc], fp[oc]);
					}
				}
			}

			int8_t *dp = use_out_dma
				? (out_row_cur + umul_u32(ox, in_c))
				: (dst + umul_u32(oy, out_row_stride) + umul_u32(ox, in_c));
			if (per_ch)
				requant_row_i32_to_i8_per_ch(C_tcm, dp, in_c, qparam_tcm,
							     zp_out, mult, shift);
			else
				requant_row_i32_to_i8(C_tcm, dp, in_c, mult,
						      shift, zp_out, relu);
		}
		if (use_async_out_dma) {
			if (out_dma_inflight) {
				(void)idma_wait();
				out_dma_inflight = 0;
			}
			if (idma_start_1d((uint32_t)(uintptr_t)(dst + umul_u32(oy, out_row_stride)),
					  (uint32_t)(uintptr_t)out_row_cur, out_row_stride)) {
				out_dma_inflight = 1;
				out_idx ^= 1U;
			} else {
				mem_copy_u8((uint8_t *)(dst + umul_u32(oy, out_row_stride)),
					    (const uint8_t *)out_row_cur, out_row_stride);
			}
		} else if (use_out_dma) {
			dma_copy_u8((uint8_t *)(dst + umul_u32(oy, out_row_stride)),
				    (const uint8_t *)out_row_cur, out_row_stride);
		}
	}
	if (out_dma_inflight)
		(void)idma_wait();
}

static uint16_t run_conv2d_i8_core(const struct apu_conv2d_i8_args *args_in,
				   const int8_t *inp, const int8_t *flt, int8_t *dst,
				   const int32_t *bias, const int32_t *qparams, int depthwise)
{
	struct apu_conv2d_i8_args args = *args_in;
	int relu = (args.flags & APU_GEMM_FLAG_RELU) != 0;
	int per_ch = (args.flags & APU_GEMM_FLAG_PER_CHANNEL) != 0;

	if (!inp || !flt || !dst || (per_ch && !qparams))
		return 22;

	uint32_t out_ch = depthwise ? args.in_c : args.out_c;
	dcache_invalidate_range(inp, umul_u32(umul_u32(args.in_h, args.in_w), args.in_c));
	uint32_t flt_elems = umul_u32(umul_u32(args.kh, args.kw),
				      depthwise ? args.in_c : umul_u32(args.in_c, args.out_c));
	dcache_invalidate_range(flt, flt_elems);
	if (bias)
		dcache_invalidate_range(bias, out_ch << 2);
	if (qparams)
		dcache_invalidate_range(qparams, out_ch << 3);

	uint32_t in_row_stride = umul_u32(args.in_w, args.in_c);
	uint32_t out_row_stride = umul_u32(args.out_w, out_ch);
	uint32_t patch_k = umul_u32(umul_u32(args.kh, args.kw), args.in_c);
	int zp_ok = (args.zp_in >= -32640 && args.zp_in <= 32639 &&
		     args.zp_filt >= -32640 && args.zp_filt <= 32639);

	struct conv2d_u32 uargs = {
		.in_h = args.in_h,
		.in_w = args.in_w,
		.in_c = args.in_c,
		.out_h = args.out_h,
		.out_w = args.out_w,
		.out_c = args.out_c,
		.kh = args.kh,
		.kw = args.kw,
		.stride_h = args.stride_h,
		.stride_w = args.stride_w,
		.pad_top = args.pad_top,
		.pad_left = args.pad_left,
		.zp_in = args.zp_in,
		.zp_filt = args.zp_filt,
		.zp_out = args.zp_out,
		.mult = args.mult,
		.shift = args.shift,
	};

	if (!depthwise && zp_ok && patch_k > 0U && patch_k <= 2048U) {
		run_conv2d_dense_tcm(&uargs, inp, flt, dst, bias, qparams,
				     in_row_stride, patch_k, relu, per_ch);
	} else if (depthwise && zp_ok &&
		   umul_u32(args.kh, args.kw) <= 25U && args.in_c <= 256U &&
		   umul_u32(umul_u32(args.kh, args.kw), args.in_c) <= 16384U &&
		   umul_u32(args.kh, in_row_stride) <= 32768U) {
		run_conv2d_dw_tcm(&uargs, inp, flt, dst, bias, qparams,
				  flt_elems, in_row_stride, out_row_stride, relu, per_ch);
	} else {
		for (uint32_t oy = 0; oy < args.out_h; oy++) {
			int32_t iy0 = (int32_t)umul_u32(oy, args.stride_h) - (int32_t)args.pad_top;
			for (uint32_t ox = 0; ox < args.out_w; ox++) {
				int32_t ix0 = (int32_t)umul_u32(ox, args.stride_w) - (int32_t)args.pad_left;
				uint32_t dst_base = umul_u32(oy, out_row_stride) + umul_u32(ox, out_ch);

				for (uint32_t oc = 0; oc < out_ch; oc++) {
					int32_t acc = bias ? bias[oc] : 0;

					for (uint32_t ky = 0; ky < args.kh; ky++) {
						int32_t iy = iy0 + (int32_t)ky;
						if (iy < 0 || (uint32_t)iy >= args.in_h)
							continue;
						uint32_t in_y_off = umul_u32((uint32_t)iy, in_row_stride);

						for (uint32_t kx = 0; kx < args.kw; kx++) {
							int32_t ix = ix0 + (int32_t)kx;
							if (ix < 0 || (uint32_t)ix >= args.in_w)
								continue;
							uint32_t in_px = in_y_off + umul_u32((uint32_t)ix, args.in_c);

							if (depthwise) {
								uint32_t f_idx = umul_u32(umul_u32(ky, args.kw) + kx, args.in_c) + oc;
								int32_t a = (int32_t)inp[in_px + oc] - args.zp_in;
								int32_t b = (int32_t)flt[f_idx] - args.zp_filt;
								acc += zp_ok ? hw_mul16s(a, b) : mul_i32(a, b);
							} else {
								uint32_t f_base = umul_u32(oc, umul_u32(umul_u32(args.kh, args.kw), args.in_c)) +
										  umul_u32(umul_u32(ky, args.kw) + kx, args.in_c);
								for (uint32_t ic = 0; ic < args.in_c; ic++) {
									int32_t a = (int32_t)inp[in_px + ic] - args.zp_in;
									int32_t b = (int32_t)flt[f_base + ic] - args.zp_filt;
									acc += zp_ok ? hw_mul16s(a, b) : mul_i32(a, b);
								}
							}
						}
					}
					dst[dst_base + oc] = per_ch
						? requant_i32_to_i8_clamp(acc, qparams[oc * 2U], qparams[oc * 2U + 1U],
									  args.zp_out, args.mult, args.shift)
						: requant_i32_to_i8(acc, args.mult, args.shift, args.zp_out, relu);
				}
			}
		}
	}

	dcache_flush_range(dst, umul_u32(umul_u32(args.out_h, args.out_w), out_ch));
	return 0;
}

static uint16_t handle_cmd_conv2d_i8(const uint8_t *in, uint16_t size_in,
				     uint8_t *out, uint16_t max_out, uint16_t *actual_out,
				     const uint32_t *da, uint16_t count, int depthwise)
{
	struct apu_conv2d_i8_args args;
	if (size_in < sizeof(args) || count < 3)
		return 22;
	mem_copy_u8((uint8_t *)&args, in, sizeof(args));
	int per_ch = (args.flags & APU_GEMM_FLAG_PER_CHANNEL) != 0;
	uint32_t req_bos = 3U + (args.has_bias ? 1U : 0U) + (per_ch ? 1U : 0U);
	if (count < req_bos)
		return 22;

	const int8_t *inp = (const int8_t *)(uintptr_t)da[0];
	const int8_t *flt = (const int8_t *)(uintptr_t)da[1];
	int8_t *dst = (int8_t *)(uintptr_t)da[2];
	const int32_t *bias = args.has_bias ? (const int32_t *)(uintptr_t)da[3] : NULL;
	const int32_t *qparams = per_ch ? (const int32_t *)(uintptr_t)da[args.has_bias ? 4 : 3] : NULL;
	uint32_t t0 = read_ccount();

	uint16_t rc = run_conv2d_i8_core(&args, inp, flt, dst, bias, qparams, depthwise);
	if (rc != 0U)
		return rc;

	uint32_t t1 = read_ccount();
	if (max_out >= sizeof(struct apu_gemm_i8_reply)) {
		struct apu_gemm_i8_reply rep = {
			.cycles = t1 - t0,
			.status = 0,
		};
		mem_copy_u8(out, (const uint8_t *)&rep, sizeof(rep));
		*actual_out = (uint16_t)sizeof(rep);
	}
	return 0;
}

static uint16_t handle_cmd_vec_f32(const uint8_t *in, uint16_t size_in,
				   uint8_t *out, uint16_t max_out, uint16_t *actual_out,
				   const uint32_t *da, uint16_t count)
{
	struct apu_vec_op_f32_args args;
	if (size_in < sizeof(args) || count < 2)
		return 22;
	mem_copy_u8((uint8_t *)&args, in, sizeof(args));

	const uint32_t *A = (const uint32_t *)(uintptr_t)da[0];
	const uint32_t *B = (count >= 3) ? (const uint32_t *)(uintptr_t)da[1] : NULL;
	uint32_t *C = (uint32_t *)(uintptr_t)da[(count >= 3) ? 2 : 1];
	uint32_t n = args.count;
	uint32_t t0 = read_ccount();

	dcache_invalidate_range(A, n << 2);
	if (B) dcache_invalidate_range(B, n << 2);

	if (args.op == APU_VEC_ADD && B) {
		for (uint32_t i = 0; i < n; i++)
			C[i] = f32_add_bits(A[i], B[i]);
	} else if (args.op == APU_VEC_MUL && B) {
		for (uint32_t i = 0; i < n; i++)
			C[i] = f32_mul_bits(A[i], B[i]);
	} else if (args.op == APU_VEC_RELU) {
		for (uint32_t i = 0; i < n; i++)
			C[i] = f32_is_neg(A[i]) ? 0U : A[i];
	} else if (args.op == APU_VEC_SIGMOID) {
		const uint32_t one = 0x3f800000U;
		for (uint32_t i = 0; i < n; i++) {
			uint32_t neg_x = A[i] ^ 0x80000000U;
			uint32_t denom = f32_add_bits(one, f32_exp_bits(neg_x));
			C[i] = f32_div_bits(one, denom);
		}
	} else if (args.op == APU_VEC_SOFTMAX && n > 0U) {
		uint32_t mx = A[0];
		uint32_t sum = 0U;
		for (uint32_t i = 1; i < n; i++)
			if (f32_gt_bits(A[i], mx))
				mx = A[i];
		uint32_t neg_mx = mx ^ 0x80000000U;
		for (uint32_t i = 0; i < n; i++) {
			uint32_t e = f32_exp_bits(f32_add_bits(A[i], neg_mx));
			C[i] = e;
			sum = f32_add_bits(sum, e);
		}
		for (uint32_t i = 0; i < n; i++)
			C[i] = f32_div_bits(C[i], sum);
	} else {
		return 22;
	}

	dcache_flush_range(C, n << 2);

	uint32_t t1 = read_ccount();
	if (max_out >= sizeof(struct apu_gemm_i8_reply)) {
		struct apu_gemm_i8_reply rep = {
			.cycles = t1 - t0,
			.status = 0,
		};
		mem_copy_u8(out, (const uint8_t *)&rep, sizeof(rep));
		*actual_out = (uint16_t)sizeof(rep);
	}
	return 0;
}

static uint16_t run_avgpool_i8_core(const struct apu_avgpool_i8_args *args,
				    const int8_t *inp, int8_t *dst)
{
	if (!inp || !dst || args->in_c == 0U)
		return 22;

	uint32_t in_row_stride = umul_u32(args->in_w, args->in_c);
	uint32_t out_row_stride = umul_u32(args->out_w, args->in_c);
	dcache_invalidate_range(inp, umul_u32(args->in_h, in_row_stride));

	for (uint32_t oy = 0; oy < args->out_h; oy++) {
		int32_t iy0 = (int32_t)umul_u32(oy, args->stride_h) - (int32_t)args->pad_top;
		for (uint32_t ox = 0; ox < args->out_w; ox++) {
			int32_t ix0 = (int32_t)umul_u32(ox, args->stride_w) - (int32_t)args->pad_left;
			int8_t *dp = dst + umul_u32(oy, out_row_stride) + umul_u32(ox, args->in_c);

			for (uint32_t c = 0; c < args->in_c; c++) {
				int32_t acc = 0;
				uint32_t cnt = 0U;
				for (uint32_t ky = 0; ky < args->kh; ky++) {
					int32_t iy = iy0 + (int32_t)ky;
					if (iy < 0 || (uint32_t)iy >= args->in_h)
						continue;
					uint32_t row_off = umul_u32((uint32_t)iy, in_row_stride) + c;
					for (uint32_t kx = 0; kx < args->kw; kx++) {
						int32_t ix = ix0 + (int32_t)kx;
						if (ix < 0 || (uint32_t)ix >= args->in_w)
							continue;
						acc += (int32_t)inp[row_off + umul_u32((uint32_t)ix, args->in_c)];
						cnt++;
					}
				}
				if (cnt == 0U)
					return 22;
				uint32_t half = cnt >> 1;
				int32_t val;
				if (args->zp_in == args->zp_out && args->mult == 0) {
					val = (acc >= 0)
						? (int32_t)udiv_u32((uint32_t)acc + half, cnt)
						: -(int32_t)udiv_u32((uint32_t)(-acc) + half, cnt);
					if (val < args->act_min)
						val = args->act_min;
					else if (val > args->act_max)
						val = args->act_max;
				} else {
					int32_t sub = acc - (int32_t)mul_i32((int32_t)cnt, args->zp_in);
					int32_t avg_sub = (sub >= 0)
						? (int32_t)udiv_u32((uint32_t)sub + half, cnt)
						: -(int32_t)udiv_u32((uint32_t)(-sub) + half, cnt);
					val = (int32_t)requant_i32_to_i8_clamp(
						avg_sub, args->mult, args->shift,
						args->zp_out, args->act_min, args->act_max);
				}
				dp[c] = (int8_t)val;
			}
		}
	}

	dcache_flush_range(dst, umul_u32(args->out_h, out_row_stride));
	return 0;
}

static uint16_t run_shift_concat_i8_core(const struct apu_shift_concat_i8_args *args,
					 const uint8_t *src, uint8_t *dst)
{
	if (!src || !dst || args->new_rows > args->total_rows)
		return 22;

	uint32_t keep_bytes = umul_u32(args->total_rows - args->new_rows, args->row_bytes);
	uint32_t new_bytes = umul_u32(args->new_rows, args->row_bytes);
	uint32_t total_bytes = keep_bytes + new_bytes;

	dcache_invalidate_range(src, new_bytes);
	dcache_invalidate_range(dst, total_bytes);

	/* Forward word/byte copy is safe when overlapping (dst < dst + new_bytes) */
	if (keep_bytes > 0U && new_bytes > 0U) {
		uint32_t i = 0U;
		if ((((uintptr_t)dst | (uintptr_t)new_bytes) & 3U) == 0U) {
			uint32_t *d32 = (uint32_t *)dst;
			const uint32_t *s32 = (const uint32_t *)(dst + new_bytes);
			uint32_t words = keep_bytes >> 2;
			for (; i < words; i++)
				d32[i] = s32[i];
			i <<= 2;
		}
		for (; i < keep_bytes; i++)
			dst[i] = dst[i + new_bytes];
	}
	if (new_bytes > 0U)
		mem_copy_u8(dst + keep_bytes, src, new_bytes);

	dcache_flush_range(dst, total_bytes);
	return 0;
}

static const void *graph_ptr_ro(const uint32_t *da, const uint32_t *sz, uint16_t count,
				uint8_t bo_idx, uint32_t off)
{
	if (bo_idx == APU_GRAPH_BO_NONE)
		return NULL;
	if ((uint16_t)bo_idx >= count || off >= sz[bo_idx])
		return (const void *)(uintptr_t)1U;
	return (const void *)(uintptr_t)(da[bo_idx] + off);
}

static void *graph_ptr_rw(const uint32_t *da, const uint32_t *sz, uint16_t count,
			  uint8_t bo_idx, uint32_t off)
{
	if (bo_idx == APU_GRAPH_BO_NONE || (uint16_t)bo_idx >= count || off >= sz[bo_idx])
		return NULL;
	return (void *)(uintptr_t)(da[bo_idx] + off);
}

static uint16_t handle_cmd_exec_graph(const uint8_t *in, uint16_t size_in,
				      uint8_t *out, uint16_t max_out, uint16_t *actual_out,
				      const uint32_t *da, const uint32_t *sz, uint16_t count)
{
	struct apu_graph_args args;
	if (size_in < sizeof(args) || count < 2)
		return 22;
	mem_copy_u8((uint8_t *)&args, in, sizeof(args));
	if (args.num_steps == 0U || sz[0] < umul_u32(args.num_steps, (uint32_t)sizeof(struct apu_graph_step)))
		return 22;

	const struct apu_graph_step *steps = (const struct apu_graph_step *)(uintptr_t)da[0];
	dcache_invalidate_range(steps, umul_u32(args.num_steps, (uint32_t)sizeof(struct apu_graph_step)));

	uint32_t eff_da[16];
	uint32_t eff_sz[16];
	uint16_t copy_n = (count <= 16U) ? count : 16U;
	for (uint16_t k = 0; k < copy_n; k++) {
		eff_da[k] = da[k];
		eff_sz[k] = sz[k];
	}

	int use_tcm_pp = ((args.flags & APU_GRAPH_FLAG_TCM_PINGPONG) != 0U) &&
			 (count >= 4U && count <= 16U) &&
			 (sz[2] <= 0x10000U && sz[3] <= 0x10000U);
	uint8_t last_c_bo = 0xffU;

	uint32_t t0 = read_ccount();

	if (use_tcm_pp) {
		eff_da[2] = APU_TCM_BASE + 0x20000U;
		eff_da[3] = APU_TCM_BASE + 0x30000U;
		struct apu_graph_step st0;
		mem_copy_u8((uint8_t *)&st0, (const uint8_t *)&steps[0], sizeof(st0));
		if (st0.a_bo == 2U || st0.a_bo == 3U) {
			dcache_invalidate_range((const void *)(uintptr_t)da[st0.a_bo], sz[st0.a_bo]);
			dma_copy_u8((uint8_t *)(uintptr_t)eff_da[st0.a_bo],
				    (const uint8_t *)(uintptr_t)da[st0.a_bo], sz[st0.a_bo]);
		}
	}

	for (uint32_t i = 0; i < args.num_steps; i++) {
		struct apu_graph_step st;
		mem_copy_u8((uint8_t *)&st, (const uint8_t *)&steps[i], sizeof(st));

		const void *a = graph_ptr_ro(eff_da, eff_sz, count, st.a_bo, st.a_off);
		const void *b = graph_ptr_ro(eff_da, eff_sz, count, st.b_bo, st.b_off);
		void *c = graph_ptr_rw(eff_da, eff_sz, count, st.c_bo, st.c_off);
		const void *bias = graph_ptr_ro(eff_da, eff_sz, count, st.bias_bo, st.bias_off);
		const void *qp = graph_ptr_ro(eff_da, eff_sz, count, st.qparams_bo, st.qparams_off);
		if (a == (const void *)(uintptr_t)1U || b == (const void *)(uintptr_t)1U ||
		    bias == (const void *)(uintptr_t)1U || qp == (const void *)(uintptr_t)1U || !c)
			return 22;

		uint16_t rc = 22;
		if (st.op == APU_GRAPH_OP_GEMM_I8) {
			rc = run_gemm_i8_core(&st.u.gemm, (const int8_t *)a, (const int8_t *)b,
					      c, (const int32_t *)bias, (const int32_t *)qp);
		} else if (st.op == APU_GRAPH_OP_CONV2D_I8) {
			rc = run_conv2d_i8_core(&st.u.conv, (const int8_t *)a, (const int8_t *)b,
						(int8_t *)c, (const int32_t *)bias, (const int32_t *)qp, 0);
		} else if (st.op == APU_GRAPH_OP_DEPTHWISE_CONV2D_I8) {
			rc = run_conv2d_i8_core(&st.u.conv, (const int8_t *)a, (const int8_t *)b,
						(int8_t *)c, (const int32_t *)bias, (const int32_t *)qp, 1);
		} else if (st.op == APU_GRAPH_OP_AVGPOOL_I8) {
			rc = run_avgpool_i8_core(&st.u.avgpool, (const int8_t *)a, (int8_t *)c);
		} else if (st.op == APU_GRAPH_OP_SHIFT_CONCAT_I8) {
			rc = run_shift_concat_i8_core(&st.u.shift_concat, (const uint8_t *)a, (uint8_t *)c);
		} else {
			return 95;
		}
		if (rc != 0U)
			return rc;
		last_c_bo = st.c_bo;
	}

	if (use_tcm_pp && (last_c_bo == 2U || last_c_bo == 3U)) {
		dma_copy_u8((uint8_t *)(uintptr_t)da[last_c_bo],
			    (const uint8_t *)(uintptr_t)eff_da[last_c_bo], sz[last_c_bo]);
		dcache_flush_range((const void *)(uintptr_t)da[last_c_bo], sz[last_c_bo]);
	}

	uint32_t t1 = read_ccount();
	if (max_out >= sizeof(struct apu_gemm_i8_reply)) {
		struct apu_gemm_i8_reply rep = {
			.cycles = t1 - t0,
			.status = 0,
		};
		mem_copy_u8(out, (const uint8_t *)&rep, sizeof(rep));
		*actual_out = (uint16_t)sizeof(rep);
	}
	return 0;
}

struct apu_tcm_cmd_ctx {
	const uint8_t *in;
	uint16_t size_in;
	uint8_t *out;
	uint16_t max_out;
	uint16_t *actual_out;
	const uint32_t *da;
	const uint32_t *sz;
	uint16_t count;
	int depthwise;
};

static uint32_t tramp_gemm_i8(void *p)
{
	struct apu_tcm_cmd_ctx *c = (struct apu_tcm_cmd_ctx *)p;
	return (uint32_t)handle_cmd_gemm_i8(c->in, c->size_in, c->out, c->max_out,
					     c->actual_out, c->da, c->count);
}

static uint32_t tramp_conv2d_i8(void *p)
{
	struct apu_tcm_cmd_ctx *c = (struct apu_tcm_cmd_ctx *)p;
	return (uint32_t)handle_cmd_conv2d_i8(c->in, c->size_in, c->out, c->max_out,
					       c->actual_out, c->da, c->count, c->depthwise);
}

static uint32_t tramp_exec_graph(void *p)
{
	struct apu_tcm_cmd_ctx *c = (struct apu_tcm_cmd_ctx *)p;
	return (uint32_t)handle_cmd_exec_graph(c->in, c->size_in, c->out, c->max_out,
					       c->actual_out, c->da, c->sz, c->count);
}

void apu_handle_rpmsg(uint32_t src, uint32_t dst, const void *data, uint16_t len)
{
	uint8_t reply_buf[RPMSG_MAX_DATA];
	const struct apu_dev_request *req = (const struct apu_dev_request *)data;
	struct apu_dev_request *rep = (struct apu_dev_request *)reply_buf;

	if (len < sizeof(*req))
		return;

	uint16_t size_in = req->size_in;
	uint16_t size_out = req->size_out;
	uint16_t count = req->count;
	uint32_t expected_hdr = (uint32_t)sizeof(*req) + (uint32_t)size_in +
				(uint32_t)size_out + ((uint32_t)count * 8U);

	rep->id = req->id;
	rep->cmd = req->cmd;
	rep->size_in = size_in;
	rep->size_out = 0;
	rep->count = 0;

	if (len < expected_hdr || sizeof(*rep) + size_in + size_out > RPMSG_MAX_DATA) {
		rep->result = 22;
		rpmsg_send_msg(dst, src, rep, (uint16_t)sizeof(*rep));
		return;
	}

	const uint8_t *in_ptr = req->data;
	uint8_t *out_ptr = rep->data + size_in;
	const uint32_t *da = (const uint32_t *)(req->data + size_in + size_out);
	const uint32_t *sz = da + count;
	uint16_t actual_out = 0;
	uint16_t res = 95; /* EOPNOTSUPP */

	struct apu_tcm_cmd_ctx ctx = {
		.in = in_ptr,
		.size_in = size_in,
		.out = out_ptr,
		.max_out = size_out,
		.actual_out = &actual_out,
		.da = da,
		.sz = sz,
		.count = count,
		.depthwise = 0,
	};

	switch (req->cmd) {
	case APU_CMD_INFO:
		res = handle_cmd_info(out_ptr, size_out, &actual_out);
		break;
	case APU_CMD_COPY_INLINE:
		if (size_in <= size_out) {
			mem_copy_u8(out_ptr, in_ptr, size_in);
			actual_out = size_in;
			res = 0;
		} else {
			res = 22;
		}
		break;
	case APU_CMD_COPY_SHARED:
		res = handle_cmd_copy_shared(da, sz, count);
		break;
	case APU_CMD_FILL:
		if (size_in >= 1U) {
			uint8_t v = in_ptr[0];
			if (count >= 1U) {
				mem_fill_u8((uint8_t *)(uintptr_t)da[0], v, sz[0]);
				dcache_flush_range((const void *)(uintptr_t)da[0], sz[0]);
				res = 0;
			} else if (size_out > 0U) {
				mem_fill_u8(out_ptr, v, size_out);
				actual_out = size_out;
				res = 0;
			}
		} else {
			res = 22;
		}
		break;
	case APU_CMD_GEMM_I8:
		res = (uint16_t)apu_call_on_stack(APU_TCM_STACK_TOP, tramp_gemm_i8, &ctx);
		break;
	case APU_CMD_GEMM_F32:
		res = handle_cmd_gemm_f32(in_ptr, size_in, out_ptr, size_out, &actual_out, da, count);
		break;
	case APU_CMD_CONV2D_I8:
		ctx.depthwise = 0;
		res = (uint16_t)apu_call_on_stack(APU_TCM_STACK_TOP, tramp_conv2d_i8, &ctx);
		break;
	case APU_CMD_DEPTHWISE_CONV2D_I8:
		ctx.depthwise = 1;
		res = (uint16_t)apu_call_on_stack(APU_TCM_STACK_TOP, tramp_conv2d_i8, &ctx);
		break;
	case APU_CMD_VEC_OP_F32:
		res = handle_cmd_vec_f32(in_ptr, size_in, out_ptr, size_out, &actual_out, da, count);
		break;
	case APU_CMD_EXEC_GRAPH:
		res = (uint16_t)apu_call_on_stack(APU_TCM_STACK_TOP, tramp_exec_graph, &ctx);
		break;
	default:
		res = 95;
		break;
	}

	rep->result = res;
	rep->size_out = actual_out;
	jobs_done++;

	/* Kernel reads reply data starting at hdr->data + job->size_in! */
	uint16_t rep_len = (uint16_t)(sizeof(*rep) + size_in + actual_out);
	rpmsg_send_msg(dst, src, rep, rep_len);
}
