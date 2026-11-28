#include "ops.h"
#include "apu_config.h"
#include "apu_cmd.h"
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

static uint32_t udiv_u32(uint32_t num, uint32_t den)
{
	if (den == 0U)
		return 0U;
	uint32_t q = 0U, r = 0U;
	for (int i = 31; i >= 0; i--) {
		r = (r << 1) | ((num >> i) & 1U);
		if (r >= den) {
			r -= den;
			q |= (1U << i);
		}
	}
	return q;
}

static inline int8_t requant_i32_to_i8(int32_t acc, int32_t mult, int32_t shift,
				       int32_t zp_out, int relu)
{
	int64_t prod = mul_i64(acc, mult);
	int32_t total_shift = 31 + shift;
	int64_t half = ((int64_t)1) << (total_shift - 1);
	int64_t scaled;
	int32_t val;

	if (prod >= 0)
		scaled = (prod + half) >> total_shift;
	else
		scaled = -(((-prod) + half) >> total_shift);

	val = (int32_t)scaled + zp_out;
	if (relu)
		val = hw_max_i32(val, zp_out);
	val = hw_max_i32(val, -128);
	val = hw_min_i32(val, 127);
	return (int8_t)val;
}

static inline int8_t requant_i32_to_i8_clamp(int32_t acc, int32_t mult, int32_t rshift,
					     int32_t zp_out, int32_t act_min, int32_t act_max)
{
	int64_t prod;
	int32_t total_shift;
	int64_t half;
	int64_t scaled;
	int32_t val;

	if (rshift < 0) {
		int32_t lshift = -rshift;
		if (lshift > 30)
			lshift = 30;
		acc = (int32_t)((uint32_t)acc << lshift);
		rshift = 0;
	}
	total_shift = 31 + rshift;
	if (total_shift >= 63) {
		val = zp_out;
	} else {
		prod = mul_i64(acc, mult);
		half = ((int64_t)1) << (total_shift - 1);
		if (prod >= 0)
			scaled = (prod + half) >> total_shift;
		else
			scaled = -(((-prod) + half) >> total_shift);
		val = (int32_t)scaled + zp_out;
	}
	val = hw_max_i32(val, act_min);
	val = hw_min_i32(val, act_max);
	return (int8_t)val;
}

static __attribute__((noinline)) int8_t
requant_one_i8_clamp(int32_t acc, int32_t mult, int32_t rshift,
		     int32_t zp_out, int32_t act_min, int32_t act_max)
{
	return requant_i32_to_i8_clamp(acc, mult, rshift, zp_out, act_min, act_max);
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
		mem_copy_u8(p + half, p, half);
		dcache_flush_range(p + half, half);
		return 0;
	} else if (count >= 2 && sz[0] <= sz[1]) {
		const uint8_t *src = (const uint8_t *)(uintptr_t)da[0];
		uint8_t *dst = (uint8_t *)(uintptr_t)da[1];
		dcache_invalidate_range(src, sz[0]);
		mem_copy_u8(dst, src, sz[0]);
		dcache_flush_range(dst, sz[0]);
		return 0;
	}
	return 22;
}

static inline void unpack_i8_sub_zp(const int8_t *src, int16_t *dst, uint32_t len, int32_t zp)
{
	uint32_t i = 0;
	if (((uintptr_t)src & 3U) == 0U) {
		const uint32_t *s32 = (const uint32_t *)src;
		for (; i + 4U <= len; i += 4U) {
			uint32_t w = *s32++;
			dst[i + 0U] = (int16_t)((int32_t)(int8_t)(uint8_t)w - zp);
			dst[i + 1U] = (int16_t)((int32_t)(int8_t)(uint8_t)(w >> 8) - zp);
			dst[i + 2U] = (int16_t)((int32_t)(int8_t)(uint8_t)(w >> 16) - zp);
			dst[i + 3U] = (int16_t)((int32_t)(int8_t)(uint8_t)(w >> 24) - zp);
		}
	}
	for (; i < len; i++)
		dst[i] = (int16_t)((int32_t)src[i] - zp);
}

static inline void requant_row_i32_to_i8(const int32_t *src, int8_t *dst, uint32_t len,
					 int32_t mult, int32_t shift, int32_t zp_out, int relu)
{
	uint32_t c = 0;
	if (((uintptr_t)dst & 3U) == 0U) {
		uint32_t *d32 = (uint32_t *)dst;
		for (; c + 4U <= len; c += 4U) {
			uint32_t b0 = (uint8_t)requant_i32_to_i8(src[c + 0U], mult, shift, zp_out, relu);
			uint32_t b1 = (uint8_t)requant_i32_to_i8(src[c + 1U], mult, shift, zp_out, relu);
			uint32_t b2 = (uint8_t)requant_i32_to_i8(src[c + 2U], mult, shift, zp_out, relu);
			uint32_t b3 = (uint8_t)requant_i32_to_i8(src[c + 3U], mult, shift, zp_out, relu);
			*d32++ = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
		}
	}
	for (; c < len; c++)
		dst[c] = requant_i32_to_i8(src[c], mult, shift, zp_out, relu);
}

static inline void requant_row_i32_to_i8_per_ch(const int32_t *src, int8_t *dst, uint32_t len,
						const int32_t *qparams, int32_t zp_out,
						int32_t act_min, int32_t act_max)
{
	uint32_t c = 0;
	if (((uintptr_t)dst & 3U) == 0U) {
		uint32_t *d32 = (uint32_t *)dst;
		for (; c + 4U <= len; c += 4U) {
			uint32_t q = c << 1;
			uint32_t b0 = (uint8_t)requant_one_i8_clamp(src[c + 0U], qparams[q + 0U], qparams[q + 1U], zp_out, act_min, act_max);
			uint32_t b1 = (uint8_t)requant_one_i8_clamp(src[c + 1U], qparams[q + 2U], qparams[q + 3U], zp_out, act_min, act_max);
			uint32_t b2 = (uint8_t)requant_one_i8_clamp(src[c + 2U], qparams[q + 4U], qparams[q + 5U], zp_out, act_min, act_max);
			uint32_t b3 = (uint8_t)requant_one_i8_clamp(src[c + 3U], qparams[q + 6U], qparams[q + 7U], zp_out, act_min, act_max);
			*d32++ = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
		}
	}
	for (; c < len; c++) {
		uint32_t q = c << 1;
		dst[c] = requant_one_i8_clamp(src[c], qparams[q], qparams[q + 1U], zp_out, act_min, act_max);
	}
}

/*
 * Zero-spill 2x2 signed int16 TCM micro-kernel (fits completely in call0 GPRs,
 * keeping all inner-loop loads in 1-cycle TCM with zero DRAM stack traffic).
 */
static __attribute__((noinline)) void
tcm_dot_2x2(const int16_t *a0, const int16_t *a1,
	    const int16_t *b0, const int16_t *b1,
	    uint32_t bk, int32_t *cr0, int32_t *cr1)
{
	int32_t acc00 = cr0[0];
	int32_t acc01 = cr0[1];
	int32_t acc10 = cr1[0];
	int32_t acc11 = cr1[1];
	const int16_t *a0_end4 = a0 + (bk & ~3U);
	const int16_t *a0_end = a0 + bk;

	while (a0 < a0_end4) {
		int32_t va0 = a0[0], va1 = a1[0], vb0 = b0[0], vb1 = b1[0];
		acc00 += hw_mul16s(va0, vb0);
		acc10 += hw_mul16s(va1, vb0);
		acc01 += hw_mul16s(va0, vb1);
		acc11 += hw_mul16s(va1, vb1);

		va0 = a0[1]; va1 = a1[1]; vb0 = b0[1]; vb1 = b1[1];
		acc00 += hw_mul16s(va0, vb0);
		acc10 += hw_mul16s(va1, vb0);
		acc01 += hw_mul16s(va0, vb1);
		acc11 += hw_mul16s(va1, vb1);

		va0 = a0[2]; va1 = a1[2]; vb0 = b0[2]; vb1 = b1[2];
		acc00 += hw_mul16s(va0, vb0);
		acc10 += hw_mul16s(va1, vb0);
		acc01 += hw_mul16s(va0, vb1);
		acc11 += hw_mul16s(va1, vb1);

		va0 = a0[3]; va1 = a1[3]; vb0 = b0[3]; vb1 = b1[3];
		acc00 += hw_mul16s(va0, vb0);
		acc10 += hw_mul16s(va1, vb0);
		acc01 += hw_mul16s(va0, vb1);
		acc11 += hw_mul16s(va1, vb1);

		a0 += 4;
		a1 += 4;
		b0 += 4;
		b1 += 4;
	}
	while (a0 < a0_end) {
		int32_t va0 = *a0++;
		int32_t va1 = *a1++;
		int32_t vb0 = *b0++;
		int32_t vb1 = *b1++;
		acc00 += hw_mul16s(va0, vb0);
		acc10 += hw_mul16s(va1, vb0);
		acc01 += hw_mul16s(va0, vb1);
		acc11 += hw_mul16s(va1, vb1);
	}
	cr0[0] = acc00;
	cr0[1] = acc01;
	cr1[0] = acc10;
	cr1[1] = acc11;
}

static __attribute__((noinline)) int32_t
tcm_dot_1x1(const int16_t *ap, const int16_t *bp, uint32_t bk, int32_t acc)
{
	const int16_t *ap_end = ap + bk;
	while (ap < ap_end)
		acc += hw_mul16s(*ap++, *bp++);
	return acc;
}

/* TCM tile helper: 2x2 zero-spill signed int16 dot-product accumulate C[r,c] += A[r,:] . B[c,:] */
static void gemm_i16_tcm_accum(const int16_t *A_tcm, const int16_t *B_tcm,
			       int32_t *C_tcm, uint32_t bm, uint32_t bn, uint32_t bk)
{
	uint32_t r = 0;
	for (; r + 2U <= bm; r += 2U) {
		const int16_t *a0p = A_tcm + umul_u32(r, bk);
		const int16_t *a1p = a0p + bk;
		int32_t *cr0 = C_tcm + umul_u32(r, bn);
		int32_t *cr1 = cr0 + bn;

		uint32_t c = 0;
		for (; c + 2U <= bn; c += 2U) {
			const int16_t *b0p = B_tcm + umul_u32(c, bk);
			tcm_dot_2x2(a0p, a1p, b0p, b0p + bk, bk, cr0 + c, cr1 + c);
		}
		for (; c < bn; c++) {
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

static void pack_B_tcm_tile(const int8_t *B, int16_t *B_tcm,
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
				bt[0] = (int16_t)((int32_t)(int8_t)(uint8_t)w - zp_b);
				bt += bk;
				bt[0] = (int16_t)((int32_t)(int8_t)(uint8_t)(w >> 8) - zp_b);
				bt += bk;
				bt[0] = (int16_t)((int32_t)(int8_t)(uint8_t)(w >> 16) - zp_b);
				bt += bk;
				bt[0] = (int16_t)((int32_t)(int8_t)(uint8_t)(w >> 24) - zp_b);
				bt += bk;
			}
		}
		for (; c < bn; c++) {
			*bt = (int16_t)((int32_t)br[c] - zp_b);
			bt += bk;
		}
	}
}

static void store_C_tcm_tile(const int32_t *C_tcm, void *C_void,
			     uint32_t m0, uint32_t bm, uint32_t n0, uint32_t bn,
			     uint32_t n, const int32_t *qparam_tcm,
			     const struct apu_gemm_i8_args *args,
			     int out_i32, int per_ch, int relu)
{
	if (out_i32) {
		int32_t *C = (int32_t *)C_void;
		for (uint32_t r = 0; r < bm; r++) {
			const int32_t *cr = C_tcm + umul_u32(r, bn);
			int32_t *cd = C + umul_u32(m0 + r, n) + n0;
			for (uint32_t c = 0; c < bn; c++) {
				int32_t acc = cr[c];
				if (relu)
					acc = hw_max_i32(acc, 0);
				cd[c] = acc;
			}
		}
	} else {
		int8_t *C = (int8_t *)C_void;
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
		/* Scratch strictly within lower 120 KiB [0x00000..0x1DFFF] so [0x1E000..0x1FFFF] stack + upper 128 KiB ping-pong stay untouched */
		enum { TM = 32U, TN = 32U, TK = 256U };
		int16_t *A_tcm = (int16_t *)(uintptr_t)(APU_TCM_BASE + 0x00000U);
		int16_t *B_tcm = (int16_t *)(uintptr_t)(APU_TCM_BASE + 0x04000U);
		int32_t *C_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x08000U);
		int32_t *bias_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x09000U);
		int32_t *qparam_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x09400U);

		if (k <= TK) {
			/* Outer-N hoists B/bias/qparams unpack once per N-tile across all M-tiles */
			for (uint32_t n0 = 0; n0 < n; n0 += TN) {
				uint32_t bn = (n - n0 < TN) ? (n - n0) : TN;
				for (uint32_t c = 0; c < bn; c++) {
					bias_tcm[c] = bias ? bias[n0 + c] : 0;
					if (qparams) {
						qparam_tcm[c * 2U + 0U] = qparams[(n0 + c) * 2U + 0U];
						qparam_tcm[c * 2U + 1U] = qparams[(n0 + c) * 2U + 1U];
					}
				}
				pack_B_tcm_tile(B, B_tcm, 0U, k, n0, bn, n, args->zp_b);

				for (uint32_t m0 = 0; m0 < m; m0 += TM) {
					uint32_t bm = (m - m0 < TM) ? (m - m0) : TM;
					for (uint32_t r = 0; r < bm; r++) {
						int32_t *cr = C_tcm + umul_u32(r, bn);
						const int8_t *ar = A + umul_u32(m0 + r, k);
						int16_t *at = A_tcm + umul_u32(r, k);
						for (uint32_t c = 0; c < bn; c++)
							cr[c] = bias_tcm[c];
						unpack_i8_sub_zp(ar, at, k, args->zp_a);
					}
					gemm_i16_tcm_accum(A_tcm, B_tcm, C_tcm, bm, bn, k);
					store_C_tcm_tile(C_tcm, C_void, m0, bm, n0, bn, n,
							 qparam_tcm, args, out_i32, per_ch, relu);
				}
			}
		} else {
			for (uint32_t m0 = 0; m0 < m; m0 += TM) {
				uint32_t bm = (m - m0 < TM) ? (m - m0) : TM;
				for (uint32_t n0 = 0; n0 < n; n0 += TN) {
					uint32_t bn = (n - n0 < TN) ? (n - n0) : TN;

					for (uint32_t c = 0; c < bn; c++) {
						bias_tcm[c] = bias ? bias[n0 + c] : 0;
						if (qparams) {
							qparam_tcm[c * 2U + 0U] = qparams[(n0 + c) * 2U + 0U];
							qparam_tcm[c * 2U + 1U] = qparams[(n0 + c) * 2U + 1U];
						}
					}
					for (uint32_t r = 0; r < bm; r++) {
						int32_t *cr = C_tcm + umul_u32(r, bn);
						for (uint32_t c = 0; c < bn; c++)
							cr[c] = bias_tcm[c];
					}

					for (uint32_t k0 = 0; k0 < k; k0 += TK) {
						uint32_t bk = (k - k0 < TK) ? (k - k0) : TK;

						for (uint32_t r = 0; r < bm; r++) {
							const int8_t *ar = A + umul_u32(m0 + r, k) + k0;
							int16_t *at = A_tcm + umul_u32(r, bk);
							unpack_i8_sub_zp(ar, at, bk, args->zp_a);
						}
						pack_B_tcm_tile(B, B_tcm, k0, bk, n0, bn, n, args->zp_b);
						gemm_i16_tcm_accum(A_tcm, B_tcm, C_tcm, bm, bn, bk);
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

	if (!depthwise && zp_ok && patch_k > 0U && patch_k <= 2048U) {
		uint32_t toc_max = udiv_u32(32768U, patch_k);
		if (toc_max > 32U)
			toc_max = 32U;
		if (toc_max == 0U)
			toc_max = 1U;
		uint32_t bp_max = udiv_u32(8192U, patch_k);
		if (bp_max > 32U)
			bp_max = 32U;
		if (bp_max == 0U)
			bp_max = 1U;

		int16_t *F_tcm = (int16_t *)(uintptr_t)(APU_TCM_BASE + 0x00000U);
		int16_t *P_tcm = (int16_t *)(uintptr_t)(APU_TCM_BASE + 0x10000U);
		int32_t *C_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x14000U);
		int32_t *bias_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x15000U);
		int32_t *qparam_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x15400U);
		uint32_t total_pix = umul_u32(args.out_h, args.out_w);
		uint32_t kw_ic = umul_u32(args.kw, args.in_c);

		for (uint32_t oc0 = 0; oc0 < out_ch; oc0 += toc_max) {
			uint32_t boc = (out_ch - oc0 < toc_max) ? (out_ch - oc0) : toc_max;

			for (uint32_t c = 0; c < boc; c++) {
				bias_tcm[c] = bias ? bias[oc0 + c] : 0;
				if (qparams) {
					qparam_tcm[c * 2U + 0U] = qparams[(oc0 + c) * 2U + 0U];
					qparam_tcm[c * 2U + 1U] = qparams[(oc0 + c) * 2U + 1U];
				}
				const int8_t *fr = flt + umul_u32(oc0 + c, patch_k);
				int16_t *ft = F_tcm + umul_u32(c, patch_k);
				unpack_i8_sub_zp(fr, ft, patch_k, args.zp_filt);
			}

			uint32_t oy = 0, ox = 0;
			for (uint32_t pix = 0; pix < total_pix; ) {
				uint32_t bp = (total_pix - pix < bp_max) ? (total_pix - pix) : bp_max;

				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					int32_t iy0 = (int32_t)umul_u32(oy, args.stride_h) - (int32_t)args.pad_top;
					int32_t ix0 = (int32_t)umul_u32(ox, args.stride_w) - (int32_t)args.pad_left;
					int16_t *pt = P_tcm + umul_u32(k_idx, patch_k);
					uint32_t pos = 0;

					for (uint32_t ky = 0; ky < args.kh; ky++) {
						int32_t iy = iy0 + (int32_t)ky;
						if (iy < 0 || (uint32_t)iy >= args.in_h) {
							for (uint32_t z = 0; z < kw_ic; z++)
								pt[pos++] = 0;
							continue;
						}
						uint32_t in_y_off = umul_u32((uint32_t)iy, in_row_stride);
						for (uint32_t kx = 0; kx < args.kw; kx++) {
							int32_t ix = ix0 + (int32_t)kx;
							if (ix < 0 || (uint32_t)ix >= args.in_w) {
								for (uint32_t ic = 0; ic < args.in_c; ic++)
									pt[pos++] = 0;
								continue;
							}
							const int8_t *in_px = inp + in_y_off + umul_u32((uint32_t)ix, args.in_c);
							if (args.in_c == 1U)
								pt[pos] = (int16_t)((int32_t)in_px[0] - args.zp_in);
							else
								unpack_i8_sub_zp(in_px, pt + pos, args.in_c, args.zp_in);
							pos += args.in_c;
						}
					}

					int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					for (uint32_t c = 0; c < boc; c++)
						cr[c] = bias_tcm[c];

					if (++ox == args.out_w) {
						ox = 0;
						oy++;
					}
				}

				gemm_i16_tcm_accum(P_tcm, F_tcm, C_tcm, bp, boc, patch_k);

				for (uint32_t k_idx = 0; k_idx < bp; k_idx++) {
					const int32_t *cr = C_tcm + umul_u32(k_idx, boc);
					int8_t *dp = dst + umul_u32(pix + k_idx, out_ch) + oc0;
					if (per_ch)
						requant_row_i32_to_i8_per_ch(cr, dp, boc, qparam_tcm,
									     args.zp_out, args.mult, args.shift);
					else
						requant_row_i32_to_i8(cr, dp, boc, args.mult,
								      args.shift, args.zp_out, relu);
				}

				pix += bp;
			}
		}
	} else if (depthwise && zp_ok &&
		   umul_u32(args.kh, args.kw) <= 25U && args.in_c <= 256U &&
		   umul_u32(umul_u32(args.kh, args.kw), args.in_c) <= 16384U &&
		   umul_u32(args.kh, in_row_stride) <= 32768U) {
		int16_t *F_tcm = (int16_t *)(uintptr_t)(APU_TCM_BASE + 0x00000U);
		int16_t *R_tcm = (int16_t *)(uintptr_t)(APU_TCM_BASE + 0x08000U);
		int32_t *C_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x18000U);
		int32_t *bias_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x18400U);
		int32_t *qparam_tcm = (int32_t *)(uintptr_t)(APU_TCM_BASE + 0x18800U);
		uint32_t in_c = args.in_c;
		uint32_t kw_ic = umul_u32(args.kw, in_c);
		int32_t slot_iy[25];
		const int16_t *r_rows[25];
		for (uint32_t k = 0; k < 25U; k++)
			slot_iy[k] = -999;

		unpack_i8_sub_zp(flt, F_tcm, flt_elems, args.zp_filt);
		for (uint32_t oc = 0; oc < in_c; oc++) {
			bias_tcm[oc] = bias ? bias[oc] : 0;
			if (qparams) {
				qparam_tcm[oc * 2U + 0U] = qparams[oc * 2U + 0U];
				qparam_tcm[oc * 2U + 1U] = qparams[oc * 2U + 1U];
			}
		}

		for (uint32_t oy = 0; oy < args.out_h; oy++) {
			int32_t iy0 = (int32_t)umul_u32(oy, args.stride_h) - (int32_t)args.pad_top;
			for (uint32_t ky = 0; ky < args.kh; ky++) {
				int32_t iy = iy0 + (int32_t)ky;
				if (iy < 0 || (uint32_t)iy >= args.in_h) {
					r_rows[ky] = NULL;
					continue;
				}
				uint32_t slot = udiv_u32((uint32_t)iy, args.kh);
				slot = (uint32_t)iy - umul_u32(slot, args.kh);
				int16_t *row_tcm = R_tcm + umul_u32(slot, in_row_stride);
				r_rows[ky] = row_tcm;
				if (slot_iy[slot] != iy) {
					slot_iy[slot] = iy;
					const int8_t *in_row = inp + umul_u32((uint32_t)iy, in_row_stride);
					unpack_i8_sub_zp(in_row, row_tcm, in_row_stride, args.zp_in);
				}
			}

			for (uint32_t ox = 0; ox < args.out_w; ox++) {
				int32_t ix0 = (int32_t)umul_u32(ox, args.stride_w) - (int32_t)args.pad_left;
				if (args.kh == 3U && args.kw == 3U && r_rows[0] && r_rows[1] && r_rows[2] &&
				    ix0 >= 0 && (uint32_t)(ix0 + 3) <= args.in_w) {
					uint32_t xoff = umul_u32((uint32_t)ix0, in_c);
					const int16_t *r0 = r_rows[0] + xoff;
					const int16_t *r1 = r_rows[1] + xoff;
					const int16_t *r2 = r_rows[2] + xoff;
					const int16_t *f0 = F_tcm;
					const int16_t *f1 = F_tcm + kw_ic;
					const int16_t *f2 = f1 + kw_ic;
					uint32_t c2 = in_c + in_c;

					for (uint32_t oc = 0; oc < in_c; oc++) {
						int32_t acc = bias_tcm[oc];
						acc += hw_mul16s(r0[oc], f0[oc]);
						acc += hw_mul16s(r0[oc + in_c], f0[oc + in_c]);
						acc += hw_mul16s(r0[oc + c2], f0[oc + c2]);
						acc += hw_mul16s(r1[oc], f1[oc]);
						acc += hw_mul16s(r1[oc + in_c], f1[oc + in_c]);
						acc += hw_mul16s(r1[oc + c2], f1[oc + c2]);
						acc += hw_mul16s(r2[oc], f2[oc]);
						acc += hw_mul16s(r2[oc + in_c], f2[oc + in_c]);
						acc += hw_mul16s(r2[oc + c2], f2[oc + c2]);
						C_tcm[oc] = acc;
					}
				} else {
					for (uint32_t oc = 0; oc < in_c; oc++)
						C_tcm[oc] = bias_tcm[oc];

					for (uint32_t ky = 0; ky < args.kh; ky++) {
						const int16_t *row_tcm = r_rows[ky];
						if (!row_tcm)
							continue;
						const int16_t *f_ky = F_tcm + umul_u32(ky, kw_ic);
						for (uint32_t kx = 0; kx < args.kw; kx++) {
							int32_t ix = ix0 + (int32_t)kx;
							if (ix < 0 || (uint32_t)ix >= args.in_w)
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

				int8_t *dp = dst + umul_u32(oy, out_row_stride) + umul_u32(ox, in_c);
				if (per_ch)
					requant_row_i32_to_i8_per_ch(C_tcm, dp, in_c, qparam_tcm,
								     args.zp_out, args.mult, args.shift);
				else
					requant_row_i32_to_i8(C_tcm, dp, in_c, args.mult,
							      args.shift, args.zp_out, relu);
			}
		}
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
			mem_copy_u8((uint8_t *)(uintptr_t)eff_da[st0.a_bo],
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
		mem_copy_u8((uint8_t *)(uintptr_t)da[last_c_bo],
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
