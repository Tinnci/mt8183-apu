#include "mtk_apu_user.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int8_t ref_requant(int32_t acc, int32_t mult, int32_t shift,
			  int32_t zp_out, int relu)
{
	int64_t prod = (int64_t)acc * (int64_t)mult;
	int32_t total_shift = 31 + shift;
	int64_t half = ((int64_t)1) << (total_shift - 1);
	int64_t scaled = (prod >= 0) ? ((prod + half) >> total_shift)
				     : -(((-prod) + half) >> total_shift);
	int32_t v = (int32_t)scaled + zp_out;
	if (relu && v < zp_out)
		v = zp_out;
	if (v < -128) v = -128;
	if (v > 127) v = 127;
	return (int8_t)v;
}

static int test_core_basic(mtk_apu_ctx_t *ctx, uint32_t core)
{
	printf("=== Testing Core %u ===\n", core);
	int on = mtk_apu_is_online(ctx, core);
	if (on <= 0) {
		fprintf(stderr, "FAIL: core %u offline (ret=%d)\n", core, on);
		return -1;
	}

	struct apu_info_reply i1 = {0}, i2 = {0};
	if (mtk_apu_get_info(ctx, core, &i1) < 0 || mtk_apu_get_info(ctx, core, &i2) < 0) {
		fprintf(stderr, "FAIL: core %u get_info\n", core);
		return -1;
	}
	printf("  [PASS] INFO: magic=0x%08x core=%u ver=0x%08x sram=0x%08x ccount_delta=%u jobs=%u\n",
	       i1.magic, i1.core_id, i1.fw_version, i1.sram_base,
	       i2.ccount - i1.ccount, i2.jobs_done);
	if (i1.magic != APU_FW_MAGIC || i1.core_id != core || i2.ccount == i1.ccount) {
		fprintf(stderr, "FAIL: core %u invalid info or frozen clock\n", core);
		return -1;
	}

	/* Inline buffer echo */
	uint8_t tx[64], rx[64];
	for (int i = 0; i < 64; i++)
		tx[i] = (uint8_t)(0xa5 ^ i);
	uint16_t out_sz = sizeof(rx), fw_res = 0;
	if (mtk_apu_exec(ctx, core, APU_CMD_COPY_INLINE, NULL, 0,
			 tx, sizeof(tx), rx, &out_sz, &fw_res, 5000) < 0 ||
	    fw_res != 0 || out_sz != sizeof(tx) || memcmp(tx, rx, sizeof(tx)) != 0) {
		fprintf(stderr, "FAIL: core %u inline copy\n", core);
		return -1;
	}
	printf("  [PASS] COPY_INLINE (64 B)\n");

	/* Large 1 MB GEM + IOMMU zero-copy roundtrip */
	const size_t sz = 1024U * 1024U;
	mtk_apu_bo_t *b0 = mtk_apu_bo_alloc(ctx, sz);
	mtk_apu_bo_t *b1 = mtk_apu_bo_alloc(ctx, sz);
	if (!b0 || !b1) {
		fprintf(stderr, "FAIL: GEM alloc\n");
		return -1;
	}
	for (size_t i = 0; i < sz; i++)
		((uint8_t *)b0->map)[i] = (uint8_t)((i * 7U + core) & 0xffU);
	memset(b1->map, 0, sz);

	mtk_apu_bo_t *pair[2] = { b0, b1 };
	double t0 = now_ms();
	if (mtk_apu_exec(ctx, core, APU_CMD_COPY_SHARED, pair, 2,
			 NULL, 0, NULL, NULL, &fw_res, 10000) < 0 ||
	    fw_res != 0 || memcmp(b0->map, b1->map, sz) != 0) {
		fprintf(stderr, "FAIL: core %u COPY_SHARED 1MB\n", core);
		mtk_apu_bo_free(ctx, b0);
		mtk_apu_bo_free(ctx, b1);
		return -1;
	}
	printf("  [PASS] COPY_SHARED 1 MiB (da0=0x%08llx -> da1=0x%08llx) in %.2f ms\n",
	       (unsigned long long)b0->da, (unsigned long long)b1->da, now_ms() - t0);
	mtk_apu_bo_free(ctx, b0);
	mtk_apu_bo_free(ctx, b1);

	return 0;
}

static int test_gemm_and_conv(mtk_apu_ctx_t *ctx, uint32_t core)
{
	/* 1. INT8 GEMM (64x64x64) */
	uint32_t m = 64, n = 64, k = 64;
	int8_t *A = malloc(m * k), *B = malloc(k * n);
	int32_t *bias = malloc(n * 4);
	int8_t *C_apu = malloc(m * n), *C_ref = malloc(m * n);

	for (uint32_t i = 0; i < m * k; i++) A[i] = (int8_t)((int)(i % 31) - 15);
	for (uint32_t i = 0; i < k * n; i++) B[i] = (int8_t)((int)((i * 3) % 29) - 14);
	for (uint32_t j = 0; j < n; j++) bias[j] = (int32_t)(j * 17 - 300);

	int32_t zp_a = -3, zp_b = 2, zp_out = -12, mult = 0x50000000, shift = 7;
	for (uint32_t i = 0; i < m; i++) {
		for (uint32_t j = 0; j < n; j++) {
			int32_t acc = bias[j];
			for (uint32_t p = 0; p < k; p++)
				acc += ((int32_t)A[i * k + p] - zp_a) * ((int32_t)B[p * n + j] - zp_b);
			C_ref[i * n + j] = ref_requant(acc, mult, shift, zp_out, 1);
		}
	}

	uint32_t cyc = 0;
	double t0 = now_ms();
	if (mtk_apu_gemm_i8(ctx, core, A, B, bias, C_apu, m, n, k,
			    zp_a, zp_b, zp_out, mult, shift,
			    APU_GEMM_FLAG_RELU, &cyc) < 0 ||
	    memcmp(C_apu, C_ref, m * n) != 0) {
		fprintf(stderr, "FAIL: core %u GEMM_I8 mismatch\n", core);
		return -1;
	}
	printf("  [PASS] Core %u GEMM_I8 64x64x64 bit-exact (%u VP6 cycles, %.2f ms)\n",
	       core, cyc, now_ms() - t0);
	free(A); free(B); free(bias); free(C_apu); free(C_ref);

	/* 2. FP32 GEMM (32x32x32) */
	m = 32; n = 32; k = 32;
	float *fa = malloc(m * k * 4), *fb = malloc(k * n * 4), *fbias = malloc(n * 4);
	float *fc_apu = malloc(m * n * 4), *fc_ref = malloc(m * n * 4);
	for (uint32_t i = 0; i < m * k; i++) fa[i] = ((int)(i % 19) - 9) * 0.125f;
	for (uint32_t i = 0; i < k * n; i++) fb[i] = ((int)((i * 5) % 17) - 8) * 0.25f;
	for (uint32_t j = 0; j < n; j++) fbias[j] = (j - 10) * 0.05f;
	for (uint32_t i = 0; i < m; i++) {
		for (uint32_t j = 0; j < n; j++) {
			float acc = fbias[j];
			for (uint32_t p = 0; p < k; p++)
				acc += fa[i * k + p] * fb[p * n + j];
			if (acc < 0.0f) acc = 0.0f;
			fc_ref[i * n + j] = acc;
		}
	}
	t0 = now_ms();
	if (mtk_apu_gemm_f32(ctx, core, fa, fb, fbias, fc_apu, m, n, k,
			     APU_GEMM_FLAG_RELU, &cyc) < 0) {
		fprintf(stderr, "FAIL: core %u GEMM_F32 exec\n", core);
		return -1;
	}
	float max_err = 0.0f;
	for (uint32_t i = 0; i < m * n; i++) {
		float e = fabsf(fc_apu[i] - fc_ref[i]);
		if (e > max_err) max_err = e;
	}
	if (max_err > 1e-4f) {
		fprintf(stderr, "FAIL: core %u GEMM_F32 max_err=%g\n", core, max_err);
		return -1;
	}
	printf("  [PASS] Core %u GEMM_F32 32x32x32 (max_err=%g, %u cycles, %.2f ms)\n",
	       core, max_err, cyc, now_ms() - t0);
	free(fa); free(fb); free(fbias); free(fc_apu); free(fc_ref);

	/* 3. INT8 Conv2D (16x16x8, 3x3 -> 16x16x16, pad=1) */
	struct apu_conv2d_i8_args ccfg = {
		.in_h = 16, .in_w = 16, .in_c = 8,
		.out_h = 16, .out_w = 16, .out_c = 16,
		.kh = 3, .kw = 3, .stride_h = 1, .stride_w = 1,
		.pad_top = 1, .pad_left = 1,
		.zp_in = -2, .zp_filt = 0, .zp_out = -10,
		.mult = 0x48000000, .shift = 6,
		.flags = APU_GEMM_FLAG_RELU, .has_bias = 1,
	};
	int8_t *cin = malloc(16 * 16 * 8);
	int8_t *cflt = malloc(16 * 3 * 3 * 8);
	int32_t *cbias = malloc(16 * 4);
	int8_t *cout_apu = malloc(16 * 16 * 16);
	int8_t *cout_ref = malloc(16 * 16 * 16);

	for (size_t i = 0; i < 16 * 16 * 8; i++) cin[i] = (int8_t)((i % 23) - 11);
	for (size_t i = 0; i < 16 * 3 * 3 * 8; i++) cflt[i] = (int8_t)(((i * 7) % 15) - 7);
	for (size_t i = 0; i < 16; i++) cbias[i] = (int32_t)(i * 31 - 120);

	for (uint32_t oy = 0; oy < ccfg.out_h; oy++) {
		for (uint32_t ox = 0; ox < ccfg.out_w; ox++) {
			for (uint32_t oc = 0; oc < ccfg.out_c; oc++) {
				int32_t acc = cbias[oc];
				for (uint32_t ky = 0; ky < ccfg.kh; ky++) {
					int32_t iy = (int32_t)oy - (int32_t)ccfg.pad_top + (int32_t)ky;
					if (iy < 0 || (uint32_t)iy >= ccfg.in_h) continue;
					for (uint32_t kx = 0; kx < ccfg.kw; kx++) {
						int32_t ix = (int32_t)ox - (int32_t)ccfg.pad_left + (int32_t)kx;
						if (ix < 0 || (uint32_t)ix >= ccfg.in_w) continue;
						for (uint32_t ic = 0; ic < ccfg.in_c; ic++) {
							int32_t iv = cin[(iy * ccfg.in_w + ix) * ccfg.in_c + ic];
							int32_t fv = cflt[((oc * 3 + ky) * 3 + kx) * ccfg.in_c + ic];
							acc += (iv - ccfg.zp_in) * (fv - ccfg.zp_filt);
						}
					}
				}
				cout_ref[(oy * ccfg.out_w + ox) * ccfg.out_c + oc] =
					ref_requant(acc, ccfg.mult, ccfg.shift, ccfg.zp_out, 1);
			}
		}
	}
	t0 = now_ms();
	if (mtk_apu_conv2d_i8(ctx, core, cin, cflt, cbias, cout_apu, &ccfg, 0, &cyc) < 0 ||
	    memcmp(cout_apu, cout_ref, 16 * 16 * 16) != 0) {
		fprintf(stderr, "FAIL: core %u CONV2D_I8 mismatch\n", core);
		return -1;
	}
	printf("  [PASS] Core %u CONV2D_I8 16x16x8->16x16x16 (3x3) bit-exact (%u cycles, %.2f ms)\n",
	       core, cyc, now_ms() - t0);
	free(cin); free(cflt); free(cbias); free(cout_apu); free(cout_ref);

	return 0;
}

struct parallel_arg {
	mtk_apu_ctx_t *ctx;
	uint32_t core;
	int rc;
};

static void *parallel_worker(void *p)
{
	struct parallel_arg *a = p;
	a->rc = test_gemm_and_conv(a->ctx, a->core);
	return NULL;
}

int main(void)
{
	mtk_apu_ctx_t *ctx = mtk_apu_open();
	if (!ctx) {
		perror("mtk_apu_open");
		return 1;
	}

	for (uint32_t c = 0; c < 2; c++) {
		if (test_core_basic(ctx, c) < 0 || test_gemm_and_conv(ctx, c) < 0) {
			mtk_apu_close(ctx);
			return 1;
		}
	}

	printf("=== Testing Concurrent Dual-Core Execution ===\n");
	struct parallel_arg args[2] = {
		{ .ctx = ctx, .core = 0, .rc = -1 },
		{ .ctx = ctx, .core = 1, .rc = -1 },
	};
	pthread_t th[2];
	double t0 = now_ms();
	pthread_create(&th[0], NULL, parallel_worker, &args[0]);
	pthread_create(&th[1], NULL, parallel_worker, &args[1]);
	pthread_join(th[0], NULL);
	pthread_join(th[1], NULL);
	if (args[0].rc != 0 || args[1].rc != 0) {
		fprintf(stderr, "FAIL: parallel dual-core execution\n");
		mtk_apu_close(ctx);
		return 1;
	}
	printf("ALL TESTS PASSED (dual-core parallel batch %.2f ms)\n", now_ms() - t0);

	mtk_apu_close(ctx);
	return 0;
}
