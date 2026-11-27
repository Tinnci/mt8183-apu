#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "tensorflow/lite/experimental/microfrontend/lib/frontend.h"
#include "tensorflow/lite/experimental/microfrontend/lib/frontend_util.h"

#define MICRO_FE_SAMPLE_RATE 16000
#define MICRO_FE_CHANNELS 40
#define MICRO_FE_FLOAT32_SCALE 0.0390625f

struct micro_fe_ctx {
	struct FrontendConfig cfg;
	struct FrontendState st;
};

static void micro_fe_init_cfg(struct FrontendConfig *cfg)
{
	FrontendFillConfigWithDefaults(cfg);
	cfg->window.size_ms = 30;
	cfg->window.step_size_ms = 10;

	cfg->filterbank.num_channels = MICRO_FE_CHANNELS;
	cfg->filterbank.lower_band_limit = 125.0f;
	cfg->filterbank.upper_band_limit = 7500.0f;

	cfg->noise_reduction.smoothing_bits = 10;
	cfg->noise_reduction.even_smoothing = 0.025f;
	cfg->noise_reduction.odd_smoothing = 0.06f;
	cfg->noise_reduction.min_signal_remaining = 0.05f;

	cfg->pcan_gain_control.enable_pcan = 1;
	cfg->pcan_gain_control.strength = 0.95f;
	cfg->pcan_gain_control.offset = 80.0f;
	cfg->pcan_gain_control.gain_bits = 21;

	cfg->log_scale.enable_log = 1;
	cfg->log_scale.scale_shift = 6;
}

void *micro_fe_create(void)
{
	struct micro_fe_ctx *ctx = (struct micro_fe_ctx *)calloc(1, sizeof(*ctx));
	if (!ctx)
		return NULL;
	micro_fe_init_cfg(&ctx->cfg);
	if (!FrontendPopulateState(&ctx->cfg, &ctx->st, MICRO_FE_SAMPLE_RATE)) {
		free(ctx);
		return NULL;
	}
	return ctx;
}

int micro_fe_reset(void *ptr)
{
	struct micro_fe_ctx *ctx = (struct micro_fe_ctx *)ptr;
	if (!ctx)
		return -1;
	FrontendFreeStateContents(&ctx->st);
	return FrontendPopulateState(&ctx->cfg, &ctx->st, MICRO_FE_SAMPLE_RATE) ? 0 : -1;
}

int micro_fe_process_10ms(void *ptr, const int16_t *samples, size_t num_samples,
			  size_t *samples_read_out, float *out_f32,
			  int8_t *out_i8, float scale, int32_t zp)
{
	struct micro_fe_ctx *ctx = (struct micro_fe_ctx *)ptr;
	if (!ctx || !samples)
		return -1;

	size_t read_n = 0;
	struct FrontendOutput fo = FrontendProcessSamples(&ctx->st, samples, num_samples, &read_n);
	if (samples_read_out)
		*samples_read_out = read_n;

	if (fo.size == 0 || !fo.values)
		return 0;

	float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
	for (size_t i = 0; i < fo.size; i++) {
		float v = (float)fo.values[i] * MICRO_FE_FLOAT32_SCALE;
		if (out_f32)
			out_f32[i] = v;
		if (out_i8) {
			long q = lroundf(v * inv_scale) + (long)zp;
			if (q < -128L)
				q = -128L;
			else if (q > 127L)
				q = 127L;
			out_i8[i] = (int8_t)q;
		}
	}
	return (int)fo.size;
}

void micro_fe_destroy(void *ptr)
{
	struct micro_fe_ctx *ctx = (struct micro_fe_ctx *)ptr;
	if (!ctx)
		return;
	FrontendFreeStateContents(&ctx->st);
	free(ctx);
}
