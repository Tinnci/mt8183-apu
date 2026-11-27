#ifndef APU_CMD_H
#define APU_CMD_H

#include <stdint.h>

#define APU_FW_MAGIC		0x38313833U /* "8183" */
#define APU_FW_VERSION		0x00010000U

/* Standard libAPU / transport test commands + Neural Net compute ops */
#define APU_CMD_INFO			0x01U
#define APU_CMD_COPY_INLINE		0x02U
#define APU_CMD_COPY_SHARED		0x03U
#define APU_CMD_FILL			0x04U

#define APU_CMD_GEMM_I8			0x10U
#define APU_CMD_GEMM_F32		0x11U
#define APU_CMD_CONV2D_I8		0x12U
#define APU_CMD_DEPTHWISE_CONV2D_I8	0x13U
#define APU_CMD_VEC_OP_F32		0x14U

struct apu_info_reply {
	uint32_t magic;
	uint32_t core_id;
	uint32_t fw_version;
	uint32_t ccount;
	uint32_t jobs_done;
	uint32_t sram_base;
} __attribute__((packed));

/* GEMM INT8: C[M x N] = requant(sum_k (A[M x K] - zp_a) * (B[K x N] - zp_b) + bias[N]) */
/* flags: bit0 = out_i32 (else requant i8), bit1 = relu,
 *        bit2 = per_channel (extra BO holds out_ch * {int32 mult, int32 rshift};
 *               args.mult = act_min, args.shift = act_max) */
#define APU_GEMM_FLAG_OUT_I32		(1U << 0)
#define APU_GEMM_FLAG_RELU		(1U << 1)
#define APU_GEMM_FLAG_PER_CHANNEL	(1U << 2)

struct apu_gemm_i8_args {
	uint32_t m;
	uint32_t n;
	uint32_t k;
	int32_t zp_a;
	int32_t zp_b;
	int32_t zp_out;
	int32_t mult;		/* fixed-point Q31 multiplier */
	int32_t shift;		/* right shift (>= 0) */
	uint32_t flags;
	uint32_t has_bias;
} __attribute__((packed));

struct apu_gemm_i8_reply {
	uint32_t cycles;
	int32_t status;
} __attribute__((packed));

/* GEMM F32: C[M x N] = A[M x K] * B[K x N] + bias[N] */
struct apu_gemm_f32_args {
	uint32_t m;
	uint32_t n;
	uint32_t k;
	uint32_t flags;		/* bit1 = relu */
	uint32_t has_bias;
} __attribute__((packed));

/* INT8 Conv2D / Depthwise Conv2D NHWC */
struct apu_conv2d_i8_args {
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
	uint32_t flags;		/* bit1 = relu */
	uint32_t has_bias;
} __attribute__((packed));

/* Vector F32 ops */
#define APU_VEC_ADD	0U
#define APU_VEC_MUL	1U
#define APU_VEC_RELU	2U
#define APU_VEC_SIGMOID	3U
#define APU_VEC_SOFTMAX	4U

struct apu_vec_op_f32_args {
	uint32_t op;
	uint32_t count;
} __attribute__((packed));

#endif
