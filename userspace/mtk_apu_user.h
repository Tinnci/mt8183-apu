#ifndef MTK_APU_USER_H
#define MTK_APU_USER_H

#include <stddef.h>
#include <stdint.h>
#include "../firmware/apu_cmd.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mtk_apu_ctx mtk_apu_ctx_t;

typedef struct mtk_apu_bo {
	uint32_t handle;
	uint64_t mmap_offset;
	uint64_t da;
	size_t size;
	int dmabuf_fd;
	void *map;
	int mapped_iommu;
} mtk_apu_bo_t;

mtk_apu_ctx_t *mtk_apu_open(void);
void mtk_apu_close(mtk_apu_ctx_t *ctx);
int mtk_apu_is_online(mtk_apu_ctx_t *ctx, uint32_t core);

mtk_apu_bo_t *mtk_apu_bo_alloc(mtk_apu_ctx_t *ctx, size_t size);
void mtk_apu_bo_free(mtk_apu_ctx_t *ctx, mtk_apu_bo_t *bo);
int mtk_apu_bo_sync(mtk_apu_bo_t *bo, int to_device);
int mtk_apu_bo_write(mtk_apu_bo_t *bo, const void *src, size_t len);
int mtk_apu_bo_read(mtk_apu_bo_t *bo, void *dst, size_t len);

int mtk_apu_exec(mtk_apu_ctx_t *ctx, uint32_t core, uint32_t cmd,
		 mtk_apu_bo_t **bos, uint32_t bo_count,
		 const void *in_data, uint16_t in_size,
		 void *out_data, uint16_t *out_size,
		 uint16_t *fw_result, int timeout_ms);

int mtk_apu_get_info(mtk_apu_ctx_t *ctx, uint32_t core, struct apu_info_reply *info);

int mtk_apu_gemm_i8(mtk_apu_ctx_t *ctx, uint32_t core,
		    const int8_t *a, const int8_t *b, const int32_t *bias,
		    void *c, uint32_t m, uint32_t n, uint32_t k,
		    int32_t zp_a, int32_t zp_b, int32_t zp_out,
		    int32_t mult, int32_t shift, uint32_t flags,
		    uint32_t *cycles_out);

int mtk_apu_gemm_f32(mtk_apu_ctx_t *ctx, uint32_t core,
		     const float *a, const float *b, const float *bias,
		     float *c, uint32_t m, uint32_t n, uint32_t k,
		     uint32_t flags, uint32_t *cycles_out);

int mtk_apu_conv2d_i8(mtk_apu_ctx_t *ctx, uint32_t core,
		      const int8_t *inp, const int8_t *flt, const int32_t *bias,
		      int8_t *out, const struct apu_conv2d_i8_args *cfg,
		      int depthwise, uint32_t *cycles_out);

int mtk_apu_gemm_i8_bo(mtk_apu_ctx_t *ctx, uint32_t core,
		       mtk_apu_bo_t *bo_a, mtk_apu_bo_t *bo_b,
		       mtk_apu_bo_t *bo_bias, mtk_apu_bo_t *bo_qparams,
		       mtk_apu_bo_t *bo_c, uint32_t m, uint32_t n, uint32_t k,
		       int32_t zp_a, int32_t zp_b, int32_t zp_out,
		       int32_t mult_or_min, int32_t shift_or_max, uint32_t flags,
		       uint32_t *cycles_out);

int mtk_apu_conv2d_i8_bo(mtk_apu_ctx_t *ctx, uint32_t core,
			 mtk_apu_bo_t *bo_in, mtk_apu_bo_t *bo_flt,
			 mtk_apu_bo_t *bo_bias, mtk_apu_bo_t *bo_qparams,
			 mtk_apu_bo_t *bo_out, const struct apu_conv2d_i8_args *cfg,
			 int depthwise, uint32_t *cycles_out);

int mtk_apu_vec_op_f32(mtk_apu_ctx_t *ctx, uint32_t core, uint32_t op,
		       const float *a, const float *b, float *c, uint32_t count,
		       uint32_t *cycles_out);

uint64_t mtk_apu_bo_da(mtk_apu_bo_t *bo);

int mtk_apu_exec_graph(mtk_apu_ctx_t *ctx, uint32_t core,
		       mtk_apu_bo_t *bo_steps, uint32_t num_steps,
		       mtk_apu_bo_t **data_bos, uint32_t data_bo_count,
		       uint32_t flags, uint32_t *cycles_out, int timeout_ms);

#ifdef __cplusplus
}
#endif

#endif
