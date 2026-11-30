#pragma once

#include "ggml.h"
#include "common.cuh"

// Q4_K_T (transposed physical Q4_K, [k-block][row]) entry points.  All of them
// take the tensor shape, because a row of this layout is not contiguous.

// dst = src0 * src1 for ncols_dst <= MMVQ_MAX_BATCH_SIZE (decode path).
void ggml_cuda_mul_mat_vec_q_q4kt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Dequantize the whole tensor to f16 (used for the prompt-processing path).
void ggml_cuda_dequant_q4kt_f16(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, void * dst);

// GET_ROWS over a quantized Q4_K_T embedding (dequantizes to dst->type).
void ggml_cuda_get_rows_q4kt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Split-K factor that the launcher picks for a (nrows, nkb) shape.
int ggml_cuda_q4kt_ksplit(int64_t nrows, int64_t nkb);
