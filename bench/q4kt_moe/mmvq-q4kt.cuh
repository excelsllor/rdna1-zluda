#pragma once

#include "ggml.h"
#include "common.cuh"

// Q4_K_T (transposed physical Q4_K, [k-block][row]) entry points.  All of them
// take the tensor shape, because a row of this layout is not contiguous.

// dst = src0 * src1 for ncols_dst <= MMVQ_MAX_BATCH_SIZE (decode path).
void ggml_cuda_mul_mat_vec_q_q4kt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Dequantize the whole tensor to f16 (used for the prompt-processing path).
// 3D [K,N,E] expert tensors are handled one expert at a time (variant A).
void ggml_cuda_dequant_q4kt_f16(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, void * dst);

// dst = src0 * src1 with T tokens per lane and deferred dequantization (MMV,
// used for 2 <= ncols <= 16 and, when it wins, for prompt processing too).
void ggml_cuda_mul_mat_vec_q_q4kt_multi(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// dst = src0 * src1 for GGML_OP_MUL_MAT_ID (MoE): one block per (token, expert
// slot) column, the expert chosen from ids; up to Q4KT_MOE_MAX_TOKENS tokens.
void ggml_cuda_mul_mat_vec_q_q4kt_moe(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst);

// Whether the MoE entry point above can handle this op.  Also used by
// ggml_cuda_mul_mat_id_needs_sync(), so the dispatch and the "no host sync"
// promise for CUDA graphs come from the same predicate.
bool ggml_cuda_q4kt_moe_can_run(const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst);

// Selected MMV token count / rows-per-lane (env GGML_Q4KT_MMV_T / _R).
int ggml_cuda_q4kt_mmv_t();
int ggml_cuda_q4kt_mmv_r();

// Largest ncols that still goes through MMV instead of dequant-to-f16 (env
// GGML_Q4KT_MMV_MAX_M, default: unlimited = MMV is also the prefill path).
int ggml_cuda_q4kt_mmv_max_m();

// GET_ROWS over a quantized Q4_K_T embedding (dequantizes to dst->type).
void ggml_cuda_get_rows_q4kt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Split-K factor that the launcher picks for a (nrows, nkb) shape.
int ggml_cuda_q4kt_ksplit(int64_t nrows, int64_t nkb);
