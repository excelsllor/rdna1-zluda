#pragma once

#include "ggml.h"
#include "common.cuh"

// Q4_K_T MMQ (prompt-processing) entry points; the kernel is in mmq-q4kt.cu.

// GGML_Q4KT_MMQ=1 turns the path on.  Default 0: the prompt keeps going through
// dequant->f16 (or MMV, whichever the dispatcher would have picked before), so
// applying this patch changes nothing until the switch is set.
bool ggml_cuda_q4kt_mmq_enabled();

// Smallest ncols the MMQ path accepts: 17, i.e. "ncols > 16" (env
// GGML_Q4KT_MMQ_MIN_M).  Below that MMV owns the shape by construction.
int ggml_cuda_q4kt_mmq_min_m();

// dst = src0 * src1 through the MMQ kernel.  Returns false, with dst untouched,
// for every shape outside the kernel contract (3-D tensors, K % 256 != 0,
// unaligned activations, int-overflowing strides, ...), so the dispatcher can
// fall back to the old path instead of asserting.
bool ggml_cuda_mul_mat_q4kt_mmq(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
