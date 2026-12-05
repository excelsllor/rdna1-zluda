// ===========================================================================
// Q4_K_T MMQ -- prompt-processing kernel for the transposed Q4_K layout.
//
// Source: bench/q4kt_mmq_impl/ (mmq_q4kt.cu + mmq_q4kt_common.h), where the same
// block body was replayed by a CPU model (cpu_check.cpp) on 177 920 one-hot
// probes with max|d| = 0 and against float64 with 2.3e-06 ... 9.5e-06, and the
// static resource numbers were measured on gfx1010:
//
//   <128,16,128>  64 VGPR / 30 SGPR / 155 spill slots / 16 waves /  4160 B LDS / 53.4 instr
//   <128,16,256>  64 VGPR / 30 SGPR /  75 spill slots / 16 waves (14 by LDS)  / 51.2 instr
//   <128, 8,128>  48 VGPR / 30 SGPR /  56 spill slots / 20 waves /  2080 B LDS / 57.0 instr
//
// What this file adds is only the llama.cpp side: the same kernel body, the same
// launcher policy, plus ggml_cuda_mul_mat_q4kt_mmq() which takes the tensor
// geometry from src0/src1/dst and refuses (returns false, never asserts) any
// shape the kernel cannot do, so the dispatcher falls back to the old path.
//
//   lane = output row (32 consecutive 16-B granules = one 512-B line/wave)
//   M_TILE tokens live in lane registers, K_TILE activations in LDS, shared by
//   all N_TILE rows of the block; weights are read directly in the Q4_K_T
//   layout, dequantisation is deferred to two FMAs per subblock.
//
// The tree is compiled by hipcc (build-scratch) and by nvcc (build-cuda, PTX for
// ZLUDA); the four VALU primitives differ between the two, see
// mmq-q4kt-common.h.  MMQ_HAVE_KERNEL=0 is a one-line kill switch that turns the
// whole path off (wrapper returns false, dispatcher never calls it).
// ===========================================================================
#include "common.cuh"
#include "mmq-q4kt-common.h"
#include "mmq-q4kt.cuh"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef MMQ_HAVE_KERNEL
#define MMQ_HAVE_KERNEL 1
#endif

#if MMQ_HAVE_KERNEL

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
template <int N_TILE, int M_TILE, int K_TILE, int R, int SPLIT, int WAVES, int DOT>
__launch_bounds__(N_TILE, MMQ_MINW(N_TILE, WAVES))
static __global__ void mmq_q4kt_kernel(
        const mmq_uint4 * __restrict__ qsT,   // qs plane   [kb*8+g][N]
        const mmq_uint4 * __restrict__ metaT, // meta plane [kb][N]
        const float     * __restrict__ x,     // [M][K] f32, row stride x_s1
        float           * __restrict__ out,   // [M][N] or [ks][M][N]
        const int N, const int nkb, const int M,
        const int kb0, const int kb1,
        const int x_s1, const int dst_stride) {
    extern __shared__ __align__(16) char mmq_smem[];
    mmq_half * const X = (mmq_half *) mmq_smem;                  // [M_TILE][K_TILE]
    float    * const S = (float *) (X + M_TILE*K_TILE);          // [M_TILE][K_TILE/32]

    // SPLIT: blockIdx.z is the slice, and `kb1` carries kb_per_split
    int k0, k1;
    mmq_kb_range(SPLIT, (int) blockIdx.z, kb1, nkb, kb0, kb1, k0, k1);

    mmq_block<N_TILE, M_TILE, K_TILE, R, SPLIT, DOT>(qsT, metaT, x, out, X, S,
            N, nkb, M, k0, k1, x_s1, dst_stride,
            (int) threadIdx.x, (int) (threadIdx.x & 31), (int) (threadIdx.x >> 5),
            (int) blockIdx.x, (int) blockIdx.y, (int) blockIdx.z);
}

// deterministic second pass for split-K (same contract as the MMV one)
static __global__ void mmq_q4kt_reduce(float * __restrict__ dst, const float * __restrict__ partials,
        const int N, const int M, const int ks, const int dst_stride) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int j   = blockIdx.y;
    if (row >= N || j >= M) {
        return;
    }
    float v = 0.0f;
    for (int s = 0; s < ks; ++s) {
        v += partials[((long long) s*M + j)*N + row];
    }
    dst[(long long) j*dst_stride + row] = v;
}

// The four configurations are instantiated implicitly from the four call sites
// in mmq_launch_one<>() below: 128/16/128 (default), 128/16/256, 128/8/128 and
// the split-K write path.  No explicit MMQ_INST list: the analysis build needed
// one because it compiled --cuda-device-only without the host launcher, and nvcc
// rejects an explicit instantiation whose argument list is written through a
// macro that folds to a conditional expression ("no instance of function
// template ... matches the specified type").  Keeping the list out makes the
// same source build with both compilers and emits exactly what is used.

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------
namespace {

enum { MMQ_CFG_MAIN = 0, MMQ_CFG_256 = 1, MMQ_CFG_SAFE = 2 };

struct mmq_cfg {
    int n_tile, m_tile, k_tile, waves;
};

const mmq_cfg MMQ_CFGS[] = {
    { 128, 16, 128, 16 },   // main
    { 128, 16, 256, 16 },   // 8.7 KB LDS
    { 128,  8, 128, 20 },   // conservative
};

// 0 = fp32 v_fma_mix_f32 (shipped default), 1 = fp16 v_pk_fma_f16.
// Anything unrecognised is 0, so an empty/garbage variable keeps the measured
// behaviour.  Reads the environment once; see bench/mmq_dot16/REPORT.md.
int mmq_dot_sel() {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("GGML_Q4KT_MMQ_DOT");
        v = e ? atoi(e) : 0;
        if (v != 1) {
            v = 0;
        }
    }
    return v;
}

} // namespace

// Grid / occupancy policy (DESIGN.md section 5): split-K only fills an
// under-occupied grid -- once there are >= 5 blocks per CU it multiplies the
// weight traffic for nothing, so it is forced off.
static int q4kt_mmq_pick_ks(const int N, const int M, const int nkb, const int nsm, const int cfg) {
    const mmq_cfg c = MMQ_CFGS[cfg];
    const int bx = (N + c.n_tile - 1) / c.n_tile;
    const int by = (M + c.m_tile - 1) / c.m_tile;
    const long long blocks = (long long) bx * by;
    const long long target = 5LL * nsm;                 // 200 blocks on 40 CU
    if (blocks >= target) {
        return 1;
    }
    long long ks = (target + blocks - 1) / blocks;
    if (ks > nkb) ks = nkb;
    if (ks > 8)   ks = 8;
    if (ks < 1)   ks = 1;
    return (int) ks;
}

template <int NT, int MT, int KT, int R, int SP, int W, int DOT>
static void mmq_launch_one(const mmq_uint4 * qsT, const mmq_uint4 * metaT, const float * x,
        float * dst, float * partials, int N, int nkb, int M, int x_s1, int dst_stride,
        int ks, int kb_per_split, cudaStream_t stream) {
    const size_t shmem = (size_t) MT*KT*sizeof(mmq_half) + (size_t) MT*(KT/32)*sizeof(float);
    const dim3 block(NT, 1, 1);
    const dim3 grid((unsigned) ((N + NT*R - 1) / (NT*R)), (unsigned) ((M + MT - 1) / MT),
                    (unsigned) (SP ? ks : 1));
    mmq_q4kt_kernel<NT, MT, KT, R, SP, MMQ_MINW(NT, W), DOT><<<grid, block, shmem, stream>>>(
            qsT, metaT, x, SP ? partials : dst, N, nkb, M, 0, kb_per_split, x_s1, dst_stride);
}

// Runtime selector for the inner-product mode (GGML_Q4KT_MMQ_DOT).  Both modes
// are compiled into the same translation unit on purpose: the default must stay
// the measured mode 0, and a run-time choice is the only way to A/B them in one
// binary (see bench/mmq_dot16/REPORT.md).
template <int NT, int MT, int KT, int R, int SP, int W>
static void mmq_launch_sel(const mmq_uint4 * qsT, const mmq_uint4 * metaT, const float * x,
        float * dst, float * partials, int N, int nkb, int M, int x_s1, int dst_stride,
        int ks, int kb_per_split, int dot, cudaStream_t stream) {
    if (dot == 1) {
        mmq_launch_one<NT, MT, KT, R, SP, W, 1>(qsT, metaT, x, dst, partials,
                N, nkb, M, x_s1, dst_stride, ks, kb_per_split, stream);
    } else {
        mmq_launch_one<NT, MT, KT, R, SP, W, 0>(qsT, metaT, x, dst, partials,
                N, nkb, M, x_s1, dst_stride, ks, kb_per_split, stream);
    }
}

// Kernel contract (all values are the kernel's *int* arguments, in this order):
//   qsT/metaT  raw Q4_K_T planes, metaT = qsT + 8*nkb*N*16 bytes, 16-B aligned
//   x          [M][K] f32, 16-B aligned, x_s1 >= K, x_s1 % 4 == 0 (float4 reads)
//   dst        [M][N] f32, dst_stride = dst->nb[1]/4 (or the SPLIT=0 case above)
//   N          nrows, > 0                 (a partial N-tile is clamped, not asserted)
//   nkb        K/QK_K, >= 1               (K % 256 == 0)
//   M          ncols, > 0                 (a partial M-tile is zero-filled)
//   ks         split-K slices; caller must pass `partials` when ks > 1
//   cfg        0 = 128/16/128, 1 = 128/16/256, 2 = 128/8/128
//   nsm        SMs/CUs, only used by the ks policy when ks is passed as <= 0
// Returns the ks actually used, or -1 if partials were required and missing.
static int q4kt_mmq_launch(const void * qsT_v, const void * metaT_v, const float * x,
        float * dst, float * partials, int N, int nkb, int M,
        int x_s1, int dst_stride, int ks, int cfg, int nsm, cudaStream_t stream) {
    if (cfg < 0 || cfg > 2) {
        cfg = MMQ_CFG_MAIN;
    }
    if (ks <= 0) {
        ks = q4kt_mmq_pick_ks(N, M, nkb, nsm > 0 ? nsm : 40, cfg);
    }
    if (ks > nkb) ks = nkb;
    const int kb_per_split = (nkb + ks - 1) / ks;
    ks = (nkb + kb_per_split - 1) / kb_per_split;       // no empty slices
    if (ks < 1) ks = 1;

    if (ks > 1 && partials == nullptr) {
        return -1;                                      // caller must provide them
    }

    const mmq_uint4 * qsT   = (const mmq_uint4 *) qsT_v;
    const mmq_uint4 * metaT = (const mmq_uint4 *) metaT_v;

    if (ks == 1) {
        const int dot = mmq_dot_sel();
        switch (cfg) {
            case MMQ_CFG_256:  mmq_launch_sel<128, 16, 256, 1, 0, 16>(qsT, metaT, x, dst, partials,
                                       N, nkb, M, x_s1, dst_stride, 1, nkb, dot, stream); break;
            case MMQ_CFG_SAFE: mmq_launch_sel<128,  8, 128, 1, 0, 20>(qsT, metaT, x, dst, partials,
                                       N, nkb, M, x_s1, dst_stride, 1, nkb, dot, stream); break;
            default:           mmq_launch_sel<128, 16, 128, 1, 0, 16>(qsT, metaT, x, dst, partials,
                                       N, nkb, M, x_s1, dst_stride, 1, nkb, dot, stream); break;
        }
        return 1;
    }

    // split-K: only the main config carries the partials write path
    mmq_launch_sel<128, 16, 128, 1, 1, 16>(qsT, metaT, x, dst, partials,
            N, nkb, M, x_s1, dst_stride, ks, kb_per_split, mmq_dot_sel(), stream);

    const int threads = 256;
    const dim3 rblock(threads, 1, 1);
    const dim3 rgrid((unsigned) ((N + threads - 1) / threads), (unsigned) M, 1);
    mmq_q4kt_reduce<<<rgrid, rblock, 0, stream>>>(dst, partials, N, M, ks, dst_stride);
    return ks;
}

#endif // MMQ_HAVE_KERNEL

// ---------------------------------------------------------------------------
// env (same style as the MMV side: q4kt_env_int())
// ---------------------------------------------------------------------------
namespace {

int mmq_env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

// 0 = 128/16/128 (default), 1 = 128/16/256, 2 = 128/8/128
int mmq_cfg_sel() {
    static int v = -1;
    if (v < 0) {
        v = mmq_env_int("GGML_Q4KT_MMQ_CFG", 1);   // 1 = 128/16/256, measured best (+1.7% pp512)
        if (v < 0 || v > 2) {
            v = 0;
        }
    }
    return v;
}

// 0 = let q4kt_mmq_pick_ks() decide, otherwise force that many slices
int mmq_ks_sel() {
    static int v = -2;
    if (v == -2) {
        v = mmq_env_int("GGML_Q4KT_MMQ_KS", 0);
        if (v < 0) {
            v = 0;
        }
    }
    return v;
}

} // namespace

bool ggml_cuda_q4kt_mmq_enabled() {
#if !MMQ_HAVE_KERNEL
    return false;
#else
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("GGML_Q4KT_MMQ");
        v = e ? (atoi(e) != 0) : 1;   // default ON: measured +1.7% pp512 with cfg=1
    }
    return v != 0;
#endif
}

// Smallest ncols the MMQ path accepts: 17, i.e. "ncols > 16".  Below that the MMV
// kernel wins by construction (it reads the weights once per 2..16 tokens with a
// third of the LDS and no cross-token accumulator pressure).
int ggml_cuda_q4kt_mmq_min_m() {
    static int v = -1;
    if (v < 0) {
        v = mmq_env_int("GGML_Q4KT_MMQ_MIN_M", 17);
        if (v < 1) {
            v = 1;
        }
    }
    return v;
}

// ---------------------------------------------------------------------------
// dst = src0 * src1 through the MMQ kernel.
//
// Returns false, with dst untouched, for every shape that is outside the kernel
// contract above: the caller then falls through to the dequant->f16 path.  That
// is deliberate -- a prompt that is 1 row short of a tile must not abort the
// process, and this function is reachable with any ggml tensor.
// ---------------------------------------------------------------------------
bool ggml_cuda_mul_mat_q4kt_mmq(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !MMQ_HAVE_KERNEL
    (void) ctx; (void) src0; (void) src1; (void) dst;
    return false;
#else
    if (src0->type != GGML_TYPE_Q4_K_T || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;                                   // 3-D (MoE) is not wired
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;                                   // non-unit innermost stride
    }

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t nkb   = ne00 / QK_K;
    const int64_t ncols = src1->ne[1];

    if (ne00 <= 0 || ne00 % QK_K != 0) {
        return false;                                   // nkb must be exact
    }
    if (nrows <= 0 || ncols < ggml_cuda_q4kt_mmq_min_m()) {
        return false;
    }

    const int64_t x_s1       = src1->nb[1] / sizeof(float);
    const int64_t dst_stride = dst->nb[1] / sizeof(float);
    if (x_s1 < ne00 || dst_stride < nrows) {
        return false;
    }
    if ((x_s1 & 3) != 0) {
        return false;                                   // float4 activation reads
    }
    if (((uintptr_t) src0->data) & 15) {
        return false;
    }
    if (((uintptr_t) src1->data) & 15) {
        return false;
    }
    if (nrows > INT_MAX || nkb > INT_MAX || ncols > INT_MAX ||
            x_s1 > INT_MAX || dst_stride > INT_MAX) {
        return false;                                   // the kernel takes ints
    }

    cudaStream_t stream = ctx.stream();

    const uint8_t * qsT   = (const uint8_t *) src0->data;
    const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;

    const int cfg = mmq_cfg_sel();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    int ks = mmq_ks_sel();
    if (ks <= 0) {
        ks = q4kt_mmq_pick_ks((int) nrows, (int) ncols, (int) nkb, nsm, cfg);
    }
    if (ks > (int) nkb) ks = (int) nkb;
    if (ks < 1) ks = 1;
    {
        const int kb_per_split = (int) ((nkb + ks - 1) / ks);
        ks = (int) ((nkb + kb_per_split - 1) / kb_per_split);   // no empty slices
        if (ks < 1) ks = 1;
    }
    // partials are ks*ncols*nrows floats: never let that run away on a shape where
    // the split would not pay for itself anyway (the policy already returns 1 for
    // a well-filled grid, this is the belt-and-braces guard).
    if (ks > 1 && (int64_t) ks * ncols * nrows > ((int64_t) 1 << 26)) {
        ks = 1;
    }

    ggml_cuda_pool_alloc<float> partials;
    if (ks > 1) {
        partials.alloc(ctx.pool(), (size_t) ks * (size_t) ncols * (size_t) nrows);
    }

    // GGML_Q4KT_DEBUG=2: per-op GPU timing (synchronizes, debug only)
    static int dbg2 = -1;
    if (dbg2 < 0) {
        const char * e = getenv("GGML_Q4KT_DEBUG");
        dbg2 = e && atoi(e) >= 2 ? 1 : 0;
    }
    int64_t t_start_us = 0;
    if (dbg2) { CUDA_CHECK(cudaStreamSynchronize(stream)); t_start_us = ggml_time_us(); }

    const int used = q4kt_mmq_launch(qsT, metaT, (const float *) src1->data,
            (float *) dst->data, ks > 1 ? partials.get() : nullptr,
            (int) nrows, (int) nkb, (int) ncols, (int) x_s1, (int) dst_stride,
            ks, cfg, nsm, stream);
    CUDA_CHECK(cudaGetLastError());
    if (used < 0) {
        return false;                                   // partials were required
    }

    if (dbg2) {
        static double acc_us = 0.0;
        static int n = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double us = (double) (ggml_time_us() - t_start_us);
        acc_us += us;
        n++;
        fprintf(stderr, "q4kt MMQ: nrows=%7d nkb=%2d ks=%d ncols=%3d cfg=%d  %8.1f us  %6.1f GB/s | ops=%d sum=%.1f us\n",
                (int) nrows, (int) nkb, used, (int) ncols, cfg, us,
                (double) nrows*nkb*144/(us*1e3), n, acc_us);
        if (n % 109 == 0) {
            acc_us = 0.0;
            n = 0;
        }
    }
    return true;
#endif // MMQ_HAVE_KERNEL
}
