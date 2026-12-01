// ===========================================================================
// Q4_K_T MMQ kernel -- gfx1010 (RDNA1), wave32, lane = output row.
//
// Built on the shared core in mmq_q4kt_common.h, which is also compiled as the
// CPU model (bench/q4kt_mmq_impl/cpu_check.cpp).  See DESIGN.md in
// bench/q4kt_mmq/ for the tiling study; this file is the implementation.
//
//   N_TILE : threads/block (4 warps = 128 for the shipped configs)
//   M_TILE : tokens/block, = accumulators per lane
//   K_TILE : activations tile inside a k-block (128 or 256)
//   R      : rows per lane
//   SPLIT  : 0 -> dst[j][row], 1 -> partials[ks][M][row]
//   WAVES  : min waves/SIMD requested from the register allocator
//
// Weights are read directly in the Q4_K_T layout (16 B per granule, lane reads
// its own row: one contiguous 512 B line per wave instruction), activations are
// staged in LDS once per K-tile and shared by all N_TILE rows of the block.
// ===========================================================================
#include "mmq_q4kt_common.h"

#ifndef MMQ_DEVICE_BUILD
#include <hip/hip_runtime.h>
#endif

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
template <int N_TILE, int M_TILE, int K_TILE, int R, int SPLIT, int WAVES>
__launch_bounds__(N_TILE, WAVES)
__global__ void mmq_q4kt_kernel(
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

    mmq_block<N_TILE, M_TILE, K_TILE, R, SPLIT>(qsT, metaT, x, out, X, S,
            N, nkb, M, k0, k1, x_s1, dst_stride,
            (int) threadIdx.x, (int) (threadIdx.x & 31), (int) (threadIdx.x >> 5),
            (int) blockIdx.x, (int) blockIdx.y, (int) blockIdx.z);
}

// deterministic second pass for split-K (same contract as the MMV one)
__global__ void mmq_q4kt_reduce(float * __restrict__ dst, const float * __restrict__ partials,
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

// ---------------------------------------------------------------------------
// instantiations the static analyser measures
//   kmain : 128/16/128 -> 4.3 KB LDS, 16 waves/SIMD target, 41.7 instr/(32w*tok)
//   k256  : 128/16/256 -> 8.7 KB LDS, same instruction count, fewer blocks/CU
//   ksafe : 128/ 8/256 -> conservative fallback if VGPR cannot be capped
//   ksplit: 128/16/128 split-K write path (second pass above)
//   probes: WAVES = 1 leaves the allocator uncapped (natural demand)
// ---------------------------------------------------------------------------
#define MMQ_INST(nt, mt, kt, r, sp, w) \
    template __global__ void mmq_q4kt_kernel<nt, mt, kt, r, sp, w>( \
        const mmq_uint4 *, const mmq_uint4 *, const float *, float *, \
        const int, const int, const int, const int, const int, const int, const int)

MMQ_INST(128, 16, 128, 1, 0, 16);   // kmain
MMQ_INST(128, 16, 256, 1, 0, 16);   // k256
MMQ_INST(128,  8, 256, 1, 0, 20);   // ksafe
MMQ_INST(128, 16, 128, 1, 1, 16);   // ksplit
MMQ_INST(128, 16, 128, 1, 0, 20);   // kmain, asked for the 51-VGPR cliff
MMQ_INST(128,  8, 128, 1, 0, 20);   // ksafe with 4.3 KB LDS

// uncapped probes: the register demand of the code as written
MMQ_INST(128, 16, 128, 1, 0,  1);
MMQ_INST(128, 16, 256, 1, 0,  1);
MMQ_INST(128,  8, 256, 1, 0,  1);

// ---------------------------------------------------------------------------
// host side (skipped for the device-only static build)
// ---------------------------------------------------------------------------
#ifndef MMQ_DEVICE_BUILD

#include <cstdio>

namespace {

enum { MMQ_CFG_MAIN = 0, MMQ_CFG_256 = 1, MMQ_CFG_SAFE = 2 };

struct mmq_cfg {
    int n_tile, m_tile, k_tile, waves;
};

static const mmq_cfg MMQ_CFGS[] = {
    { 128, 16, 128, 16 },   // main
    { 128, 16, 256, 16 },   // 8.7 KB LDS
    { 128,  8, 128, 20 },   // conservative
};

} // namespace

// Grid / occupancy policy (DESIGN.md section 5): split-K only fills an
// under-occupied grid -- once there are >= 5 blocks per CU it multiplies the
// weight traffic for nothing, so it is forced off.
int q4kt_mmq_pick_ks(const int N, const int M, const int nkb, const int nsm, const int cfg) {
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

template <int NT, int MT, int KT, int R, int SP, int W>
static void mmq_launch_one(const mmq_uint4 * qsT, const mmq_uint4 * metaT, const float * x,
        float * dst, float * partials, int N, int nkb, int M, int x_s1, int dst_stride,
        int ks, int kb_per_split, hipStream_t stream) {
    const size_t shmem = (size_t) MT*KT*sizeof(mmq_half) + (size_t) MT*(KT/32)*sizeof(float);
    const dim3 block(NT, 1, 1);
    const dim3 grid((unsigned) ((N + NT*R - 1) / (NT*R)), (unsigned) ((M + MT - 1) / MT),
                    (unsigned) (SP ? ks : 1));
    mmq_q4kt_kernel<NT, MT, KT, R, SP, W><<<grid, block, shmem, stream>>>(
            qsT, metaT, x, SP ? partials : dst, N, nkb, M, 0, kb_per_split, x_s1, dst_stride);
}

// cfg: 0 = 128/16/128 (default), 1 = 128/16/256, 2 = 128/8/128 (fallback)
// ks : 0 = pick automatically
int q4kt_mmq_launch(const void * qsT_v, const void * metaT_v, const float * x,
        float * dst, float * partials, int N, int nkb, int M,
        int x_s1, int dst_stride, int ks, int cfg, int nsm, hipStream_t stream) {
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
        switch (cfg) {
            case MMQ_CFG_256:  mmq_launch_one<128, 16, 256, 1, 0, 16>(qsT, metaT, x, dst, partials,
                                       N, nkb, M, x_s1, dst_stride, 1, nkb, stream); break;
            case MMQ_CFG_SAFE: mmq_launch_one<128,  8, 128, 1, 0, 20>(qsT, metaT, x, dst, partials,
                                       N, nkb, M, x_s1, dst_stride, 1, nkb, stream); break;
            default:           mmq_launch_one<128, 16, 128, 1, 0, 16>(qsT, metaT, x, dst, partials,
                                       N, nkb, M, x_s1, dst_stride, 1, nkb, stream); break;
        }
        return 1;
    }

    // split-K: only the main config carries the partials write path
    mmq_launch_one<128, 16, 128, 1, 1, 16>(qsT, metaT, x, dst, partials,
            N, nkb, M, x_s1, dst_stride, ks, kb_per_split, stream);

    const int threads = 256;
    const dim3 rblock(threads, 1, 1);
    const dim3 rgrid((unsigned) ((N + threads - 1) / threads), (unsigned) M, 1);
    mmq_q4kt_reduce<<<rgrid, rblock, 0, stream>>>(dst, partials, N, M, ks, dst_stride);
    return ks;
}

#endif // MMQ_DEVICE_BUILD
