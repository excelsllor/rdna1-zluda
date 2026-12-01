// ===========================================================================
// Q4_K_T MMQ skeleton -- design artefact, static analysis only (no GPU runs).
//
// Weight layout (Q4_K_T, produced by q4kt/tools/q4kt_pack.py):
//   qs plane   : qsT[(kb*8 + g)*N + row]  = uint4, 16 B = granule g of row `row`
//   meta plane : metaT[kb*N + row]        = uint4 { half d, half dmin, u8 sc[12] }
//   granule (c = g>>1, h = g&1):
//       low  nibbles of bytes 0..15 -> weights 64c + 16h + 0..15
//       high nibbles of bytes 0..15 -> weights 64c + 32 + 16h + 0..15
//   subblock s = k/32 owns (sc_s, m_s) from the 12 packed bytes (q4kt_scale_min).
//
// Mapping (why this is the natural MMQ for this layout):
//   * lane = output row.  32 lanes read 32 consecutive 16-byte granules = one
//     contiguous 512 B line per instruction -> the coalescing that made the
//     transposed layout worth it is preserved.
//   * M_TILE tokens live in the lane's registers (accumulators), R rows per lane.
//   * one K_TILE of activations lives in LDS, shared by all N_TILE rows of the
//     block -- that is the difference from MMV (T = 8..16, 1 k-block, 2 barriers
//     per 8 tokens; here 2 barriers per M_TILE tokens).
//   * deferred dequantisation exactly as in mmvq-q4kt.cu:
//         y_t += a_s * A_{s,t} + b_s * S_{s,t},  a_s = d*sc_s, b_s = -dmin*m_s
//     A accumulated from int4 unpacked to fp16, S = 32-value activation sums.
//   * the amortisation unit of the nibble unpack is ONE 8-value block (4 live
//     fp16 words), not one k-block: unpacking a whole k-block up front costs
//     128 live VGPR (that is what the MMV kernel does, and why it sits at
//     96 VGPR / 9 waves per SIMD).  Live registers here:
//         2*R*M_TILE (acc+A) + 4*R (unpacked) + 4 (x) + 2*R (ptrs) + ~6
//     -> M_TILE=8, R=1: ~32 VGPR;  M_TILE=16, R=1: ~48 VGPR.
// ===========================================================================
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <type_traits>

#define QK_K 256

// ---------------------------------------------------------------------------
// block decoding helpers: identical semantics to q4kt/mmvq-q4kt.cu
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float2 q4kt_dm(const uint32_t hx) {
    union { uint32_t u; __half2 h; } cvt; cvt.u = hx;
    return __half22float2(cvt.h);
}

// sc/mn of subblock j (0..7) out of the 12 packed bytes {h.y, h.z, h.w}
static __device__ __forceinline__ void q4kt_sm(int j, const uint4 h, float & a, float & b) {
    int sc, mn;
    if (j < 4) {
        sc = (int) ((h.y >> (8*j)) & 0x3f);
        mn = (int) ((h.z >> (8*j)) & 0x3f);
    } else {
        sc = (int) (((h.w >> (8*(j-4)))    & 0x0f) | (((h.y >> (8*(j-4)+6)) & 0x03) << 4));
        mn = (int) (((h.w >> (8*(j-4)+4)) & 0x0f) | (((h.z >> (8*(j-4)+6)) & 0x03) << 4));
    }
    const float2 dm = q4kt_dm(h.x);
    a =    dm.x * (float) sc;      // d * sc
    b = -  dm.y * (float) mn;      // -dmin * m
}

// int4 -> fp16 pair: (nib(byte0), nib(byte2)) of a word, unbiased
static __device__ __forceinline__ uint32_t q4kt_unbias(uint32_t h) {
    uint32_t r;
    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(h), "v"(0xE400E400u));
    return r;
}
static __device__ __forceinline__ uint32_t q4kt_h2(uint32_t w, int sh) {
    uint32_t r;
    asm("v_and_or_b32 %0, %1, %2, %3"
        : "=v"(r) : "v"(sh == 0 ? w : (w >> sh)), "v"(0x000F000Fu), "v"(0x64006400u));
    return q4kt_unbias(r);
}

// (a) v_fma_mix_f32: fp16 operands, fp32 accumulator.  ONE mac per instruction
//     (op_sel picks one half of each source), one issue slot.
static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]" : "+v"(acc) : "v"(w), "v"(x));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "+v"(acc) : "v"(w), "v"(x));
    return acc;
}
// (b) v_pk_fma_f16 into a half2 accumulator: half .lo keeps the even weights,
//     half .hi the odd ones, folded with one v_add_f16 per subblock.
static __device__ __forceinline__ uint32_t q4kt_dot_h2_pk(uint32_t acc2, uint32_t w, uint32_t x) {
    uint32_t r;
    asm("v_pk_fma_f16 %0, %1, %2, %0" : "=v"(r) : "v"(w), "v"(x));
    return r;
}

// four nibble pairs of one qs word -> 4 x (2 weights), consumed against one
// 128-bit LDS read (which holds the 8 activations as [0,2,4,6,1,3,5,7])
template <int DOT>
static __device__ __forceinline__ void mmq_dot4(float & acc, uint32_t u0, uint32_t u1,
        uint32_t u2, uint32_t u3, const uint4 & xv) {
#if DOT == 0
    acc = q4kt_dot_h2(acc, u0, xv.x);
    acc = q4kt_dot_h2(acc, u1, xv.y);
    acc = q4kt_dot_h2(acc, u2, xv.z);
    acc = q4kt_dot_h2(acc, u3, xv.w);
#else
    uint32_t v = *((uint32_t *) &acc);
    v = q4kt_dot_h2_pk(v, u0, xv.x);
    v = q4kt_dot_h2_pk(v, u1, xv.y);
    v = q4kt_dot_h2_pk(v, u2, xv.z);
    v = q4kt_dot_h2_pk(v, u3, xv.w);
    *((uint32_t *) &acc) = v;
#endif
}

// compile-time for over the token index: the token loop MUST be unrolled, else
// LLVM hoists every unpacked weight of the k-block out of it (128 live VGPR).
template <int T> struct Toks {
    template <class F> static __device__ __forceinline__ void run(F f) {
        Toks<T-1>::run(f); f(std::integral_constant<int, T-1>{});
    }
};
template <> struct Toks<0> { template <class F> static __device__ __forceinline__ void run(F) {} };

// ---------------------------------------------------------------------------
// fill: M_TILE x K_TILE activations of one K-tile into LDS.  Every 8-value block
// is stored as [0,2,4,6,1,3,5,7] so that one ds_read_b128 hands over exactly the
// four half2 pairs that one qs word produces.  Every LDS read in the compute
// loop is wave-uniform (same address in all 32 lanes) -> broadcast, i.e. zero
// bank conflicts for any token/K tiling.
// ---------------------------------------------------------------------------
template <int M_TILE, int K_TILE, int NTHREADS>
static __device__ __forceinline__ void mmq_fill(
        const float * __restrict__ x, half * __restrict__ X, float * __restrict__ S,
        const int kb, const int sub, const int j0, const int M,
        const int64_t x_s1, const int tid) {
    constexpr int NBLK = K_TILE / 8;                  // 8-value blocks per tile
    const int kbase = kb*QK_K + sub*K_TILE;
#pragma unroll 1
    for (int s = tid; s < M_TILE*NBLK; s += NTHREADS) {
        const int t = s / NBLK;                       // token
        const int q = s % NBLK;                       // 8-value block inside tile
        const int j = j0 + t;
        uint4 v = make_uint4(0, 0, 0, 0);
        float sum = 0.0f;
        if (j < M) {
            const float * xp = x + (int64_t) j*x_s1 + kbase + q*8;
            const float4 p0 = *(const float4 *) xp;
            const float4 p1 = *(const float4 *) (xp + 4);
            const __half2 h0 = __floats2half2_rn(p0.x, p0.z);   // v0,v2
            const __half2 h1 = __floats2half2_rn(p1.x, p1.z);   // v4,v6
            const __half2 h2 = __floats2half2_rn(p0.y, p0.w);   // v1,v3
            const __half2 h3 = __floats2half2_rn(p1.y, p1.w);   // v5,v7
            v.x = *((const uint32_t *) &h0);
            v.y = *((const uint32_t *) &h1);
            v.z = *((const uint32_t *) &h2);
            v.w = *((const uint32_t *) &h3);
            sum = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        }
        *(uint4 *) (X + t*K_TILE + q*8) = v;
        sum += __shfl_xor(sum, 1);
        sum += __shfl_xor(sum, 2);
        if ((q & 3) == 0) {
            S[t*(K_TILE/32) + (q >> 2)] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// MMQ kernel
//   N_TILE : threads per block (one lane = one row)
//   M_TILE : tokens per lane      (= accumulators per lane per row)
//   K_TILE : activations tile, divides 256 (256 / 128 / 64)
//   R      : rows per lane        (granules per lane; x is shared by them)
//   DOT    : 0 = fma_mix_f32, 1 = pk_fma_f16
//   SPLIT  : 0 = write dst, 1 = write partials for split-K
//   WAVES  : min waves per SIMD requested from the register allocator
//
// Only 9 kernel arguments on purpose: SGPR 42 -> sgpr_alloc 48 -> 16 waves/SIMD,
// and <=40 would give the full 20 (SGPR budget 800/SIMD).  Strides are implied
// (contiguous x and dst), the split-K flag is a template parameter.
// ---------------------------------------------------------------------------
template <int N_TILE, int M_TILE, int K_TILE, int R, int DOT, int SPLIT, int WAVES, int TU = 1>
__launch_bounds__(N_TILE, WAVES)
__global__ void mmq_q4kt_kernel(
        const uint4 * __restrict__ qsT,      // qs plane
        const uint4 * __restrict__ metaT,    // meta plane
        const float * __restrict__ x,        // [M][K] f32, contiguous
        float       * __restrict__ out,      // [M][N] f32 (or [ks][M][N] partials)
        const int N, const int nkb, const int M,
        const int kb0, const int kb1) {
    constexpr int NW   = N_TILE / 32;
    constexpr int NCK  = K_TILE / 64;        // 64-value chunks per K-tile
    constexpr int NSUB = QK_K / K_TILE;      // sub-tiles per k-block
    constexpr int NS   = K_TILE / 32;        // 32-value sums per token per tile
    const int     K    = nkb*QK_K;           // x row stride / dst row stride is N

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j0   = (int) blockIdx.y * M_TILE;

    // R rows per lane: wave `warp` owns rows [warp*R*32, +R*32), one 32-row
    // chunk per r -- same row mapping as the MMV kernel.
    int  row[R];
    bool rowok[R];
    const uint4 * qp[R];
    const uint4 * mp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (int) blockIdx.x * (N_TILE*R) + (warp*R + r)*32 + lane;
        rowok[r] = rr < N;
        row[r]   = rowok[r] ? rr : N - 1;
        qp[r] = qsT   + (int64_t) kb0 * 8 * N + row[r];   // per-lane pointers stay in
        mp[r] = metaT + (int64_t) kb0 * N     + row[r];   // VGPR -> SGPR stays low
    }

    extern __shared__ __align__(16) char smem[];
    half  * const X = (half *) smem;                       // [M_TILE][K_TILE]
    float * const S = (float *) (X + M_TILE*K_TILE);       // [M_TILE][NS]

    float acc[R][M_TILE];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < M_TILE; ++t) acc[r][t] = 0.0f;
    }

    for (int kb = kb0; kb < kb1; ++kb) {
        uint4 h[R];
#pragma unroll
        for (int r = 0; r < R; ++r) h[r] = *mp[r];        // d, dmin, 12 scale bytes
#pragma unroll
        for (int sub = 0; sub < NSUB; ++sub) {
            __syncthreads();
            mmq_fill<M_TILE, K_TILE, N_TILE>(x, X, S, kb, sub, j0, M, K, threadIdx.x);
            __syncthreads();

#pragma unroll
            for (int cl = 0; cl < NCK; ++cl) {
                const int cabs = sub*NCK + cl;            // 64-value chunk in the k-block
                float a[2][R], b[2][R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q4kt_sm(2*cabs + 0, h[r], a[0][r], b[0][r]);  // subblock 2C   (low nibbles)
                    q4kt_sm(2*cabs + 1, h[r], a[1][r], b[1][r]);  // subblock 2C+1 (high nibbles)
                }
                const int lo = 64*cl;                     // local offset inside the tile

                // p = 0: low nibbles (subblock 2C), p = 1: high nibbles (2C+1).
                // One subblock at a time keeps a single M_TILE-sized temporary
                // alive instead of two -> 2*R*M_TILE VGPR, not 3*R*M_TILE.
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    float A[R][M_TILE];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int t = 0; t < M_TILE; ++t) A[r][t] = 0.0f;
                    }
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                        for (int wp = 0; wp < 2; ++wp) {
                            const int lx = lo + 16*hh + 8*wp + 32*p;
                            const int sh = p ? 4 : 0;
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const uint4 qv = qp[r][(int64_t) (2*cabs + hh)*N];
                                const uint32_t w0 = wp ? qv.z : qv.x;
                                const uint32_t w1 = wp ? qv.w : qv.y;
                                const uint32_t u0 = q4kt_h2(w0, sh);       // 8 weights
                                const uint32_t u1 = q4kt_h2(w1, sh);
                                const uint32_t u2 = q4kt_h2(w0, sh + 8);
                                const uint32_t u3 = q4kt_h2(w1, sh + 8);
                                if (TU) {
                                    Toks<M_TILE>::run([&](auto tc) {
                                        constexpr int t = decltype(tc)::value;
                                        const uint4 xv = *(const uint4 *) (X + t*K_TILE + lx);
                                        mmq_dot4<DOT>(A[r][t], u0, u1, u2, u3, xv);
                                    });
                                } else {
#pragma unroll 1
                                    for (int t = 0; t < M_TILE; ++t) {
                                        const uint4 xv = *(const uint4 *) (X + t*K_TILE + lx);
                                        mmq_dot4<DOT>(A[r][t], u0, u1, u2, u3, xv);
                                    }
                                }
                            }
                        }
                    }
                    // epilogue of this subblock: deferred dequantisation
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int t = 0; t < M_TILE; ++t) {
#if DOT == 1
                            const float Ah = (float) __low2float(*((__half2 *) &A[r][t])) +
                                             (float) __high2float(*((__half2 *) &A[r][t]));
#else
                            const float Ah = A[r][t];
#endif
                            acc[r][t] += a[p][r]*Ah + b[p][r]*S[t*NS + 2*cl + p];
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) { qp[r] += 8*N; mp[r] += N; }
    }

    // ---- store ------------------------------------------------------------
    const int64_t obase = SPLIT ? (int64_t) blockIdx.z * M * N : 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            const int j = j0 + t;
            if (rowok[r] && j < M) out[obase + (int64_t) j*N + row[r]] = acc[r][t];
        }
    }
}

// deterministic two-pass reduction for split-K (same contract as the MMV one)
__global__ void mmq_q4kt_reduce(float * __restrict__ dst, const float * __restrict__ partials,
        const int N, const int M, const int ks) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int j   = blockIdx.y;
    if (row >= N || j >= M) return;
    float v = 0.0f;
    for (int s = 0; s < ks; ++s) v += partials[((int64_t) s*M + j)*N + row];
    dst[(int64_t) j*N + row] = v;
}

// ---------------------------------------------------------------------------
// design table: every row below is one instantiation the static analyser
// measures (VGPR / SGPR / LDS / waves / instructions per 32 weights x token).
// ---------------------------------------------------------------------------
#define MMQ_INST(nt, mt, kt, r, d, sp, w, tu) \
    template __global__ void mmq_q4kt_kernel<nt, mt, kt, r, d, sp, w, tu>( \
        const uint4 *, const uint4 *, const float *, float *, \
        const int, const int, const int, const int, const int)

MMQ_INST(128,8,256,1,0,0,20,1);   // M 16..64  : 8 acc/token, max occupancy
MMQ_INST(128,16,256,1,0,0,20,1);   // M 32..128 : 16 acc, ask for 20 waves
MMQ_INST(128,16,256,1,0,0,16,1);   // M 32..128 : 16 waves
MMQ_INST(128,32,256,1,0,0,12,1);   // M 128..512
MMQ_INST(128,16,128,1,0,0,16,1);   // half k-block per barrier
MMQ_INST(256,16,256,1,0,0,16,1);   // 8 warps per block
MMQ_INST(128,8,256,2,0,0,16,1);   // R=2: x shared by two rows
MMQ_INST(128,16,256,1,1,0,16,1);   // variant (b): fp16 accumulator
MMQ_INST(128,16,256,1,0,1,16,1);   // split-K write path

// ---- probes: WAVES = 1 leaves the allocator uncapped (natural demand) ----
MMQ_INST(128,4,256,1,0,0,1,1);
MMQ_INST(128,8,256,1,0,0,1,1);
MMQ_INST(128,16,256,1,0,0,1,1);
MMQ_INST(128,16,128,1,0,0,1,1);
MMQ_INST(128,8,256,2,0,0,1,1);

// TU = 0: token loop kept rolled -- the allocator is then free to hoist the whole
// k-block's nibble unpack out of it (that is the 96-VGPR MMV shape).
MMQ_INST(128,  8, 256, 1, 0, 0, 16, 0);
MMQ_INST(128, 16, 256, 1, 0, 0, 12, 0);
MMQ_INST(128, 16, 256, 1, 0, 0, 16, 0);
MMQ_INST(128, 32, 256, 1, 0, 0, 12, 0);
MMQ_INST(128, 16, 256, 1, 0, 0, 10, 0);
MMQ_INST(128, 24, 256, 1, 0, 0, 10, 0);
MMQ_INST(128, 16, 256, 1, 1, 0, 12, 0);
MMQ_INST(128, 16, 128, 1, 0, 0, 12, 0);
