// Variant matrix v2: rolled / partly-rolled chunk loop, token batching, dm hoisting.
#include "common.cuh"
#include "quantize.cuh"
#include "mmvq.cuh"
#include "mmvq-q4kt.cuh"

#include <cstdint>

static __device__ __forceinline__ float2 q4kt_dm_x(const uint32_t hx) {
    union { uint32_t u; __half2 h; } cvt;
    cvt.u = hx;
    return __half22float2(cvt.h);
}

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

static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    return acc;
}

// scale/min of subblock J (runtime J), dm = {d, dmin} of the k-block hoisted
static __device__ __forceinline__ void q4kt_sm_rt(const uint4 h, const float2 dm, const int J,
                                                  float & a, float & b) {
    const int i = J & 3;
    int sc, mn;
    if (J >= 4) {
        sc = (int) (((h.w >> (8*i)) & 0x0f) | (((h.y >> (8*i + 6)) & 0x03) << 4));
        mn = (int) (((h.w >> (8*i + 4)) & 0x0f) | (((h.z >> (8*i + 6)) & 0x03) << 4));
    } else {
        sc = (int) ((h.y >> (8*i)) & 0x3f);
        mn = (int) ((h.z >> (8*i)) & 0x3f);
    }
    a =   dm.x * (float) sc;
    b = - dm.y * (float) mn;
}

template <int J>
static __device__ __forceinline__ void q4kt_sm(const uint4 h, float & a, float & b) {
    int sc, mn;
    if (J < 4) {
        sc = (int) ((h.y >> (8*J)) & 0x3f);
        mn = (int) ((h.z >> (8*J)) & 0x3f);
    } else {
        sc = (int) (((h.w >> (8*(J - 4))) & 0x0f) | (((h.y >> (8*(J - 4) + 6)) & 0x03) << 4));
        mn = (int) (((h.w >> (8*(J - 4) + 4)) & 0x0f) | (((h.z >> (8*(J - 4) + 6)) & 0x03) << 4));
    }
    const float2 dm = q4kt_dm_x(h.x);
    a =   dm.x * (float) sc;
    b = - dm.y * (float) mn;
}

template <int T, int R, int STEP>
static __device__ __forceinline__ void q4kt_mmv_c_rt(
        const uint4 * __restrict__ qsT, const uint4 (&h)[R], const float2 (&dm)[R],
        const half * __restrict__ X, const float * __restrict__ S,
        const int C, const int kb, const int nrows, const int (&row)[R], float (&acc)[R][T]) {
    float Alo[R][T], Ahi[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { Alo[r][t] = 0.0f; Ahi[r][t] = 0.0f; }
    }
    const int g = kb*8 + 2*C;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        uint4 qv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qv[r] = qsT[(int64_t) (g + hh)*nrows + row[r]];
        }
        const int base = 64*C + 16*hh;
#pragma unroll
        for (int wp = 0; wp < 2; ++wp) {
            uint32_t l0[R], l1[R], l2[R], l3[R], e0[R], e1[R], e2[R], e3[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 q = qv[r];
                const uint32_t w0 = wp == 0 ? q.x : q.z;
                const uint32_t w1 = wp == 0 ? q.y : q.w;
                l0[r] = q4kt_h2(w0,  0); l1[r] = q4kt_h2(w1,  0);
                l2[r] = q4kt_h2(w0,  8); l3[r] = q4kt_h2(w1,  8);
                e0[r] = q4kt_h2(w0,  4); e1[r] = q4kt_h2(w1,  4);
                e2[r] = q4kt_h2(w0, 12); e3[r] = q4kt_h2(w1, 12);
            }
            const int lo = base + 8*wp;
            const int hi = lo + 32;
#pragma unroll
            for (int t = 0; t < T; t += STEP) {
                uint4 xl[STEP], xh[STEP];
#pragma unroll
                for (int s = 0; s < STEP; ++s) {
                    xl[s] = *(const uint4 *) (X + (t + s)*QK_K + lo);
                    xh[s] = *(const uint4 *) (X + (t + s)*QK_K + hi);
                }
#pragma unroll
                for (int s = 0; s < STEP; ++s) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float al = Alo[r][t + s];
                        al = q4kt_dot_h2(al, l0[r], xl[s].x);
                        al = q4kt_dot_h2(al, l1[r], xl[s].y);
                        al = q4kt_dot_h2(al, l2[r], xl[s].z);
                        al = q4kt_dot_h2(al, l3[r], xl[s].w);
                        Alo[r][t + s] = al;
                        float ah = Ahi[r][t + s];
                        ah = q4kt_dot_h2(ah, e0[r], xh[s].x);
                        ah = q4kt_dot_h2(ah, e1[r], xh[s].y);
                        ah = q4kt_dot_h2(ah, e2[r], xh[s].z);
                        ah = q4kt_dot_h2(ah, e3[r], xh[s].w);
                        Ahi[r][t + s] = ah;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float alo, blo, ahi, bhi;
        q4kt_sm_rt(h[r], dm[r], 2*C + 0, alo, blo);
        q4kt_sm_rt(h[r], dm[r], 2*C + 1, ahi, bhi);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] += alo*Alo[r][t] + blo*S[t*8 + 2*C + 0];
            acc[r][t] += ahi*Ahi[r][t] + bhi*S[t*8 + 2*C + 1];
        }
    }
}

template <int C, int T, int R, int STEP>
static __device__ __forceinline__ void q4kt_mmv_c(
        const uint4 * __restrict__ qsT, const uint4 (&h)[R], const float2 (&dm)[R],
        const half * __restrict__ X, const float * __restrict__ S,
        const int kb, const int nrows, const int (&row)[R], float (&acc)[R][T]) {
    q4kt_mmv_c_rt<T, R, STEP>(qsT, h, dm, X, S, C, kb, nrows, row, acc);
}

template <int T, int NW>
static __device__ __forceinline__ void q4kt_fill(
        const float * __restrict__ x, half * __restrict__ X, float * __restrict__ S,
        const int kb, const int j0, const int ncols, const int64_t x_s1, const int tid) {
#pragma unroll 1
    for (int s = tid; s < T*32; s += 32*NW) {
        const int t = s >> 5;
        const int q = s & 31;
        const int j = j0 + t;
        uint4 v;
        float sum = 0.0f;
        if (j < ncols) {
            const float * xp = x + (int64_t) j*x_s1 + kb*QK_K + q*8;
            const float4 p0 = *(const float4 *) xp;
            const float4 p1 = *(const float4 *) (xp + 4);
            __half2 h0 = __floats2half2_rn(p0.x, p0.z);
            __half2 h1 = __floats2half2_rn(p1.x, p1.z);
            __half2 h2 = __floats2half2_rn(p0.y, p0.w);
            __half2 h3 = __floats2half2_rn(p1.y, p1.w);
            uint4 u;
            u.x = *((const uint32_t *) &h0);
            u.y = *((const uint32_t *) &h1);
            u.z = *((const uint32_t *) &h2);
            u.w = *((const uint32_t *) &h3);
            v = u;
            sum = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        } else {
            v = make_uint4(0, 0, 0, 0);
        }
        *(uint4 *) (X + t*QK_K + q*8) = v;
        sum += __shfl_xor(sum, 1);
        sum += __shfl_xor(sum, 2);
        if ((q & 3) == 0) {
            S[t*8 + (q >> 2)] = sum;
        }
    }
}

// CSTEP = 4: four chunks unrolled (current code); 1 or 2: chunk loop rolled.
// STEP  = tokens per LDS batch (2 = current).
template <int T, int R, int NW, int MINW, int STEP, int CSTEP>
__launch_bounds__(32*NW, MINW)
__global__ void q4kt_kernel(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const float * __restrict__ x,
        float * __restrict__ dst, float * __restrict__ partials,
        const int nrows, const int nkb, const int64_t x_s1, const int64_t dst_stride,
        const int kb_per_split, const int ksplit, const int ncols,
        const int ncols_pad) {
    const int j0 = (int) blockIdx.z * T;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb0  = (int) blockIdx.y * kb_per_split;
    if (kb0 >= nkb) {
        return;
    }
    const int kb1 = min(kb0 + kb_per_split, nkb);

    extern __shared__ __align__(16) char q4kt_smem[];
    half  * const X = (half *) q4kt_smem;
    float * const S = (float *) (X + T*QK_K);

    int  row[R];
    bool act[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = blockIdx.x*(32*NW*R) + (warp*R + r)*32 + lane;
        act[r] = rr < nrows;
        row[r] = act[r] ? rr : (nrows - 1);
    }

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb = kb0; kb < kb1; ++kb) {
        __syncthreads();
        q4kt_fill<T, NW>(x, X, S, kb, j0, ncols, x_s1, tid);
        __syncthreads();

        uint4 h[R];
        float2 dm[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            h[r] = metaT[(int64_t) kb*nrows + row[r]];
            dm[r] = q4kt_dm_x(h[r].x);
        }
#pragma unroll 1
        for (int C = 0; C < 4; C += CSTEP) {
#pragma unroll
            for (int c = 0; c < CSTEP; ++c) {
                q4kt_mmv_c_rt<T, R, STEP>(qsT, h, dm, X, S, C + c, kb, nrows, row, acc);
            }
        }
    }
    if (ksplit == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int j = j0 + t;
                if (act[r] && j < ncols) {
                    dst[(int64_t) j*dst_stride + row[r]] = acc[r][t];
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int j = j0 + t;
                if (act[r] && j < ncols) {
                    partials[((int64_t) blockIdx.y*ncols_pad + (j0 + t))*nrows + row[r]] = acc[r][t];
                }
            }
        }
    }
}

// ---- lean-signature variant: 7 args (needs x_s1 = nkb*QK_K, dst_stride = nrows,
//      ksplit == 1).  Only exists to test whether the SGPR count drops far enough
//      to make 20 waves reachable once VGPR is 48 (MINW=20).
template <int T, int R, int NW, int MINW, int STEP, int CSTEP>
__launch_bounds__(32*NW, MINW)
__global__ void q4kt_kernel_lean(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const float * __restrict__ x, float * __restrict__ dst,
        const int nrows, const int nkb, const int ncols) {
    const int64_t x_s1 = (int64_t) nkb * QK_K;
    const int j0 = (int) blockIdx.z * T;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    extern __shared__ __align__(16) char q4kt_smem[];
    half  * const X = (half *) q4kt_smem;
    float * const S = (float *) (X + T*QK_K);

    int  row[R];
    bool act[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = blockIdx.x*(32*NW*R) + (warp*R + r)*32 + lane;
        act[r] = rr < nrows;
        row[r] = act[r] ? rr : (nrows - 1);
    }
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[r][t] = 0.0f; }
    }
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
        q4kt_fill<T, NW>(x, X, S, kb, j0, ncols, x_s1, tid);
        __syncthreads();

        uint4 h[R];
        float2 dm[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            h[r] = metaT[(int64_t) kb*nrows + row[r]];
            dm[r] = q4kt_dm_x(h[r].x);
        }
#pragma unroll 1
        for (int C = 0; C < 4; C += CSTEP) {
#pragma unroll
            for (int c = 0; c < CSTEP; ++c) {
                q4kt_mmv_c_rt<T, R, STEP>(qsT, h, dm, X, S, C + c, kb, nrows, row, acc);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int j = j0 + t;
            if (act[r] && j < ncols) {
                dst[(int64_t) j*nrows + row[r]] = acc[r][t];
            }
        }
    }
}

// ---- forced instantiations: label encoded in the symbol for the report ----
#define K(T_, R_, W_, S_, C_) (void *) &q4kt_kernel<T_, R_, 4, W_, S_, C_>
__attribute__((used)) static void * refs2[] = {
    K(8, 1, 16, 2, 1),   // rolled chunks, 2 tokens/batch, 16 waves requested
    K(8, 1, 20, 2, 1),   // rolled, 20 waves requested
    K(8, 1, 16, 1, 1),   // rolled, 1 token/batch
    K(8, 1, 16, 2, 2),   // unroll chunks by 2
    K(8, 1, 14, 2, 2),
    K(8, 1, 12, 2, 2),
    K(8, 1, 16, 2, 4),   // fully unrolled chunks (reference, = old shape)
    K(16, 1, 16, 2, 1),  // T=16 rolled, 16 waves
    K(16, 1, 12, 2, 1),
    K(16, 1,  8, 2, 1),
    K(16, 1,  5, 2, 4),  // T=16 as shipped
    K( 4, 1, 16, 2, 1),  // T=4 rolled
    K( 4, 1, 12, 2, 4),  // T=4 as shipped
    K( 2, 1, 16, 2, 4),  // T=2 as shipped
    K( 2, 1, 16, 2, 1),  // T=2 rolled
};
#define KL(T_, W_, S_, C_) (void *) &q4kt_kernel_lean<T_, 1, 4, W_, S_, C_>
__attribute__((used)) static void * refs3[] = {
    KL(8, 20, 2, 1),
    KL(8, 16, 2, 1),
    KL(8, 12, 2, 1),
};
