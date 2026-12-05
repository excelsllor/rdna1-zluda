// dequant_bench2.cpp -- the "drop bit-exactness" variant from llm-awq / exllamav2, measured
// against the bit-exact kernel on gfx1010.  Test-only: it lives here, not in the tree, until
// the numbers justify promoting it.
//
// llm-awq dequantize_s4_to_fp16x2 (MIT, MIT HAN Lab) converts 8 int4 nibbles to a half2 pair
// with a single v_lop3_b32 + v_sub_f16: mask the nibbles into the even byte lanes, OR in the
// half constant 0x6400 (1024.0h), subtract 1024.  The subtraction is exact for 0..15, so the
// integers land in fp16 with no cvt at all.  exllamav2's dot22 (MIT, turboderp) does the same
// and applies the group scale with v_pk_fma_f16.
//
// Difference from the shipped kernel: the fp32 scale `d` and min `m` must be rounded to fp16
// before the packed multiply, and the arithmetic itself is fp16 (d*q - m in one v_pk_fma_f16).
// That is *not* bit-identical: d is a product of a half and a 6-bit integer and needs up to
// 17 significant bits, fp16 keeps 11.  The measured max relative deviation is printed.
#include "dequantize.cuh"
#include "dequantize-fast.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>

#define HIP_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSUCCESS_DUMMY) {} } while (0)

static const char * hipErr(hipError_t e) { return hipGetErrorString(e); }
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %d %s @%d\n", (int)e_, hipErr(e_), __LINE__); exit(1); } } while (0)

static __device__ __forceinline__ half2 as_h2(uint32_t u) {
    union { uint32_t u; half2 h; } cv; cv.u = u; return cv.h;
}
static __device__ __forceinline__ uint32_t as_u32(half2 h) {
    union { uint32_t u; half2 h; } cv; cv.h = h; return cv.u;
}

// int4 -> half2, AWQ style: 1 and_or + 1 v_pk_add_f16 per pair of nibbles
static __device__ __forceinline__ half2 n4_to_h2(uint32_t v) {
    const uint32_t u = (v & 0x000F000Fu) | 0x64006400u;   // v_and_or_b32
    return __hsub2(as_h2(u), __float2half2_rn(1024.0f)); // v_pk_add_f16
}

static __device__ __forceinline__ void dq_sb_q4_K_h2(const void * vx, int64_t ib, half * yy, int tid) {
    const block_q4_K * x = (const block_q4_K *) vx;
    const int il = tid >> 3;
    const int ir = tid & 7;

    const float dall = __low2half(x[ib].dm);
    const float dmin = __high2half(x[ib].dm);
    float d1f, m1f, d2f, m2f;
    scale_min_k4_pair(x[ib].scales, il, dall, dmin, d1f, m1f, d2f, m2f);

    const half2 d1 = __float2half2_rn(d1f), m1 = __float2half2_rn(-m1f);
    const half2 d2 = __float2half2_rn(d2f), m2 = __float2half2_rn(-m2f);

    const uint32_t q = *reinterpret_cast<const uint32_t *>(x[ib].qs + 32*il + 4*ir);

    // gather adjacent bytes into the two half lanes first (1 v_perm each), so no merge is
    // needed after the packed arithmetic: (b0,b1) and (b2,b3)
    const uint32_t p01 = __byte_perm(q, q, 0x0100);   // b0,b0,b1,b1
    const uint32_t p23 = __byte_perm(q, q, 0x0302);   // b2,b2,b3,b3

    const half2 lo0 = __hfma2(d1, n4_to_h2(p01),      m1);  // (y0,  y1)
    const half2 lo1 = __hfma2(d1, n4_to_h2(p23),      m1);  // (y2,  y3)
    const half2 hi0 = __hfma2(d2, n4_to_h2(p01 >> 4), m2);  // (y32, y33)
    const half2 hi1 = __hfma2(d2, n4_to_h2(p23 >> 4), m2);  // (y34, y35)

    half * y = yy + 64*il + 4*ir;
    uint2 a = { as_u32(lo0), as_u32(lo1) };
    uint2 b = { as_u32(hi0), as_u32(hi1) };
    *reinterpret_cast<uint2 *>(y +  0) = a;
    *reinterpret_cast<uint2 *>(y + 32) = b;
}

template<typename dst_t> __global__ void k_ref(const void * vx, dst_t * yy) { dequantize_q4_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<int WPB> __global__ void k_exact(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/32; if (ib >= nb) return;
    dq_sb_q4_K(vx, ib, yy + ib*QK_K, threadIdx.x & 31);
}
template<int WPB> __global__ void k_h2(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/32; if (ib >= nb) return;
    dq_sb_q4_K_h2(vx, ib, yy + ib*QK_K, threadIdx.x & 31);
}
__global__ void k_store(const void * __restrict__ vx, half * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    half * y = yy + i*QK_K;
    const uint32_t v = ((const uint8_t *)vx)[i*256];
    for (int k = 0; k < 2; ++k) *(uint4 *)(y + 128*k + 8*(threadIdx.x/8)*8 + 4*(threadIdx.x%8)) = make_uint4(v,v,v,v);
}

static int g_wpb = 4;
typedef void (*lan_fn)(const void *, half *, int64_t);
static void l_ref(const void * vx, half * y, int64_t nb) { k_ref<<<(int)nb, 32>>>(vx, y); }
static void l_exact(const void * vx, half * y, int64_t nb) {
    if (g_wpb == 1) k_exact<1><<<(int)nb, 32>>>(vx, y, nb); else k_exact<4><<<(int)((nb+3)/4), 128>>>(vx, y, nb);
}
static void l_h2(const void * vx, half * y, int64_t nb) {
    if (g_wpb == 1) k_h2<1><<<(int)nb, 32>>>(vx, y, nb); else k_h2<4><<<(int)((nb+3)/4), 128>>>(vx, y, nb);
}
static void l_store(const void * vx, half * y, int64_t nb) { k_store<<<(int)nb, 32>>>(vx, y); (void)nb; }

static double bench(lan_fn f, const void * vx, half * y, int64_t nb, int reps) {
    hipStream_t s; CK(hipStreamCreate(&s));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int i = 0; i < 3; ++i) f(vx, y, nb);
    CK(hipStreamSynchronize(s));
    CK(hipEventRecord(a, s));
    for (int i = 0; i < reps; ++i) f(vx, y, nb);
    CK(hipEventRecord(b, s)); CK(hipEventSynchronize(b));
    float ms = 0; CK(hipEventElapsedTime(&ms, a, b));
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b)); CK(hipStreamDestroy(s));
    return ms / reps;
}

int main(int argc, char ** argv) {
    const int64_t nb = argc > 1 ? atoll(argv[1]) : 2000000;
    const int reps = argc > 2 ? atoi(argv[2]) : 50;
    if (const char * w = getenv("DEQUANT_WPB")) g_wpb = atoi(w);

    const size_t sb = (size_t)nb*sizeof(block_q4_K), db = (size_t)nb*QK_K*sizeof(half);
    printf("Q4_K nb=%lld (%.0f MB quant -> %.0f MB fp16), WPB=%d\n", (long long)nb, sb/1048576.0, db/1048576.0, g_wpb);

    void *vx; half *y0, *y1, *y2;
    CK(hipMalloc(&vx, sb)); CK(hipMalloc(&y0, db)); CK(hipMalloc(&y1, db)); CK(hipMalloc(&y2, db));
    { std::vector<uint8_t> h(sb); uint32_t s = 999;
      for (size_t i = 0; i < sb; ++i) { s = s*1664525u + 1013904223u; h[i] = (uint8_t)(s>>24); }
      CK(hipMemcpy(vx, h.data(), sb, hipMemcpyHostToDevice)); }
    CK(hipMemset(y0, 0, db)); CK(hipMemset(y1, 0, db)); CK(hipMemset(y2, 0, db));

    const double t_ref = bench(l_ref, vx, y0, nb, reps);
    const double t_ex  = bench(l_exact, vx, y1, nb, reps);
    const double t_h2  = bench(l_h2, vx, y2, nb, reps);
    const double t_st  = bench(l_store, vx, y2, nb, reps);
    const int64_t nbytes = nb*(int64_t)(sizeof(block_q4_K)+512);
    printf("  reference (tree)          : %7.3f ms  %6.1f GB/s  %5.2f ns/sb\n", t_ref, nbytes/1e9/(t_ref/1000.0), t_ref*1e6/nb);
    printf("  bit-exact fast            : %7.3f ms  %6.1f GB/s  %5.2f ns/sb   %.2fx vs ref\n", t_ex, nbytes/1e9/(t_ex/1000.0), t_ex*1e6/nb, t_ref/t_ex);
    printf("  AWQ/exl2 fp16-domain      : %7.3f ms  %6.1f GB/s  %5.2f ns/sb   %.2fx vs ref, %.2fx vs exact\n", t_h2, nbytes/1e9/(t_h2/1000.0), t_h2*1e6/nb, t_ref/t_h2, t_ex/t_h2);
    printf("  store-only reference      : %7.3f ms  %6.1f GB/s  %5.2f ns/sb\n", t_st, nbytes/1e9/(t_st/1000.0), t_st*1e6/nb);

    std::vector<half> h0(nb*QK_K), h2v(nb*QK_K);
    CK(hipMemcpy(h0.data(), y0, db, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h2v.data(), y2, db, hipMemcpyDeviceToHost));
    int64_t nd = 0; double maxrel = 0, sumsq = 0, sumsq0 = 0;
    for (size_t i = 0; i < h0.size(); ++i) {
        const float a = __half2float(h0[i]), b = __half2float(h2v[i]);
        if (memcmp(&h0[i], &h2v[i], 2)) ++nd;
        const double rel = fabs(a-b) / (fabs(a) > 1e-4 ? fabs(a) : 1.0);
        if (rel > maxrel) maxrel = rel;
        sumsq += (a-b)*(a-b); sumsq0 += a*a;
    }
    printf("  fp16-domain vs reference  : %lld/%zu values differ, max rel %.2e, rms rel %.2e\n",
           (long long)nd, h0.size(), maxrel, sqrt(sumsq/sumsq0));
    return 0;
}
