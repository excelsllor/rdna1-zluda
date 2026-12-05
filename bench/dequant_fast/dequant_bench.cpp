// dequant_bench.cpp -- standalone HIP microbenchmark of the ggml-cuda dequantise
// kernels that feed the hipBLAS (dequant+gemm) route on RDNA1/gfx1010.
//
// It #includes the tree's dequantize.cuh (reference kernels) and dequantize-fast.cuh
// (candidate kernels) and re-instantiates the *exactly* same launch geometry as
// convert.cu's dequantize_row_qX_K_cuda(), so what is measured is the tree's code.
//
// modes:
//   bench <type> <nb> [reps]   time reference, fast (WPB via env DEQUANT_WPB) and a
//                              memory-bound store reference
//   check <type> <nb>          bit-exactness: memcmp(fast, reference) over the whole output
//
// type: q2k q3k q4k q5k q6k
#include "dequantize.cuh"
#include "dequantize-fast.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#define HIP_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d: %s at line %d\n", (int)e_, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------------------
// reference kernels: identical body + launch geometry to convert.cu
// ---------------------------------------------------------------------------
template<typename dst_t> __global__ void k_q2_K(const void * vx, dst_t * yy) { dequantize_q2_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void k_q3_K(const void * vx, dst_t * yy) { dequantize_q3_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void k_q4_K(const void * vx, dst_t * yy) { dequantize_q4_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void k_q5_K(const void * vx, dst_t * yy) { dequantize_q5_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void k_q6_K(const void * vx, dst_t * yy) { dequantize_q6_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }

// candidate kernels: same geometry as convert-dequant-fast.cu
template<int WPB> __global__ void f_q2_K(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/64; if (ib >= nb) return;
    dq_sb_q2_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63);
}
template<int WPB> __global__ void f_q3_K(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/64; if (ib >= nb) return;
    dq_sb_q3_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63);
}
template<int WPB> __global__ void f_q4_K(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/32; if (ib >= nb) return;
    dq_sb_q4_K(vx, ib, yy + ib*QK_K, threadIdx.x & 31);
}
template<int WPB> __global__ void f_q5_K(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/64; if (ib >= nb) return;
    dq_sb_q5_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63);
}
template<int WPB> __global__ void f_q6_K(const void * vx, half * yy, int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x*WPB + threadIdx.x/64; if (ib >= nb) return;
    dq_sb_q6_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63);
}

// memory-bound reference: same output volume, no dequant maths
template<typename dst_t> __global__ void k_store(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    dst_t * y = yy + i*QK_K;
    const uint8_t * x = (const uint8_t *)vx + i*256;
    const uint32_t v = (uint32_t)x[0];
    for (int k = 0; k < 2; ++k) {
        *(uint4 *)(y + 128*k + 8*(threadIdx.x/8)*8 + 4*(threadIdx.x%8)) = make_uint4(v, v, v, v);
    }
}

enum qtype { Q2K, Q3K, Q4K, Q5K, Q6K };

static const char * tname(qtype t) {
    switch (t) { case Q2K: return "Q2_K"; case Q3K: return "Q3_K"; case Q4K: return "Q4_K"; case Q5K: return "Q5_K"; default: return "Q6_K"; }
}
static int tsize(qtype t) {
    switch (t) { case Q2K: return (int)sizeof(block_q2_K); case Q3K: return (int)sizeof(block_q3_K); case Q4K: return (int)sizeof(block_q4_K); case Q5K: return (int)sizeof(block_q5_K); default: return (int)sizeof(block_q6_K); }
}
static int tnthr(qtype t) { return t == Q4K ? 32 : 64; }

typedef void (*lan_fn)(qtype, const void *, half *, int64_t, hipStream_t);

static int g_wpb = 4;

static void launch_orig(qtype t, const void * vx, half * y, int64_t nb, hipStream_t s) {
    switch (t) {
        case Q2K: k_q2_K<<<(int)nb, 64, 0, s>>>((const block_q2_K *)vx, y); break;
        case Q3K: k_q3_K<<<(int)nb, 64, 0, s>>>((const block_q3_K *)vx, y); break;
        case Q4K: k_q4_K<<<(int)nb, 32, 0, s>>>((const block_q4_K *)vx, y); break;
        case Q5K: k_q5_K<<<(int)nb, 64, 0, s>>>((const block_q5_K *)vx, y); break;
        case Q6K: k_q6_K<<<(int)nb, 64, 0, s>>>((const block_q6_K *)vx, y); break;
    }
}

static void launch_fast(qtype t, const void * vx, half * y, int64_t nb, hipStream_t s) {
    const unsigned g4 = (unsigned)((nb + g_wpb - 1) / g_wpb);
    const unsigned g2 = (unsigned)((nb + 1) / 2);
    switch (t) {
        case Q2K: if (g_wpb == 1) f_q2_K<1><<<(unsigned)nb, 64, 0, s>>>((const block_q2_K *)vx, y, nb);
                  else if (g_wpb == 2) f_q2_K<2><<<g2, 128, 0, s>>>((const block_q2_K *)vx, y, nb);
                  else f_q2_K<4><<<g4, 256, 0, s>>>((const block_q2_K *)vx, y, nb); break;
        case Q3K: if (g_wpb == 1) f_q3_K<1><<<(unsigned)nb, 64, 0, s>>>((const block_q3_K *)vx, y, nb);
                  else if (g_wpb == 2) f_q3_K<2><<<g2, 128, 0, s>>>((const block_q3_K *)vx, y, nb);
                  else f_q3_K<4><<<g4, 256, 0, s>>>((const block_q3_K *)vx, y, nb); break;
        case Q4K: if (g_wpb == 1) f_q4_K<1><<<(unsigned)nb, 32, 0, s>>>((const block_q4_K *)vx, y, nb);
                  else if (g_wpb == 2) f_q4_K<2><<<g2, 64, 0, s>>>((const block_q4_K *)vx, y, nb);
                  else f_q4_K<4><<<g4, 128, 0, s>>>((const block_q4_K *)vx, y, nb); break;
        case Q5K: if (g_wpb == 1) f_q5_K<1><<<(unsigned)nb, 64, 0, s>>>((const block_q5_K *)vx, y, nb);
                  else if (g_wpb == 2) f_q5_K<2><<<g2, 128, 0, s>>>((const block_q5_K *)vx, y, nb);
                  else f_q5_K<4><<<g4, 256, 0, s>>>((const block_q5_K *)vx, y, nb); break;
        case Q6K: if (g_wpb == 1) f_q6_K<1><<<(unsigned)nb, 64, 0, s>>>((const block_q6_K *)vx, y, nb);
                  else if (g_wpb == 2) f_q6_K<2><<<g2, 128, 0, s>>>((const block_q6_K *)vx, y, nb);
                  else f_q6_K<4><<<g4, 256, 0, s>>>((const block_q6_K *)vx, y, nb); break;
    }
}

static void launch_store(qtype t, const void * vx, half * y, int64_t nb, hipStream_t s) {
    (void)t;
    k_store<<<(int)nb, 32, 0, s>>>(vx, y);
}

static double bench(lan_fn fn, qtype t, const void * vx, half * y, int64_t nb, int reps, int64_t * nbytes_out) {
    hipStream_t s; HIP_CHECK(hipStreamCreate(&s));
    hipEvent_t a, b; HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b));
    for (int i = 0; i < 3; ++i) fn(t, vx, y, nb, s);
    HIP_CHECK(hipStreamSynchronize(s));
    HIP_CHECK(hipEventRecord(a, s));
    for (int i = 0; i < reps; ++i) fn(t, vx, y, nb, s);
    HIP_CHECK(hipEventRecord(b, s));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    HIP_CHECK(hipEventDestroy(a)); HIP_CHECK(hipEventDestroy(b)); HIP_CHECK(hipStreamDestroy(s));
    const int64_t nbytes = nb * ((int64_t)tsize(t) + 512);
    *nbytes_out = nbytes;
    return (double)ms / reps;
}

static void fill(uint8_t * p, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) { s = s*1664525u + 1013904223u; p[i] = (uint8_t)(s >> 24); }
}

int main(int argc, char ** argv) {
    if (argc < 2) { printf("usage: %s bench|check <q2k|q3k|q4k|q5k|q6k> <nb> [reps]  (DEQUANT_WPB=1|2|4)\n", argv[0]); return 2; }
    const char * mode = argv[1];
    if (const char * w = getenv("DEQUANT_WPB")) g_wpb = atoi(w);

    if (strcmp(mode, "gemmbw") == 0) {
        const int64_t mb = argc > 2 ? atoll(argv[2]) : 4096;
        half * d = nullptr; HIP_CHECK(hipMalloc(&d, mb*1024*1024));
        HIP_CHECK(hipMemset(d, 0, mb*1024*1024));
        hipStream_t s; HIP_CHECK(hipStreamCreate(&s));
        hipEvent_t a, b; HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b));
        HIP_CHECK(hipEventRecord(a, s));
        for (int i = 0; i < 5; ++i) HIP_CHECK(hipMemsetAsync(d, 0, mb*1024*1024, s));
        HIP_CHECK(hipEventRecord(b, s)); HIP_CHECK(hipEventSynchronize(b));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, a, b));
        printf("hipMemset %.0f MB: %.3f ms/iter, %.1f GB/s\n", (double)mb, ms/5, (double)mb/1024.0/(ms/5/1000.0));
        return 0;
    }

    if (argc < 4) { printf("need type and nb\n"); return 2; }
    const char * ts = argv[2];
    qtype t = Q4K;
    if (!strcmp(ts,"q2k")) t = Q2K; else if (!strcmp(ts,"q3k")) t = Q3K; else if (!strcmp(ts,"q4k")) t = Q4K;
    else if (!strcmp(ts,"q5k")) t = Q5K; else if (!strcmp(ts,"q6k")) t = Q6K; else { printf("bad type\n"); return 2; }
    const int64_t nb = atoll(argv[3]);
    const int reps = argc > 4 ? atoi(argv[4]) : 100;

    const size_t srcbytes = (size_t)nb * tsize(t);
    const size_t dstbytes = (size_t)nb * QK_K * sizeof(half);
    printf("%s: nb=%lld superblocks (%.1f MB quant -> %.1f MB fp16), block=%d B, %d thr/block, WPB=%d\n",
           tname(t), (long long)nb, srcbytes/1048576.0, dstbytes/1048576.0, tsize(t), tnthr(t), g_wpb);

    void * vx = nullptr; half * y = nullptr; half * y2 = nullptr;
    HIP_CHECK(hipMalloc(&vx, srcbytes));
    HIP_CHECK(hipMalloc(&y,  dstbytes));
    HIP_CHECK(hipMalloc(&y2, dstbytes));
    {
        std::vector<uint8_t> h(srcbytes);
        fill(h.data(), srcbytes, 12345u + (uint32_t)t);
        HIP_CHECK(hipMemcpy(vx, h.data(), srcbytes, hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMemset(y, 0, dstbytes)); HIP_CHECK(hipMemset(y2, 0, dstbytes));

    int64_t nbytes = 0;
    const double ms_o = bench(launch_orig, t, vx, y, nb, reps, &nbytes);
    printf("  orig   : %8.3f ms  %7.1f GB/s  %6.2f ns/superblock\n", ms_o, nbytes/1e9/(ms_o/1000.0), ms_o*1e6/nb);

    launch_orig(t, vx, y, nb, (hipStream_t)0);
    launch_fast(t, vx, y2, nb, (hipStream_t)0);
    HIP_CHECK(hipDeviceSynchronize());
    {
        std::vector<half> hy(nb*QK_K), hy2(nb*QK_K);
        HIP_CHECK(hipMemcpy(hy.data(),  y,  dstbytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hy2.data(), y2, dstbytes, hipMemcpyDeviceToHost));
        int64_t diff = 0; float maxd = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            if (memcmp(&hy[i], &hy2[i], 2)) {
                ++diff;
                const float a = __half2float(hy[i]), b = __half2float(hy2[i]);
                const float d = fabsf(a - b) / (fabsf(a) > 1e-3f ? fabsf(a) : 1.0f);
                if (d > maxd) maxd = d;
            }
        }
        printf("  check  : %lld / %lld values differ from the reference%s\n",
               (long long)diff, (long long)hy.size(), diff ? "" : "  [BIT-EXACT]");
        if (diff) { printf("  max rel diff %.3e\n", maxd); }
    }

    const double ms_f = bench(launch_fast, t, vx, y2, nb, reps, &nbytes);
    printf("  fast   : %8.3f ms  %7.1f GB/s  %6.2f ns/superblock   (%.2fx)\n",
           ms_f, nbytes/1e9/(ms_f/1000.0), ms_f*1e6/nb, ms_o/ms_f);

    const double ms_s = bench(launch_store, t, vx, y2, nb, reps, &nbytes);
    printf("  store  : %8.3f ms  %7.1f GB/s  %6.2f ns/superblock   (memory-bound reference, orig/store=%.2f fast/store=%.2f)\n",
           ms_s, nbytes/1e9/(ms_s/1000.0), ms_s*1e6/nb, ms_o/ms_s, ms_f/ms_s);

    HIP_CHECK(hipFree(vx)); HIP_CHECK(hipFree(y)); HIP_CHECK(hipFree(y2));
    return 0;
}
