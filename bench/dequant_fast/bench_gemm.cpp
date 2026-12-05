// bench_gemm.cpp -- what the dequant+hipBLAS route's GEMM actually costs on gfx1010.
//
// ggml's ggml_cuda_mul_mat_cublas() issues cublasGemmEx(OP_T, OP_N, m=ne01, n=ne11, k=ne10,
// F16 x F16 -> F16, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) with lda = k for the
// weight and B = the (N, K) activation tile.  This repeats exactly that call for every matmul
// of one gemma-2b prefill (-p 512) and reports the total, so the "GEMM share" of the
// dequant+hipBLAS plateau can be compared with the dequantise kernel's share that
// dequant_bench.cpp measures.  Both are VRAM-bound loops with no host work in the timed
// region, so the numbers do not depend on what the CPU is doing.
#include <hipblas/hipblas.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %d %s @%d\n", (int)e_, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CB(x) do { hipblasStatus_t s_ = (x); if (s_ != HIPBLAS_STATUS_SUCCESS) { printf("hipblas %d @%d\n", (int)s_, __LINE__); exit(1); } } while (0)

struct shape { int m, k; const char * name; };

// gemma-2b: hidden 2048, ffn 16384, vocab 256000, 18 layers, n = 512 prompt tokens
static const shape SH[] = {
    {   2048,   2048, "attn q/k/v/o (x4 per layer)" },
    {  16384,   2048, "ffn gate/up (x2 per layer)" },
    {   2048,  16384, "ffn down (x1 per layer)" },
    { 256000,   2048, "lm_head (tied, x1)" },
};
static int COUNT[] = { 4*18, 2*18, 1*18, 1 };

int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 512;
    const int reps = argc > 2 ? atoi(argv[2]) : 10;

    hipblasHandle_t h; CB(hipblasCreate(&h));
    const float alpha = 1.0f, beta = 0.0f;

    double total_ms = 0; double total_flop = 0;
    printf("gemma-2b prefill, n = %d tokens, F16 x F16 -> F16, GEMM_16F, TN\n", n);
    printf("%-32s %8s %8s %9s %8s %10s %7s\n", "matmul", "m", "k", "calls", "ms/call", "TFLOP/s", "share");
    for (size_t i = 0; i < sizeof(SH)/sizeof(SH[0]); ++i) {
        const int m = SH[i].m, k = SH[i].k;
        const int64_t abytes = (int64_t) m * k * 2;
        const int64_t bbytes = (int64_t) n * k * 2;
        const int64_t cbytes = (int64_t) m * n * 2;
        half * A, * B, * C;
        CK(hipMalloc(&A, abytes)); CK(hipMalloc(&B, bbytes)); CK(hipMalloc(&C, cbytes));
        CK(hipMemset(A, 0, abytes)); CK(hipMemset(B, 0, bbytes)); CK(hipMemset(C, 0, cbytes));

        hipStream_t s; CK(hipStreamCreate(&s));
        CB(hipblasSetStream(h, s));
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        for (int r = 0; r < 2; ++r) {
            CB(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k,
                (const void*) &alpha, A, HIP_R_16F, k, B, HIP_R_16F, k,
                (const void*) &beta, C, HIP_R_16F, m, HIPBLAS_COMPUTE_16F, HIPBLAS_GEMM_DEFAULT));
        }
        CK(hipStreamSynchronize(s));
        CK(hipDeviceSynchronize()); auto t0_ = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < reps; ++r) {
            CB(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k,
                (const void*) &alpha, A, HIP_R_16F, k, B, HIP_R_16F, k,
                (const void*) &beta, C, HIP_R_16F, m, HIPBLAS_COMPUTE_16F, HIPBLAS_GEMM_DEFAULT));
        }
        CK(hipDeviceSynchronize()); auto t1_ = std::chrono::high_resolution_clock::now();
        float ms = (float) std::chrono::duration<double, std::milli>(t1_ - t0_).count();
        const double per = ms / reps;
        const double flop = 2.0 * m * n * (double) k;
        const double tflops = flop / (per * 1e9);
        const double band = (abytes + bbytes + cbytes) / 1e9 / (per / 1000.0);
        printf("%-32s %8d %8d %9d %8.3f %10.2f %6.1f%%   (%.0f GB/s mem)\n",
               SH[i].name, m, k, COUNT[i], per, tflops, 100.0*COUNT[i]*per/ (total_ms + COUNT[i]*per),
               band);
        total_ms += COUNT[i] * per;
        total_flop += COUNT[i] * flop;
        CK(hipFree(A)); CK(hipFree(B)); CK(hipFree(C));
        CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1)); CK(hipStreamDestroy(s));
    }
    printf("TOTAL: %.1f ms of GEMM per prefill, %.2f TFLOP, weighted %.2f TFLOP/s\n",
           total_ms, total_flop/1e12, total_flop/(total_ms*1e9));
    return 0;
}
