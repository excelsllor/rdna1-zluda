// h_adaptive: cost of the online rotation x' = P^T D H x on the GPU.
//
// W' = W H D P is folded into the weights offline, so the only new online work
// is one block-Hadamard of the activation per *input vector* per token (all N
// output rows of the tensor read the same rotated x).  This probe measures that
// kernel: 128-wide block Hadamard + sign flip, one workgroup per block, x in
// LDS, orthonormal scaling 1/sqrt(128).
//
// Build (from bench/h_adaptive):
//   cmd /c '"C:\...\vcvars64.bat" >nul && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe
//           --offload-arch=gfx1010 -O3 rot_probe.cpp -o rot_probe.exe'
// Run with PATH=D:\Ai_Progs\rocm-sdk\bin;%PATH%
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

__global__ void rot_fwht128(const float * __restrict__ x, float * __restrict__ y,
                            const signed char * __restrict__ sgn, int K) {
    __shared__ float v[128];
    const int b = blockIdx.x, t = threadIdx.x, base = b * 128;
    v[t] = x[base + t] * (float) sgn[base + t];
    for (int h = 1; h < 128; h <<= 1) {
        __syncthreads();
        if (t < 64) {
            const int i = (t / h) * 2 * h + (t % h);
            const float a = v[i], c = v[i + h];
            v[i] = a + c;
            v[i + h] = a - c;
        }
    }
    __syncthreads();
    y[base + t] = v[t] * 0.08838834764831845f;   // 1/sqrt(128)
}

__global__ void copy_kernel(const float * __restrict__ x, float * __restrict__ y) {
    y[threadIdx.x + blockIdx.x * blockDim.x] = x[threadIdx.x + blockIdx.x * blockDim.x];
}

int main(int argc, char ** argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 2000;
    const int Ks[2] = {2048, 16384};
    printf("rot_probe: block-Hadamard 128 + signs, iters=%d\n", iters);
    printf("%6s %8s %8s %10s %10s %10s %12s\n", "K", "grid", "thr", "copy_us",
           "rot_us", "GBps_rot", "Madd_per_us");
    for (int ki = 0; ki < 2; ++ki) {
        const int K = Ks[ki];
        float *dx, *dy;
        signed char *ds;
        HIP_CHECK(hipMalloc(&dx, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&dy, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&ds, K));
        std::vector<float> hx(K, 1.0f);
        std::vector<signed char> hs(K);
        for (int i = 0; i < K; ++i) hs[i] = (i % 3) ? 1 : -1;
        HIP_CHECK(hipMemcpy(dx, hx.data(), K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ds, hs.data(), K, hipMemcpyHostToDevice));
        const int grid = K / 128;
        // warm-up
        for (int i = 0; i < 20; ++i) {
            hipLaunchKernelGGL(rot_fwht128, dim3(grid), dim3(128), 0, 0, dx, dy, ds, K);
            hipLaunchKernelGGL(copy_kernel, dim3(K / 128), dim3(128), 0, 0, dx, dy);
        }
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        float ms;
        // rotation first (cold events are the most reliable), then the copy floor
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(e0, 0));
        for (int i = 0; i < iters; ++i)
            hipLaunchKernelGGL(rot_fwht128, dim3(grid), dim3(128), 0, 0, dx, dy, ds, K);
        HIP_CHECK(hipEventRecord(e1, 0));
        HIP_CHECK(hipEventSynchronize(e1));
        {
            hipError_t ee = hipEventElapsedTime(&ms, e0, e1);
            if (ee != hipSuccess) { fprintf(stderr, "  event err %s\n", hipGetErrorString(ee)); ms = -1.f; }
        }
        const double rot_us = (double) ms * 1000.0 / iters;
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(e0, 0));
        for (int i = 0; i < iters; ++i)
            hipLaunchKernelGGL(copy_kernel, dim3(K / 128), dim3(128), 0, 0, dx, dy);
        HIP_CHECK(hipEventRecord(e1, 0));
        HIP_CHECK(hipEventSynchronize(e1));
        {
            hipError_t ee = hipEventElapsedTime(&ms, e0, e1);
            if (ee != hipSuccess) { fprintf(stderr, "  event err %s\n", hipGetErrorString(ee)); ms = -1.f; }
        }
        const double copy_us = (double) ms * 1000.0 / iters;
        const double bytes = 8.0 * K;                 // read + write
        const double gbps = bytes / (rot_us * 1e-6) / 1e9;
        const double madd = (double) K * 7.0 / rot_us; // 7 butterfly stages per element
        printf("%6d %8d %8d %10.3f %10.3f %10.1f %12.1f\n", K, grid, 128,
               copy_us, rot_us, gbps, madd);
        HIP_CHECK(hipFree(dx));
        HIP_CHECK(hipFree(dy));
        HIP_CHECK(hipFree(ds));
    }
    // derived: 73 distinct inputs per token in gemma-2b
    printf("\nper token (gemma-2b): 73 inputs = 18*(qkv,o,gate/up,down)+lm_head; "
           "3*2048 + 16384 wide\n");
    return 0;
}
