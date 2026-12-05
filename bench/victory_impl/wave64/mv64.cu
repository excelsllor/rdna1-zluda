// Standalone wavefront experiment for the Q4_K_T MMV kernel (T = 8 tokens/lane).
//
// The device code is *sliced* out of q4kt/kernel/mmvq-q4kt.cu by gen_t8.py, so
// this runs the production kernel, not a re-implementation.  The only knob is
// the compiler flag: -mwavefrontsize64 versus the default (wave32), plus
// -DQ4KT_WAVE_FIX=1 which compiles the LDS-fill reduction with an explicit
// 32-lane width (`__shfl_xor(..., 32)`) instead of the implicit warpSize.
//
//   mv64 <case_dir> <out_y.bin> [M] [bench_iters]
//
// case_dir needs case.txt ("K N"), q4kt.bin and x.bin - the same layout that
// bench/q4kt/gputest/ref_mmv.py consumes, so the output can be validated with
// that reference (it decodes q4kt.bin in fp64 and computes the kernel's math).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define QK_K 256
#ifndef Q4KT_WAVE_FIX
#define Q4KT_WAVE_FIX 0
#endif
#ifndef Q4KT_MINW
#define Q4KT_MINW 16
#endif
#include "mmv_t8.inc"

static std::vector<char> slurp(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> v((size_t) n);
    if (fread(v.data(), 1, (size_t) n, f) != (size_t) n) { exit(1); }
    fclose(f);
    return v;
}

#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <case_dir> <out_y.bin> [M] [iters]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    const std::string out = argv[2];
    const int M = argc > 3 ? atoi(argv[3]) : 8;
    const int iters = argc > 4 ? atoi(argv[4]) : 0;

    FILE * cf = fopen((dir + "/case.txt").c_str(), "r");
    int K = 0, N = 0;
    if (!cf || fscanf(cf, "%d %d", &K, &N) != 2) { fprintf(stderr, "bad case.txt\n"); return 1; }
    fclose(cf);

    const auto raw = slurp(dir + "/q4kt.bin");
    const auto xb  = slurp(dir + "/x.bin");
    if ((int) (xb.size() / 4 / K) < M) { fprintf(stderr, "x.bin too small\n"); return 1; }

    const int nrows = N, nkb = K / QK_K, ncols = M;
    const int64_t x_s1 = K;                 // x.bin rows are contiguous K floats
    const int64_t dst_stride = nrows;

    const int  T = 8, R = 1, NW = 4;        // the launcher's T=8 instantiation
    const int  nchunks = (ncols + T - 1) / T;
    const int  ncols_pad = nchunks * T;
    const int  bx = (nrows + 32*NW*R - 1) / (32*NW*R);
    int ks = (int) std::min((int64_t) 8,
                 std::max((int64_t) 1, ((int64_t) 4*40 + bx*nchunks - 1) / (bx*nchunks)));
    ks = std::min(ks, nkb);
    if (ks > 1 && bx*nchunks > 2*40) { ks = 1; }
    const int kb_per_split = (nkb + ks - 1) / ks;
    ks = (nkb + kb_per_split - 1) / kb_per_split;

    uint8_t * d_qs = nullptr; uint8_t * d_meta = nullptr; float * d_x = nullptr;
    float * d_y = nullptr; float * d_part = nullptr;
    HIPCHK(hipMalloc(&d_qs, raw.size()));
    HIPCHK(hipMalloc(&d_meta, (size_t) nkb*nrows*16));
    HIPCHK(hipMalloc(&d_x, (size_t) 32*K*4));
    HIPCHK(hipMalloc(&d_y, (size_t) ncols*dst_stride*4));
    HIPCHK(hipMalloc(&d_part, (size_t) ks*ncols_pad*nrows*4));
    HIPCHK(hipMemcpy(d_qs, raw.data(), raw.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(d_meta, raw.data() + 8*(size_t)nkb*nrows*16, (size_t) nkb*nrows*16, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(d_x, xb.data(), xb.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemset(d_y, 0, (size_t) ncols*dst_stride*4));

    const dim3 grid((unsigned) bx, (unsigned) ks, (unsigned) nchunks);
    const dim3 block(32*NW, 1, 1);
    const size_t shmem = (size_t) T*QK_K*sizeof(half) + (size_t) T*8*sizeof(float);

    auto launch = [&]() {
        mul_mat_vec_q4kt_multi_kernel<T, R, NW, Q4KT_MINW, 1><<<grid, block, shmem>>>(
                (const uint4 *) d_qs, (const uint4 *) d_meta, (const float *) d_x,
                d_y, ks > 1 ? d_part : nullptr,
                nrows, nkb, x_s1, dst_stride, kb_per_split, ks, ncols, ncols_pad);
        if (ks > 1) {
            const int threads = 256;
            const dim3 rblock(threads, 1, 1);
            const dim3 rgrid((unsigned) ((nrows + threads - 1) / threads), (unsigned) ncols, 1);
            reduce_q4kt_multi_kernel<<<rgrid, rblock>>>(
                    d_y, d_part, nrows, ncols, ncols_pad, ks, dst_stride);
        }
    };

    launch();
    HIPCHK(hipDeviceSynchronize());

    hipFuncAttributes attr{};
    HIPCHK(hipFuncGetAttributes(&attr, (const void *) mul_mat_vec_q4kt_multi_kernel<T, R, NW, Q4KT_MINW, 1>));
    int warp = 0; { hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); warp = p.warpSize; }
    printf("dev warpSize=%d  T=%d R=%d NW=%d  nrows=%d nkb=%d ncols=%d ks=%d kb_per_split=%d\n",
           warp, T, R, NW, nrows, nkb, ncols, ks, kb_per_split);
    printf("kernel: numRegs=%d (VGPR/thread)  sharedSizeBytes=%zu  maxThreadsPerBlock=%d  localSizeBytes=%d\n",
           attr.numRegs, (size_t) attr.sharedSizeBytes, attr.maxThreadsPerBlock, (int) attr.localSizeBytes);

    if (iters > 0) {
        for (int i = 0; i < 3; ++i) { launch(); }
        HIPCHK(hipDeviceSynchronize());
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i = 0; i < iters; ++i) { launch(); }
        hipEventRecord(e1);
        HIPCHK(hipEventSynchronize(e1));
        float ms = 0; hipEventElapsedTime(&ms, e0, e1);
        const double us = ms*1e3/iters;
        const double bytes = (double) nrows*nkb*144.0*nchunks;
        printf("BENCH ncols=%d: %8.1f us  %7.1f GB/s(weights once)  %8.2f tok/s\n",
               ncols, us, bytes/us/1e3, ncols*1e6/us);
    }

    std::vector<float> y((size_t) ncols*dst_stride);
    HIPCHK(hipMemcpy(y.data(), d_y, y.size()*4, hipMemcpyDeviceToHost));
    FILE * f = fopen(out.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
    fwrite(y.data(), 1, y.size()*4, f);
    fclose(f);
    printf("wrote %s (%zu floats, M=%d N=%d)\n", out.c_str(), y.size(), ncols, nrows);

    hipFree(d_qs); hipFree(d_meta); hipFree(d_x); hipFree(d_y); hipFree(d_part);
    return 0;
}
