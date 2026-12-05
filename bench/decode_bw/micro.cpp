// Access-pattern ceiling probe for the llama.cpp decode (batch-1 mat-vec) kernels
// on gfx1010 (RX 5700 XT).  No math: pure "can this pattern stream DRAM" test.
//
//   k_stream<U>  pure sequential grid-stride uint4 read (16 B/lane/instr)
//   k_q4kt<U>    the Q4_K_T MMV pattern: lane = one output row, 8 granules of
//                16 B per k-block at stride nrows, U granules issued back-to-back
//                before any of them is consumed.  U=1 is what mmvq-q4kt.cu does
//                today (load, consume, load, consume ...).
//   k_rowmaj<U>  the row-major (standard MMVQ) pattern: warp reads 2 k-blocks =
//                288 contiguous bytes per iteration, U iterations in flight.
//   k_contig<U>  "best possible for the row-major layout": each lane reads its
//                own 144-byte block as 9 uint4 loads (U in flight).
//
// Reported: GiB/s over the bytes actually requested, and the bytes in flight per
// warp it implies (used to compare with Little's law on the 421 GB/s ceiling).

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define HIP_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %s at micro.cpp:%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

#define NW 4
#define BLK (32*NW)

// ---------------------------------------------------------------- pure stream
template <int U>
__global__ void k_stream(const uint4 * __restrict__ p, size_t n4, uint32_t * __restrict__ out) {
    uint32_t acc = 0;
    const size_t stride = (size_t) gridDim.x * BLK;
    for (size_t i = (size_t) blockIdx.x*BLK + threadIdx.x; i < n4; i += stride*U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t j = i + (size_t) u*stride;
            v[u] = p[j < n4 ? j : i];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}

// ------------------------------------------------- Q4_K_T pattern (lane = row)
template <int U>
__global__ void k_q4kt(const uint4 * __restrict__ q, int nrows, int nkb, uint32_t * __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = (blockIdx.x*(BLK/32) + warp)*32 + lane;
    uint32_t acc = 0;
    if (row < nrows) {
        const int64_t rowi = row;
        const int64_t m = (int64_t) nrows;
        for (int kb = 0; kb < nkb; kb += U) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = q[(int64_t)(kb*8 + u)*m + rowi];
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}

// ---------------------------------------- row-major pattern (warp = 1 row, 288 B)
// every lane covers a different 8-byte piece of two consecutive 144-byte blocks,
// exactly like vec_dot_q4_K_q8_1 (16 lanes per block, qs[16*bq8off + 4*(iqs/2%4)]
// and +16 B), plus the 16-byte header of each block.
template <int U>
__global__ void k_rowmaj(const uint8_t * __restrict__ w, int nrows, int nkb, uint32_t * __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x*(BLK/32) + warp;
    uint32_t acc = 0;
    if (row < nrows) {
        const uint8_t * rowp = w + (int64_t) row*nkb*144;
        const int sub  = lane >> 4;          // which of the two blocks of the iter
        const int idx  = lane & 15;          // iqs/2
        const int qoff = 16*((idx/2)*2) + 4*(idx % 4);   // bq8_offset = 2*(iqs/2/4) ... use same form
        for (int kb = 0; kb < nkb; kb += 2*U) {
            uint2  v[U][2];
            uint32_t hdr[U][2];
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint8_t * blk = rowp + (int64_t)(kb + 2*u + b)*144;
                    v[u][b]   = *(const uint2 *) (blk + 16 + qoff);
                    hdr[u][b] = *(const uint32_t *) blk;
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int b = 0; b < 2; ++b) acc ^= v[u][b].x ^ v[u][b].y ^ hdr[u][b];
            }
            (void) sub; (void) idx;
        }
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}

// ------------------------------- contiguous 144 B per lane per block (ideal layout read)
template <int U>
__global__ void k_contig(const uint8_t * __restrict__ w, int nrows, int nkb, uint32_t * __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = (blockIdx.x*(BLK/32) + warp)*32 + lane;
    uint32_t acc = 0;
    if (row < nrows) {
        const uint8_t * rowp = w + (int64_t) row*nkb*144;
        for (int kb = 0; kb < nkb; kb += U) {
            uint4 v[U][9];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint8_t * blk = rowp + (int64_t)(kb + u)*144;
#pragma unroll
                for (int j = 0; j < 9; ++j) v[u][j] = *(const uint4 *) (blk + 16*j);
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < 9; ++j) acc ^= v[u][j].x ^ v[u][j].y ^ v[u][j].z ^ v[u][j].w;
        }
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}

// ------------------------------- partition test: each block streams its OWN
// contiguous 1/GiB slice, so at any instant the resident CUs read addresses that
// are (total/gridDim) apart.  This is the "40 independent streams" shape the
// lead's partition-camping hypothesis predicts is slow, versus the interleaved
// grid-stride shape of k_stream (all CUs adjacent).
template <int U>
__global__ void k_partition(const uint4 * __restrict__ p, size_t n4, uint32_t * __restrict__ out) {
    const size_t per = (n4 + gridDim.x - 1) / gridDim.x;
    const size_t lo  = (size_t) blockIdx.x * per;
    const size_t hi  = lo + per < n4 ? lo + per : n4;
    const size_t stride = (size_t) BLK;
    uint32_t acc = 0;
    for (size_t i = lo + threadIdx.x; i < hi; i += stride*U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t j = i + (size_t) u*stride;
            v[u] = p[j < hi ? j : i];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}
// ------------------------------------------------------------------ driver
struct Result { const char * name; double gib; double gbps; double us; };

template <typename F>
static double timeit(F launch, int iters) {
    hipEvent_t a, b;
    HIP_CHECK(hipEventCreate(&a));
    HIP_CHECK(hipEventCreate(&b));
    launch();                       // warm up / fault in
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(a));
    for (int i = 0; i < iters; ++i) launch();
    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipDeviceSynchronize());
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    HIP_CHECK(hipEventDestroy(a));
    HIP_CHECK(hipEventDestroy(b));
    return ms*1000.0/iters;         // us per launch
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    int iters = argc > 2 ? atoi(argv[2]) : 30;
    HIP_CHECK(hipSetDevice(dev));
    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, dev));
    printf("# device %d: %s  CUs=%d  clock=%.0f MHz  mem=%.1f GB/s(L2 %d B)\n",
           dev, props.name, props.multiProcessorCount, props.clockRate/1000.0,
           props.memoryClockRate*2.0*(props.memoryBusWidth/8)/1e6, props.l2CacheSize);

    // 1.39 GiB of "weights", same size as gemma-2b Q4_K.
    const size_t total = (size_t) 1390*1024*1024;
    void * buf = nullptr;
    HIP_CHECK(hipMalloc(&buf, total));
    HIP_CHECK(hipMemset(buf, 0x5a, total));
    uint32_t * dout = nullptr;
    HIP_CHECK(hipMalloc(&dout, 4));

    // Q4_K_T-style shape: nrows threads, nkb k-blocks of 8 granules of 16 B.
    const int nrows = 16384;
    const int nkb   = (int) (total / ((size_t) nrows*128));
    const size_t used = (size_t) nrows*nkb*128;
    const int grid_full = (nrows + BLK - 1)/BLK;
    printf("# buffer %.3f GiB  q4kt nrows=%d nkb=%d grid=%d blocks (%d warps)\n",
           used/1073741824.0, nrows, nkb, grid_full, grid_full*NW);

    std::vector<Result> res;
    const uint4 * q4 = (const uint4 *) buf;
    const uint8_t * w8 = (const uint8_t *) buf;

    auto RUN = [&](const char * name, double bytes, auto fn) {
        const double us = timeit(fn, iters);
        const double gb = bytes/1073741824.0;
        res.push_back({name, gb, gb*1e6/us, us});
        printf("%-28s %8.1f us  %7.1f GiB/s used\n", name, us, gb*1e6/us);
    };

    // pure sequential stream: grid-stride over the whole buffer
    RUN("stream U=1",  used, [&]{ k_stream<1><<<grid_full, BLK>>>(q4, used/16, dout); });
    RUN("stream U=2",  used, [&]{ k_stream<2><<<grid_full, BLK>>>(q4, used/16, dout); });
    RUN("stream U=4",  used, [&]{ k_stream<4><<<grid_full, BLK>>>(q4, used/16, dout); });
    RUN("stream U=8",  used, [&]{ k_stream<8><<<grid_full, BLK>>>(q4, used/16, dout); });
    RUN("stream U=4 g1/4", used, [&]{ k_stream<4><<<grid_full/4, BLK>>>(q4, used/16, dout); });
    RUN("stream U=4 g1/16", used, [&]{ k_stream<4><<<std::max(1,grid_full/16), BLK>>>(q4, used/16, dout); });

    // 40 independent streams, one contiguous slice per block (partition camping test)
    RUN("part U=4 g40",  used, [&]{ k_partition<4><<<40, BLK>>>(q4, used/16, dout); });
    RUN("part U=4 g80",  used, [&]{ k_partition<4><<<80, BLK>>>(q4, used/16, dout); });
    RUN("part U=4 g128", used, [&]{ k_partition<4><<<128, BLK>>>(q4, used/16, dout); });
    RUN("part U=1 g40",  used, [&]{ k_partition<1><<<40, BLK>>>(q4, used/16, dout); });
    RUN("part U=8 g40",  used, [&]{ k_partition<8><<<40, BLK>>>(q4, used/16, dout); });

    // the Q4_K_T MMV pattern, 1 .. 8 granules in flight per lane
    RUN("q4kt U=1", used, [&]{ k_q4kt<1><<<grid_full, BLK>>>(q4, nrows, nkb, dout); });
    RUN("q4kt U=2", used, [&]{ k_q4kt<2><<<grid_full, BLK>>>(q4, nrows, nkb, dout); });
    RUN("q4kt U=4", used, [&]{ k_q4kt<4><<<grid_full, BLK>>>(q4, nrows, nkb, dout); });
    RUN("q4kt U=8", used, [&]{ k_q4kt<8><<<grid_full, BLK>>>(q4, nrows, nkb, dout); });
    RUN("q4kt U=2 g1/4", used, [&]{ k_q4kt<2><<<std::max(1,grid_full/4), BLK>>>(q4, nrows, nkb, dout); });

    // row-major patterns: same bytes, warp reads 2 blocks per iteration
    const int nrows_rm = nrows;
    const int nkb_rm   = (int) (total / ((size_t) nrows_rm*144));
    const double used_rm = (double) nrows_rm*nkb_rm*144;
    const int grid_rm = (nrows_rm + NW - 1)/NW;
    printf("# rowmajor nrows=%d nkb=%d grid=%d blocks  bytes=%.3f GiB\n",
           nrows_rm, nkb_rm, grid_rm, used_rm/1073741824.0);
    RUN("rowmaj U=1", used_rm, [&]{ k_rowmaj<1><<<grid_rm, BLK>>>(w8, nrows_rm, nkb_rm, dout); });
    RUN("rowmaj U=2", used_rm, [&]{ k_rowmaj<2><<<grid_rm, BLK>>>(w8, nrows_rm, nkb_rm, dout); });
    RUN("rowmaj U=4", used_rm, [&]{ k_rowmaj<4><<<grid_rm, BLK>>>(w8, nrows_rm, nkb_rm, dout); });

    const int nkb_c = (int) (total / ((size_t) nrows*144));
    const double used_c = (double) nrows*nkb_c*144;
    RUN("contig U=1", used_c, [&]{ k_contig<1><<<grid_full, BLK>>>(w8, nrows, nkb_c, dout); });
    RUN("contig U=2", used_c, [&]{ k_contig<2><<<grid_full, BLK>>>(w8, nrows, nkb_c, dout); });
    RUN("contig U=4", used_c, [&]{ k_contig<4><<<grid_full, BLK>>>(w8, nrows, nkb_c, dout); });

    printf("\n%-28s %8s %8s\n", "kernel", "GiB/s", "in-flight/W");
    for (const auto & r : res) {
        printf("%-28s %8.1f\n", r.name, r.gbps);
    }
    HIP_CHECK(hipFree(buf));
    HIP_CHECK(hipFree(dout));
    return 0;
}



