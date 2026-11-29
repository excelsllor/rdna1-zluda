// ---------------------------------------------------------------------------
// B6 / q4k: reproduction + config sweep of llama.cpp's MMVQ Q4_K decode kernel
//          on RX 5700 XT (gfx1010, RDNA1).
//
// The device code below is a faithful, near-verbatim copy of
//   D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\vecdotq.cuh : vec_dot_q4_K_q8_1,
//                                                          vec_dot_q4_K_q8_1_impl_vmmq
//   D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\common.cuh  : ggml_cuda_dp4a (HIP/RDNA1 branch)
//   D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu     : mul_mat_vec_q (ncols_dst==1,
//                                                          no fusion, no ids)
// (MIT licensed, same repo).  The only thing changed here is that
// NWARPS / ROWS_PER_BLOCK, which upstream derives from
// mmvq_parameter_table_id, are template parameters so that one build can sweep
// the whole table space.  Purpose: find out what the RDNA1 table
// (nwarps=1, rows=1) costs, before touching the real build.
//
// Data: real Q4_K tensors read straight out of a GGUF file (gemma-2b-it
// Q4_K_M), so the numbers are for the real weight layout / scale distribution,
// not synthetic noise.
//
// Build:
//   cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\
//   Auxiliary\Build\vcvars64.bat" >nul && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe
//   --offload-arch=gfx1010 -O3 q4k_mmvq.cpp -o q4k_mmvq.exe'
// Run (needs D:\Ai_Progs\rocm-sdk\bin on PATH):
//   set PATH=D:\Ai_Progs\rocm-sdk\bin;%PATH%
//   q4k_mmvq.exe --gguf D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf --list
//   q4k_mmvq.exe --gguf ... --sweep --iters 60 --rounds 3
//   q4k_mmvq.exe --gguf ... --tensor blk.0.attn_q.weight --only 2,1 --only 4,1
// ---------------------------------------------------------------------------
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifndef GGML_RESTRICT
#define GGML_RESTRICT __restrict__
#endif

#define HIP_CHECK(x)                                                            \
    do {                                                                        \
        hipError_t _e = (x);                                                    \
        if (_e != hipSuccess) {                                                 \
            printf("HIP error %s at line %d\n", hipGetErrorString(_e), __LINE__); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ------------------------------ ggml constants ------------------------------
#define QK_K   256
#define QK8_1   32
#define QR4_K       2
#define QI4_K (QK_K / (4 * QR4_K))       // 32
#define QR8_1       1
#define QI8_1 (QK8_1 / (4 * QR8_1))      // 8
#define VDR_Q4_K_Q8_1_MMVQ 2

typedef struct { half2 ds; int8_t qs[QK8_1]; } block_q8_1;
typedef struct { half2 dm; uint8_t scales[12]; uint8_t qs[QK_K / 2]; } block_q4_K;
static_assert(sizeof(block_q8_1) == 4 + QK8_1, "bad block_q8_1");
static_assert(sizeof(block_q4_K) == 4 + 12 + QK_K / 2, "bad block_q4_K");

// ------------------------- device code from llama.cpp ------------------------
// common.cuh : ggml_cuda_dp4a, HIP branch.  gfx1010 has no sdot4 builtin, so
// RDNA1 uses the 6-instruction v_mul_i32_i24 sequence (this is what the real
// build compiles, and it matters for the numbers).
static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(RDNA1) || defined(__gfx1010__)
    int tmp1;
    int tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b));
#else
    // generic fallback (should not be selected on this box)
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    c += a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
#endif
    return c;
}

// vecdotq.cuh : vec_dot_q4_K_q8_1_impl_vmmq
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;

        const int dot1 = ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// vecdotq.cuh : vec_dot_q4_K_q8_1
static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];

    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));

    const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];

    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;

    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];

    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

// mmvq.cu : mul_mat_vec_q, specialised to ncols_dst == 1, no fusion, no ids.
// NWARPS and ROWS are what mmvq_parameter_table_id selects upstream.
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void mul_mat_vec_q4_K_1(
        const void * vx_ptr, const void * vy_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t nrows_x) {
    constexpr int warp_size = 32;
    constexpr int qk  = QK_K;
    constexpr int qi  = QI4_K;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;

    const void * GGML_RESTRICT vx = vx_ptr;
    const void * GGML_RESTRICT vy = vy_ptr;
    float * GGML_RESTRICT dst = dst_ptr;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = ROWS * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * NWARPS * warp_size / qi;

    float tmp[ROWS] = {0.0f};

    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0 * stride_row_x;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp[i] += vec_dot_q4_K_q8_1(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        }
    }

    __shared__ float tmp_shared[NWARPS - 1 > 0 ? NWARPS - 1 : 1][ROWS][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp_shared[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += row0;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < NWARPS - 1; ++l) {
            tmp[i] += tmp_shared[l][i][threadIdx.x];
        }
        // warp_reduce_sum<32>: xor butterfly, so every lane ends with the full sum
        // (upstream writes row i from lane i, which only works for xor/shfl_idx)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tmp[i] += __shfl_xor_sync(0xffffffffffffffffull, tmp[i], off, 32);
        }
        if (threadIdx.x == i && row0 + i < (int) nrows_x) {
            dst[i] = tmp[i];
        }
    }
}

// ------------------------------- GGUF reader --------------------------------
// Minimal GGUF v3 reader: enough to locate a Q4_K tensor and read its bytes.
enum gguf_type { GGUF_T_UINT8 = 0, GGUF_T_INT8, GGUF_T_UINT16, GGUF_T_INT16, GGUF_T_UINT32, GGUF_T_INT32,
                 GGUF_T_FLOAT32, GGUF_T_BOOL, GGUF_T_STRING, GGUF_T_ARRAY, GGUF_T_UINT64, GGUF_T_INT64,
                 GGUF_T_FLOAT64 };

#define GGML_TYPE_Q4_K 12

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> ne;   // ne[0] = K (row length), ne[1] = N (rows)
    uint64_t offset = 0;
};

struct Gguf {
    FILE * f = nullptr;
    uint64_t n_kv = 0, n_tensors = 0, data_start = 0, alignment = 32;
    std::vector<GgufTensor> tensors;

    bool open(const char * path) {
        f = fopen(path, "rb");
        if (!f) { printf("cannot open %s\n", path); return false; }
        char magic[4];
        uint32_t version = 0;
        if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { printf("not a gguf\n"); return false; }
        if (fread(&version, 4, 1, f) != 1) return false;
        if (version != 3) { printf("gguf version %u unsupported\n", version); return false; }
        if (fread(&n_tensors, 8, 1, f) != 1 || fread(&n_kv, 8, 1, f) != 1) return false;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = rd_str();
            uint32_t t = rd_u32();
            if (key == "general.alignment" && t == GGUF_T_UINT32) alignment = rd_u32();
            else skip_value(t);
        }
        tensors.resize(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor & tt = tensors[i];
            tt.name = rd_str();
            uint32_t nd = rd_u32();
            tt.ne.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) tt.ne[d] = rd_u64();
            tt.type = rd_u32();
            tt.offset = rd_u64();
        }
        data_start = (uint64_t) ftell(f);
        data_start = (data_start + alignment - 1) / alignment * alignment;
        return true;
    }

    std::string rd_str() {
        uint64_t n = rd_u64();
        std::string s(n, '\0');
        if (n && fread(&s[0], 1, n, f) != n) { printf("eof in string\n"); exit(1); }
        return s;
    }
    uint32_t rd_u32() { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) { printf("eof\n"); exit(1); } return v; }
    uint64_t rd_u64() { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) { printf("eof\n"); exit(1); } return v; }

    void skip_value(uint32_t t) {
        switch (t) {
            case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL:      fseek(f, 1, SEEK_CUR); break;
            case GGUF_T_UINT16: case GGUF_T_INT16:                     fseek(f, 2, SEEK_CUR); break;
            case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: fseek(f, 4, SEEK_CUR); break;
            case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: fseek(f, 8, SEEK_CUR); break;
            case GGUF_T_STRING: { uint64_t n = rd_u64(); fseek(f, (long) n, SEEK_CUR); } break;
            case GGUF_T_ARRAY: {
                uint32_t et = rd_u32();
                uint64_t n  = rd_u64();
                for (uint64_t i = 0; i < n; ++i) skip_value(et);
            } break;
            default: printf("bad gguf type %u\n", t); exit(1);
        }
    }

    const GgufTensor * find(const std::string & name) const {
        for (const auto & t : tensors) if (t.name == name) return &t;
        return nullptr;
    }

    bool read_tensor(const GgufTensor & t, std::vector<uint8_t> & buf) {
        const size_t nbytes = (size_t) t.ne[0] * t.ne[1] / QK_K * sizeof(block_q4_K);
        buf.resize(nbytes);
        if (fseek(f, (long) (data_start + t.offset), SEEK_SET) != 0) return false;
        return fread(buf.data(), 1, nbytes, f) == nbytes;
    }
};

// ------------------------- host helpers: q8_1 quantize ----------------------
// ggml-quants.c : quantize_row_q8_1_ref (bit-exact to the reference path)
static void quantize_row_q8_1(const float * x, block_q8_1 * y, int64_t k) {
    const int nb = (int) (k / QK8_1);
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_1; j++) amax = fmaxf(amax, fabsf(x[i * QK8_1 + j]));
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        int sum = 0;
        int8_t qs[QK8_1];
        for (int j = 0; j < QK8_1; ++j) {
            const float v = x[i * QK8_1 + j] * id;
            qs[j] = (int8_t) roundf(v);
            sum += qs[j];
        }
        y[i].ds = __floats2half2_rn(d, (float) sum * d);
        memcpy(y[i].qs, qs, QK8_1);
    }
}

// dequantize one Q4_K superblock exactly as ggml-quants.c dequantize_row_q4_K
static void dequant_q4_K_block(const block_q4_K * b, double * out) {
    const float d   = __half2float(__low2half(b->dm));
    const float mn  = __half2float(__high2half(b->dm));
    const uint8_t * q = b->qs;
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < QK_K; j += 64) {
        for (int half = 0; half < 2; ++half, ++is) {
            const int jj = is;
            if (jj < 4) { sc = b->scales[jj] & 63; m = b->scales[jj + 4] & 63; }
            else        { sc = (b->scales[jj + 4] & 0xF) | ((b->scales[jj - 4] >> 6) << 4);
                          m  = (b->scales[jj + 4] >> 4) | ((b->scales[jj]     >> 6) << 4); }
            const double d1 = (double) d * sc;
            const double m1 = (double) mn * m;
            if (half == 0) {
                for (int l = 0; l < 32; ++l) out[j + l] = d1 * (q[l] & 0xF) - m1;
            } else {
                for (int l = 0; l < 32; ++l) out[j + 32 + l] = d1 * (q[l] >> 4) - m1;
            }
        }
        q += 32;
    }
}

// ---------------------------------- timing ---------------------------------
struct Stats { double p50, mean; };

static Stats time_iters(const std::function<void()> & fn, int iters, std::vector<hipEvent_t> & pool) {
    for (int i = 0; i <= iters; ++i) HIP_CHECK(hipEventRecord(pool[i], 0));
    for (int i = 0; i < iters; ++i) {
        fn();
        HIP_CHECK(hipEventRecord(pool[i + 1], 0));
    }
    HIP_CHECK(hipDeviceSynchronize());
    float tot = 0.f;
    HIP_CHECK(hipEventElapsedTime(&tot, pool[0], pool[iters]));
    std::vector<double> t(iters);
    for (int i = 0; i < iters; ++i) {
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, pool[i], pool[i + 1]));
        t[i] = ms;
    }
    std::sort(t.begin(), t.end());
    Stats s;
    s.p50  = t[iters / 2];
    s.mean = tot / (double) iters;
    return s;
}

// --------------------------------- launcher --------------------------------
template <int NWARPS, int ROWS>
static double run_cfg(const void * dw, const void * dxq, float * dy, int N, int K,
                      int iters, int rounds, int pause_ms, int burst) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    auto launch1 = [&]() {
        mul_mat_vec_q4_K_1<NWARPS, ROWS><<<grid, block>>>(
            dw, dxq, dy, (uint32_t) K, (uint32_t) (K / QK_K), (uint32_t) N);
    };
    // burst: several launches between one event pair, so host launch latency
    // (~15-20 us/call on this box) does not dominate tiny shapes
    auto launch = [&]() { for (int b = 0; b < burst; ++b) launch1(); };
    for (int i = 0; i < 10; ++i) launch();
    HIP_CHECK(hipDeviceSynchronize());
    hipError_t le = hipGetLastError();
    if (le != hipSuccess) { printf("   launch failed: %s\n", hipGetErrorString(le)); return -1.0; }

    std::vector<hipEvent_t> pool(iters + 1);
    for (auto & e : pool) HIP_CHECK(hipEventCreate(&e));
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        Stats s = time_iters(launch, iters, pool);
        best = std::min(best, s.p50);
        if (rounds > 1) {
            printf("      round %d: p50=%.4f mean=%.4f\n", r, s.p50, s.mean);
            fflush(stdout);
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
        }
    }
    for (auto e : pool) hipEventDestroy(e);
    return best / burst;
}

int main(int argc, char ** argv) {
    std::string gguf_path;
    std::string tensor_name;
    int N = 2048, K = 2048;
    int iters = 60, rounds = 3, pause_ms = 1500, ref_rows = 4096, burst = 1;
    bool do_sweep = false, do_list = false, synth = false;
    std::vector<std::pair<int, int>> only;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--gguf") gguf_path = nx();
        else if (a == "--tensor") tensor_name = nx();
        else if (a == "--n") N = atoi(nx().c_str());
        else if (a == "--k") K = atoi(nx().c_str());
        else if (a == "--iters") iters = atoi(nx().c_str());
        else if (a == "--rounds") rounds = atoi(nx().c_str());
        else if (a == "--pause") pause_ms = atoi(nx().c_str());
        else if (a == "--refrows") ref_rows = atoi(nx().c_str());
        else if (a == "--sweep") do_sweep = true;
        else if (a == "--list") do_list = true;
        else if (a == "--synth") synth = true;
        else if (a == "--burst") burst = atoi(nx().c_str());
        else if (a == "--only") {
            int w = 0, r = 0;
            if (sscanf(nx().c_str(), "%d,%d", &w, &r) != 2) { printf("bad --only w,r\n"); return 1; }
            only.push_back({w, r});
        } else { printf("unknown arg %s\n", a.c_str()); return 1; }
    }

    Gguf g;
    if (!gguf_path.empty() && !g.open(gguf_path.c_str())) return 1;

    if (do_list) {
        printf("# gguf %s: %llu tensors, alignment %llu\n", gguf_path.c_str(),
               (unsigned long long) g.n_tensors, (unsigned long long) g.alignment);
        printf("# %-44s %6s %10s %10s %10s\n", "name", "type", "ne0(K)", "ne1(N)", "MB");
        for (const auto & t : g.tensors) {
            if (t.ne.size() < 2) continue;
            const bool q4k = t.type == GGML_TYPE_Q4_K;
            printf("  %-44s %6u %10llu %10llu %10.2f%s\n", t.name.c_str(), t.type,
                   (unsigned long long) t.ne[0], (unsigned long long) t.ne[1],
                   (double) t.ne[0] * t.ne[1] * (q4k ? 4.5 / 8 : 1) / 1048576.0,
                   q4k ? "  Q4_K" : "");
        }
        return 0;
    }

    // ---- weight data ----
    std::vector<uint8_t> wh;
    std::string src;
    if (!tensor_name.empty()) {
        const GgufTensor * t = g.find(tensor_name);
        if (!t) { printf("tensor %s not found\n", tensor_name.c_str()); return 1; }
        if (t->type != GGML_TYPE_Q4_K) { printf("tensor %s is type %u, not Q4_K\n", tensor_name.c_str(), t->type); return 1; }
        K = (int) t->ne[0];
        N = (int) t->ne[1];
        if (!g.read_tensor(*t, wh)) { printf("read failed\n"); return 1; }
        src = "gguf:" + tensor_name;
    } else if (!synth && !gguf_path.empty()) {
        // first Q4_K tensor with >= 2 dims
        for (const auto & t : g.tensors) {
            if (t.type == GGML_TYPE_Q4_K && t.ne.size() >= 2) {
                K = (int) t.ne[0]; N = (int) t.ne[1];
                if (!g.read_tensor(t, wh)) { printf("read failed\n"); return 1; }
                src = "gguf:" + t.name;
                break;
            }
        }
    }
    if (wh.empty()) {
        synth = true;
        wh.resize((size_t) N * K / QK_K * sizeof(block_q4_K));
        // deterministic pseudo-random bytes, with sane fp16 dm so the math is finite
        uint32_t s = 12345;
        for (size_t i = 0; i < wh.size(); ++i) { s = s * 1664525u + 1013904223u; wh[i] = (uint8_t) (s >> 24); }
        block_q4_K * blocks = (block_q4_K *) wh.data();
        for (size_t b = 0; b < wh.size() / sizeof(block_q4_K); ++b) {
            s = s * 1664525u + 1013904223u;
            const float d = 0.0005f + 0.02f * (float) ((s >> 8) & 0xFFFF) / 65535.0f;
            s = s * 1664525u + 1013904223u;
            const float mn = -0.5f * d * (float) ((s >> 8) & 0xFFFF) / 65535.0f;
            blocks[b].dm = __floats2half2_rn(d, mn);
        }
        src = "synthetic";
    }
    if (K % QK_K) { printf("K=%d not a multiple of %d\n", K, QK_K); return 1; }

    // ---- x ----
    std::vector<float> xf((size_t) K);
    {
        uint32_t s = 999;
        for (int i = 0; i < K; ++i) {
            s = s * 1664525u + 1013904223u;
            xf[i] = 2.0f * (float) ((s >> 8) & 0xFFFF) / 65535.0f - 1.0f;  // uniform [-1,1)
        }
    }
    std::vector<block_q8_1> xq((size_t) K / QK8_1);
    quantize_row_q8_1(xf.data(), xq.data(), K);

    // ---- CPU reference (double): dequant(w) . dequant(q8_1(x)) ----
    const int nr_ref = std::min(N, ref_rows);
    std::vector<double> xdq((size_t) K);
    for (int k = 0; k < K; k += QK8_1) {
        const float d = __low2float(xq[k / QK8_1].ds);
        for (int j = 0; j < QK8_1; ++j) xdq[k + j] = (double) d * xq[k / QK8_1].qs[j];
    }
    std::vector<double> ref(nr_ref, 0.0);
    {
        const block_q4_K * wb = (const block_q4_K *) wh.data();
        std::vector<double> wd(QK_K);
        for (int n = 0; n < nr_ref; ++n) {
            double sum = 0.0;
            for (int kb = 0; kb < K / QK_K; ++kb) {
                dequant_q4_K_block(&wb[(size_t) n * (K / QK_K) + kb], wd.data());
                for (int j = 0; j < QK_K; ++j) sum += wd[j] * xdq[kb * QK_K + j];
            }
            ref[n] = sum;
        }
    }

    // ---- device buffers ----
    void * dw = nullptr; void * dxq = nullptr; float * dy = nullptr;
    HIP_CHECK(hipMalloc(&dw, wh.size()));
    HIP_CHECK(hipMalloc(&dxq, xq.size() * sizeof(block_q8_1)));
    HIP_CHECK(hipMalloc(&dy, (size_t) N * sizeof(float)));
    HIP_CHECK(hipMemcpy(dw, wh.data(), wh.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dxq, xq.data(), xq.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dy, 0, (size_t) N * sizeof(float)));

    const double wbytes = (double) N * K * 4.5 / 8.0;
    const double xbytes = (double) K * 4.0;       // x as fp32, as in the task's traffic formula
    const double ybytes = (double) N * 4.0;
    const double tbytes = wbytes + xbytes + ybytes;

    printf("# MMVQ Q4_K decode replica | src=%s N=%d K=%d | w=%.2f MB (4.5 bit) | iters=%d rounds=%d\n",
           src.c_str(), N, K, wbytes / 1048576.0, iters, rounds);
    printf("# upstream tables for ncols_dst=1: RDNA1=(nwarps 1,rows 1) RDNA2=(1,1) RDNA3_0=(1,1) "
           "GENERIC=(4,1) TURING=(2,1) RDNA4=(8,1) GB10=(8,1)+smallk\n");
    printf("# %-6s %-5s %9s %9s %8s %8s %7s %11s %11s\n",
           "nwarps", "rows", "ms", "GB/s", "%421", "GB/s(tot)", "%421t", "max_abs", "rel_fro");
    fflush(stdout);

    std::vector<std::pair<int, int>> cfgs;
    if (!only.empty()) cfgs = only;
    else if (do_sweep) {
        for (int w : {1, 2, 4, 8})
            for (int r : {1, 2, 4, 8}) cfgs.push_back({w, r});
    } else {
        cfgs = {{1, 1}, {2, 1}, {4, 1}, {8, 1}};
    }

    for (auto & c : cfgs) {
        const int nw = c.first, rw = c.second;
        double ms = -1.0;
        hipMemset(dy, 0, (size_t) N * sizeof(float));
        if      (nw == 1 && rw == 1) ms = run_cfg<1, 1>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 1 && rw == 2) ms = run_cfg<1, 2>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 1 && rw == 4) ms = run_cfg<1, 4>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 1 && rw == 8) ms = run_cfg<1, 8>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 2 && rw == 1) ms = run_cfg<2, 1>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 2 && rw == 2) ms = run_cfg<2, 2>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 2 && rw == 4) ms = run_cfg<2, 4>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 2 && rw == 8) ms = run_cfg<2, 8>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 4 && rw == 1) ms = run_cfg<4, 1>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 4 && rw == 2) ms = run_cfg<4, 2>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 4 && rw == 4) ms = run_cfg<4, 4>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 4 && rw == 8) ms = run_cfg<4, 8>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 8 && rw == 1) ms = run_cfg<8, 1>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 8 && rw == 2) ms = run_cfg<8, 2>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 8 && rw == 4) ms = run_cfg<8, 4>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        else if (nw == 8 && rw == 8) ms = run_cfg<8, 8>(dw, dxq, dy, N, K, iters, rounds, pause_ms, burst);
        if (ms < 0) continue;

        // correctness against the double reference
        std::vector<float> got(N);
        HIP_CHECK(hipMemcpy(got.data(), dy, (size_t) N * sizeof(float), hipMemcpyDeviceToHost));
        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (int n = 0; n < nr_ref; ++n) {
            const double d = fabs((double) got[n] - ref[n]);
            max_abs = std::max(max_abs, d);
            num += d * d;
            den += ref[n] * ref[n];
        }
        const double rel_fro = sqrt(num / den);

        const double gbs_w = wbytes / 1e9 / (ms / 1000.0);
        const double gbs_t = tbytes / 1e9 / (ms / 1000.0);
        printf("  %-6d %-5d %9.4f %9.1f %7.1f%% %8.1f %6.1f%% %11.3e %11.3e\n",
               nw, rw, ms, gbs_w, gbs_w / 421.0 * 100.0, gbs_t, gbs_t / 421.0 * 100.0, max_abs, rel_fro);
        fflush(stdout);
    }

    hipFree(dw); hipFree(dxq); hipFree(dy);
    return 0;
}
