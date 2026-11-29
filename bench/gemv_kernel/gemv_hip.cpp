// ---------------------------------------------------------------------------
// Standalone HIP GEMV for AMD RX 5700 XT (gfx1010, RDNA1, wave32).
//
//   y[m,n] = sum_k x[m,k] * w[n,k]        (all row-major, C = A*B^T semantics)
//
// dtypes: fp16, bf16, fp32.  Shapes targeted: (M=1,N=4096,K=4096),
// (M=1,N=11008,K=4096), (M=8,N=4096,K=4096).  K must be a multiple of the
// 16-byte vector width; N must be a multiple of ROWS (grid.x = N/ROWS).
//
// Design space swept here:
//   THREADS  128 / 256 / 512         threads per block
//   ROWS     1 / 2 / 4 / 8 / 16      weight rows handled by one block
//                                    (threads are split into ROWS groups of
//                                     TPR = THREADS/ROWS, TPR multiple of 32)
//   SPLIT    1 / 2 / 4 / 8           split-K: grid.y slices of K, fp32
//                                    atomicAdd into yacc, then a finalize pass
//
// Build:
//   cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\
//   VC\Auxiliary\Build\vcvars64.bat" >nul && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe
//   --offload-arch=gfx1010 -O3 gemv_hip.cpp -o gemv_hip.exe'
//
// Run (needs D:\Ai_Progs\rocm-sdk\bin on PATH for amdhip64_7.dll):
//   set PATH=D:\Ai_Progs\rocm-sdk\bin;%PATH%
//   gemv_hip.exe --mode bwprobe              # raw read ceiling (~421 GB/s)
//   gemv_hip.exe --mode sweep --dtype fp16 --m 1 --n 4096 --k 4096
//   gemv_hip.exe --mode best  --dtype fp16 --m 1 --n 4096 --k 4096 --iter 100
//   gemv_hip.exe --mode only  --only 256,2,1,1,0 --dtype fp16 --m 1 --n 4096
//
// Winner configs for this box (RX 5700 XT, 448 GB/s spec, 421 GB/s measured
// streaming-read ceiling) are frozen in kFrozen[], measured with
// --iters 100 --rounds 3:
//   fp16 M=1 N=4096   0.0880 ms  381.3 GB/s (85.1% of spec, 90.5% of ceiling)
//   fp16 M=1 N=11008  0.2290 ms  393.9 GB/s (87.9%)
//   fp16 M=8 N=4096   0.1034 ms  325.8 GB/s (72.7%)
//   bf16 M=1 N=4096   0.0912 ms  367.9 GB/s (82.1%)
//   bf16 M=1 N=11008  0.2362 ms  381.9 GB/s (85.2%)
//   bf16 M=8 N=4096   0.0991 ms  340.0 GB/s (75.9%)
//   fp32 M=1 N=4096   0.1738 ms  386.2 GB/s (86.2%)
//   fp32 M=1 N=11008  0.4623 ms  390.2 GB/s (87.1%)
//   fp32 M=8 N=4096   0.1900 ms  354.7 GB/s (79.2%)
// ---------------------------------------------------------------------------
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define HIP_CHECK(x)                                                          \
  do {                                                                        \
    hipError_t _e = (x);                                                      \
    if (_e != hipSuccess) {                                                   \
      printf("HIP error %s at line %d\n", hipGetErrorString(_e), __LINE__);   \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

static const double PEAK_GBS = 448.0;

// ------------------------------- scalar traits -----------------------------
struct bf16_t {
  unsigned short x;
};

template <typename T>
struct Tr;

template <>
struct Tr<__half> {
  static constexpr int VW = 8;  // elements per 16-byte load
  static constexpr const char* name = "fp16";
  static __device__ __forceinline__ void unpack(const uint4& v, float* out) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
  static __host__ __device__ __forceinline__ float tof(__half v) {
    return __half2float(v);
  }
  static __host__ __device__ __forceinline__ __half fromf(float v) {
    return __float2half_rn(v);
  }
};

template <>
struct Tr<bf16_t> {
  static constexpr int VW = 8;
  static constexpr const char* name = "bf16";
  static __device__ __forceinline__ void unpack(const uint4& v, float* out) {
    const unsigned short* s = reinterpret_cast<const unsigned short*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = __uint_as_float((unsigned)s[i] << 16);
  }
  static __host__ __device__ __forceinline__ float tof(bf16_t v) {
    unsigned u = (unsigned)v.x << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
  }
  static __host__ __device__ __forceinline__ bf16_t fromf(float v) {
    unsigned u;
    memcpy(&u, &v, 4);
    // round-to-nearest-even on the 16 discarded mantissa bits
    unsigned lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    bf16_t r;
    r.x = (unsigned short)(u >> 16);
    return r;
  }
};

template <>
struct Tr<float> {
  static constexpr int VW = 4;
  static constexpr const char* name = "fp32";
  static __device__ __forceinline__ void unpack(const uint4& v, float* out) {
    const float* f = reinterpret_cast<const float*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = f[i];
  }
  static __host__ __device__ __forceinline__ float tof(float v) { return v; }
  static __host__ __device__ __forceinline__ float fromf(float v) { return v; }
};

// ------------------------------- the kernel --------------------------------
// One block owns ROWS weight rows, split into ROWS groups of TPR threads.
// Each group reduces its slice of K, then a shuffle + LDS tree finishes it.
template <typename T, int THREADS, int ROWS, int M, bool SPLITK>
__global__ void __launch_bounds__(THREADS) gemv_k(const T* __restrict__ w,
                                                  const T* __restrict__ x,
                                                  T* __restrict__ y,
                                                  float* __restrict__ yacc,
                                                  int N, int K, int split) {
  constexpr int TPR = THREADS / ROWS;   // threads per weight row
  constexpr int WPR = TPR / 32;         // warps per row group
  constexpr int VW = Tr<T>::VW;

  const int tid = threadIdx.x % TPR;
  const int r = threadIdx.x / TPR;
  const int row = blockIdx.x * ROWS + r;

  const int kper = K / split;
  const int k0 = blockIdx.y * kper;
  const int kend = k0 + kper;

  const T* __restrict__ wrow = w + (size_t)row * K;

  float acc[M];
#pragma unroll
  for (int i = 0; i < M; ++i) acc[i] = 0.f;

#pragma unroll 4
  for (int k = k0 + tid * VW; k < kend; k += TPR * VW) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wrow + k);
    uint4 xv[M];
#pragma unroll
    for (int m = 0; m < M; ++m)
      xv[m] = *reinterpret_cast<const uint4*>(x + (size_t)m * K + k);

    float wf[VW];
    Tr<T>::unpack(wv, wf);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float xf[VW];
      Tr<T>::unpack(xv[m], xf);
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int i = 0; i < VW; i += 4) {
        a0 = fmaf(wf[i + 0], xf[i + 0], a0);
        a1 = fmaf(wf[i + 1], xf[i + 1], a1);
        a2 = fmaf(wf[i + 2], xf[i + 2], a2);
        a3 = fmaf(wf[i + 3], xf[i + 3], a3);
      }
      acc[m] += (a0 + a1) + (a2 + a3);
    }
  }

  // ---- reduction inside the row group ----
  __shared__ float sm[ROWS * M * (WPR > 1 ? WPR : 1)];
  const int lane = threadIdx.x & 31;

#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffffffffffull, v, off);
    acc[m] = v;
  }

  if (WPR > 1) {
    const int warpInRow = tid >> 5;
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) sm[(r * M + m) * WPR + warpInRow] = acc[m];
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float v = 0.f;
        for (int wi = 0; wi < WPR; ++wi) v += sm[(r * M + m) * WPR + wi];
        if (SPLITK)
          atomicAdd(yacc + (size_t)m * N + row, v);
        else
          y[(size_t)m * N + row] = Tr<T>::fromf(v);
      }
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if (SPLITK)
          atomicAdd(yacc + (size_t)m * N + row, acc[m]);
        else
          y[(size_t)m * N + row] = Tr<T>::fromf(acc[m]);
      }
    }
  }
}

// ---------------------- multi-row register-blocked kernel -------------------
// Used for M>1.  All THREADS cooperate on the same ROWS weight rows, so the
// activation vector is loaded ONCE per k-chunk per thread and reused across
// all ROWS rows and all MM activation rows held in registers.  In the
// row-group kernel above every row re-loads and re-converts x, which is what
// makes M=8 ALU/issue bound.
template <typename T, int THREADS, int ROWS, int M, int MM>
__global__ void __launch_bounds__(THREADS) gemv_mb(const T* __restrict__ w,
                                                   const T* __restrict__ x,
                                                   T* __restrict__ y,
                                                   int N, int K) {
  constexpr int VW = Tr<T>::VW;
  constexpr int NW = THREADS / 32;   // warps per block
  const int tid = threadIdx.x;
  const int row0 = blockIdx.x * ROWS;

  float acc[ROWS][M];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

  for (int k = tid * VW; k < K; k += THREADS * VW) {
#pragma unroll
    for (int mc = 0; mc < M / MM; ++mc) {
      float xf[MM][VW];
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        const uint4 xv =
            *reinterpret_cast<const uint4*>(x + (size_t)(mc * MM + m) * K + k);
        Tr<T>::unpack(xv, xf[m]);
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const uint4 wv =
            *reinterpret_cast<const uint4*>(w + (size_t)(row0 + r) * K + k);
        float wf[VW];
        Tr<T>::unpack(wv, wf);
#pragma unroll
        for (int m = 0; m < MM; ++m) {
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
          for (int i = 0; i < VW; i += 4) {
            a0 = fmaf(wf[i + 0], xf[m][i + 0], a0);
            a1 = fmaf(wf[i + 1], xf[m][i + 1], a1);
            a2 = fmaf(wf[i + 2], xf[m][i + 2], a2);
            a3 = fmaf(wf[i + 3], xf[m][i + 3], a3);
          }
          acc[r][mc * MM + m] += (a0 + a1) + (a2 + a3);
        }
      }
    }
  }

  __shared__ float sm[NW * ROWS * M];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffffffffffull, v, off);
      if (lane == 0) sm[warp * ROWS * M + r * M + m] = v;
    }
  __syncthreads();
  if (tid < ROWS * M) {
    const int r = tid / M;
    const int m = tid % M;
    float v = 0.f;
    for (int wi = 0; wi < NW; ++wi) v += sm[wi * ROWS * M + tid];
    y[(size_t)m * N + row0 + r] = Tr<T>::fromf(v);
  }
}

template <typename T>
__global__ void gemv_finalize(const float* __restrict__ yacc,
                              T* __restrict__ y, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) y[i] = Tr<T>::fromf(yacc[i]);
}

// --------------------- raw streaming-read bandwidth probe -------------------
// Upper bound on what any GEMV kernel can reach: pure 16-byte reads of one
// big buffer, no arithmetic worth counting and no output traffic.
template <int THREADS>
__global__ void __launch_bounds__(THREADS) bw_probe(const uint4* __restrict__ p,
                                                    unsigned* __restrict__ out,
                                                    long nvec) {
  unsigned a = 0;
  const long stride = (long)gridDim.x * THREADS;
  for (long i = (long)blockIdx.x * THREADS + threadIdx.x; i < nvec; i += stride) {
    uint4 v = p[i];
    a |= (v.x ^ v.y) | (v.z ^ v.w);
  }
  __shared__ unsigned sm[THREADS / 32];
  a ^= __shfl_down_sync(0xffffffffffffffffull, a, 16);
  a ^= __shfl_down_sync(0xffffffffffffffffull, a, 8);
  a ^= __shfl_down_sync(0xffffffffffffffffull, a, 4);
  a ^= __shfl_down_sync(0xffffffffffffffffull, a, 2);
  a ^= __shfl_down_sync(0xffffffffffffffffull, a, 1);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = a;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned r = 0;
    for (int i = 0; i < THREADS / 32; ++i) r ^= sm[i];
    out[blockIdx.x] = r;
  }
}

// --------------------------- dispatch / launching --------------------------
struct Args {
  const void* w;
  const void* x;
  void* y;
  float* yacc;
  int N, K;
  hipStream_t s;
};

template <typename T, int TH, int RO, int M, bool SK>
static void launch_one(const Args& a, int split) {
  const int nx = a.N / RO;
  dim3 grid(nx, SK ? split : 1);
  gemv_k<T, TH, RO, M, SK><<<grid, TH, 0, a.s>>>(
      (const T*)a.w, (const T*)a.x, (T*)a.y, a.yacc, a.N, a.K, split);
  if (SK)
    gemv_finalize<T><<<(M * a.N + 255) / 256, 256, 0, a.s>>>(
        a.yacc, (T*)a.y, M * a.N);
}

template <typename T, int M, bool SK>
static void dispatch_tr(int th, int ro, const Args& a, int split) {
#define TRY(TH_, RO_)                                    \
  if (th == TH_ && ro == RO_) {                          \
    launch_one<T, TH_, RO_, M, SK>(a, split);            \
    return;                                              \
  }
  TRY(128, 1)
  TRY(128, 2)
  TRY(128, 4)
  TRY(256, 1)
  TRY(256, 2)
  TRY(256, 4)
  TRY(256, 8)
  TRY(512, 1)
  TRY(512, 2)
  TRY(512, 4)
  TRY(512, 8)
  TRY(512, 16)
#undef TRY
  printf("FATAL: unsupported th=%d ro=%d\n", th, ro);
  exit(1);
}

template <typename T, int TH, int RO, int M, int MM>
static void launch_mb(const Args& a) {
  const int nx = a.N / RO;
  gemv_mb<T, TH, RO, M, MM><<<nx, TH, 0, a.s>>>((const T*)a.w, (const T*)a.x,
                                               (T*)a.y, a.N, a.K);
}

template <typename T, int M>
static void dispatch_mb(int th, int ro, int mm, const Args& a) {
#define TRY2(TH_, RO_, MM_)                                    \
  if (th == TH_ && ro == RO_ && mm == MM_) {                   \
    launch_mb<T, TH_, RO_, M, MM_>(a);                         \
    return;                                                    \
  }
  TRY2(128, 1, 1) TRY2(128, 2, 1) TRY2(128, 4, 1) TRY2(128, 8, 1)
  TRY2(256, 1, 1) TRY2(256, 2, 1) TRY2(256, 4, 1) TRY2(256, 8, 1)
  TRY2(512, 1, 1) TRY2(512, 2, 1) TRY2(512, 4, 1) TRY2(512, 8, 1)
  if (M >= 2) {
    TRY2(128, 1, 2) TRY2(128, 2, 2) TRY2(128, 4, 2) TRY2(128, 8, 2)
    TRY2(256, 1, 2) TRY2(256, 2, 2) TRY2(256, 4, 2) TRY2(256, 8, 2)
    TRY2(512, 1, 2) TRY2(512, 2, 2) TRY2(512, 4, 2) TRY2(512, 8, 2)
  }
  if (M >= 4) {
    TRY2(128, 1, 4) TRY2(128, 2, 4) TRY2(128, 4, 4) TRY2(128, 8, 4)
    TRY2(256, 1, 4) TRY2(256, 2, 4) TRY2(256, 4, 4) TRY2(256, 8, 4)
    TRY2(512, 1, 4) TRY2(512, 2, 4) TRY2(512, 4, 4) TRY2(512, 8, 4)
  }
  if (M >= 8) {
    TRY2(128, 1, 8) TRY2(128, 2, 8) TRY2(128, 4, 8) TRY2(128, 8, 8)
    TRY2(256, 1, 8) TRY2(256, 2, 8) TRY2(256, 4, 8) TRY2(256, 8, 8)
    TRY2(512, 1, 8) TRY2(512, 2, 8) TRY2(512, 4, 8) TRY2(512, 8, 8)
  }
#undef TRY2
  printf("FATAL: unsupported mb th=%d ro=%d mm=%d M=%d\n", th, ro, mm, M);
  exit(1);
}

template <typename T, int M>
static void dispatch_sk(int th, int ro, const Args& a, int split) {
  if (split == 1)
    dispatch_tr<T, M, false>(th, ro, a, 1);
  else
    dispatch_tr<T, M, true>(th, ro, a, split);
}

template <typename T>
static void dispatch_m(int m, int th, int ro, const Args& a, int split) {
  if (m == 1)
    dispatch_sk<T, 1>(th, ro, a, split);
  else if (m == 8)
    dispatch_sk<T, 8>(th, ro, a, split);
  else {
    printf("FATAL: only M in {1,8} instantiated (got %d)\n", m);
    exit(1);
  }
}

template <typename T>
static void dispatch_any(int kern, int m, int th, int ro, int mm,
                         const Args& a, int split) {
  if (kern == 0) {
    if (m == 1) dispatch_sk<T, 1>(th, ro, a, split);
    else if (m == 8) dispatch_sk<T, 8>(th, ro, a, split);
    else { printf("FATAL: row-group kernel needs M in {1,8}\n"); exit(1); }
  } else {
    if (m == 1) dispatch_mb<T, 1>(th, ro, mm, a);
    else if (m == 8) dispatch_mb<T, 8>(th, ro, mm, a);
    else { printf("FATAL: multi-row kernel needs M in {1,8}\n"); exit(1); }
  }
}

static void dispatch_dt(const std::string& dt, int kern, int m, int th, int ro,
                        int mm, const Args& a, int split) {
  if (dt == "fp16")
    dispatch_any<__half>(kern, m, th, ro, mm, a, split);
  else if (dt == "bf16")
    dispatch_any<bf16_t>(kern, m, th, ro, mm, a, split);
  else if (dt == "fp32")
    dispatch_any<float>(kern, m, th, ro, mm, a, split);
  else {
    printf("FATAL: bad dtype %s\n", dt.c_str());
    exit(1);
  }
}

static size_t dtype_size(const std::string& dt) {
  return dt == "fp32" ? 4 : 2;
}

// ---------------------------- host side helpers ----------------------------
template <typename T>
static void fill_rand(std::vector<T>& v, unsigned seed) {
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (auto& e : v) e = Tr<T>::fromf((float)nd(gen));
}

// CPU double-precision reference: ref[m,n] = sum_k x[m,k]*w[n,k]
static void cpu_ref(const std::string& dt, const void* xh, const void* wh,
                    int M, int N, int K, std::vector<double>& ref) {
  ref.assign((size_t)M * N, 0.0);
  std::vector<double> xd((size_t)M * K), wd((size_t)N * K);
  if (dt == "fp16") {
    const __half* p = (const __half*)xh;
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = (double)__half2float(p[i]);
    const __half* q = (const __half*)wh;
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = (double)__half2float(q[i]);
  } else if (dt == "bf16") {
    const bf16_t* p = (const bf16_t*)xh;
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = (double)Tr<bf16_t>::tof(p[i]);
    const bf16_t* q = (const bf16_t*)wh;
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = (double)Tr<bf16_t>::tof(q[i]);
  } else {
    const float* p = (const float*)xh;
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = (double)p[i];
    const float* q = (const float*)wh;
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = (double)q[i];
  }
  for (int m = 0; m < M; ++m) {
    const double* xr = &xd[(size_t)m * K];
    for (int n = 0; n < N; ++n) {
      const double* wr = &wd[(size_t)n * K];
      double s = 0.0;
      for (int k = 0; k < K; ++k) s += xr[k] * wr[k];
      ref[(size_t)m * N + n] = s;
    }
  }
}

struct Result {
  double ms;
  double gbs;
  double pct;
  double max_abs;
  double rel_fro;
};

struct Stats {
  double p10, p50, p90, mean, wall;
};

// Runs `fn` iters times with per-iteration GPU events.  Returns the
// distribution of per-iteration kernel times (p50 is the reported figure), the
// loop mean from GPU timestamps, and the CPU wall-clock time per iteration.
static Stats time_iters(const std::function<void()>& fn, int iters,
                        std::vector<hipEvent_t>& pool) {
  for (int i = 0; i <= iters; ++i)
    HIP_CHECK(hipEventRecord(pool[i], 0));
  auto wall0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    fn();
    HIP_CHECK(hipEventRecord(pool[i + 1], 0));
  }
  HIP_CHECK(hipDeviceSynchronize());
  auto wall1 = std::chrono::steady_clock::now();
  double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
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
  s.p10 = t[(size_t)(0.10 * (iters - 1))];
  s.p50 = t[iters / 2];
  s.p90 = t[(size_t)(0.90 * (iters - 1))];
  s.mean = (double)tot / (double)iters;
  s.wall = wall_ms / (double)iters;
  return s;
}

// ------------------------- frozen production configs ------------------------
// Winners of the sweep, keyed by (dtype, M, N).  kKernelCfg is what a caller
// would hard-code; `--mode best` uses exactly this table.
struct FrozenCfg {
  const char* dtype;
  int M, N;
  int th, ro, sp, mm, kern;
};

static const FrozenCfg kFrozen[] = {
    // dtype   M     N     th   rows split mm kern
    {"fp16",   1,  4096,  256,   2,    1,   1,   0},
    {"fp16",   1, 11008,  512,   4,    1,   1,   0},
    {"fp16",   8,  4096,  128,   2,    1,   8,   1},
    {"bf16",   1,  4096,  512,   4,    1,   1,   0},
    {"bf16",   1, 11008,  512,   4,    1,   1,   0},
    {"bf16",   8,  4096,  256,   2,    1,   1,   1},
    {"fp32",   1,  4096,  256,   1,    1,   1,   0},
    {"fp32",   1, 11008,  512,   2,    1,   1,   0},
    {"fp32",   8,  4096,  256,   2,    1,   1,   1},
};

// Fallback when (dtype,M,N) is not in the table: keep the shape-level winner.
static FrozenCfg frozen_lookup(const std::string& dt, int M, int N) {
  for (const auto& c : kFrozen)
    if (dt == c.dtype && c.M == M && c.N == N) return c;
  for (const auto& c : kFrozen)
    if (dt == c.dtype && c.M == M) return c;
  return FrozenCfg{"fp16", 1, 4096, 256, 1, 1, 1, 0};
}

int main(int argc, char** argv) {
  std::string dtype = "fp16";
  std::string mode = "sweep";
  int N = 4096, K = 4096, M = 1;
  int iters = 60, rounds = 1, gpu_pause_ms = 0, burst = 1;
  unsigned seed = 1234;
  std::vector<std::string> only_specs;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--dtype") dtype = nx();
    else if (a == "--mode") mode = nx();
    else if (a == "--n") N = atoi(nx().c_str());
    else if (a == "--k") K = atoi(nx().c_str());
    else if (a == "--m") M = atoi(nx().c_str());
    else if (a == "--iters") iters = atoi(nx().c_str());
    else if (a == "--rounds") rounds = atoi(nx().c_str());
    else if (a == "--pause") gpu_pause_ms = atoi(nx().c_str());
    else if (a == "--burst") burst = atoi(nx().c_str());
    else if (a == "--only") only_specs.push_back(nx());
    else { printf("unknown arg %s\n", a.c_str()); return 1; }
  }

  const size_t esz = dtype_size(dtype);
  // Hard requirements of the kernels: 16-byte vector loads along K and an
  // exact number of rows per block.  Fail loudly instead of silently
  // computing garbage.
  if (K % (int)(16 / esz) != 0) {
    printf("FATAL: K=%d must be a multiple of %d for 16-byte vector loads\n", K,
           (int)(16 / esz));
    return 1;
  }
  if (M != 1 && M != 8) {
    printf("FATAL: M=%d not instantiated (only 1 and 8)\n", M);
    return 1;
  }
  const size_t wbytes = (size_t)N * K * esz;
  const size_t xbytes = (size_t)M * K * esz;
  const size_t ybytes = (size_t)M * N * esz;

  printf("# gemv_hip dtype=%s M=%d N=%d K=%d w=%.1fMB x=%.1fMB iters=%d rounds=%d\n",
         dtype.c_str(), M, N, K, wbytes / 1048576.0, xbytes / 1048576.0, iters,
         rounds);

  // ------------------------- raw read bandwidth probe ----------------------
  if (mode == "bwprobe") {
    const size_t probe_bytes = (size_t)256 << 20;   // 256 MiB
    const long nvec = (long)(probe_bytes / 16);
    void* pb = nullptr;
    unsigned* pout = nullptr;
    HIP_CHECK(hipMalloc(&pb, probe_bytes));
    HIP_CHECK(hipMemset(pb, 0x5a, probe_bytes));
    HIP_CHECK(hipMalloc((void**)&pout, 8192 * sizeof(unsigned)));
    std::vector<hipEvent_t> pl(iters + 1);
    for (auto& e : pl) HIP_CHECK(hipEventCreate(&e));
    printf("# raw streaming read probe, %.0f MiB buffer\n",
           probe_bytes / 1048576.0);
    printf("# %6s %6s %9s %8s %7s\n", "blocks", "thr", "ms", "GB/s", "%peak");
    const int BLS[] = {512, 1024, 2048, 4096, 8192};
    const int THR[] = {128, 256, 512};
    for (int nb : BLS)
      for (int th : THR) {
        auto fn = [&]() {
          if (th == 128) bw_probe<128><<<nb, 128>>>( (const uint4*)pb, pout, nvec);
          else if (th == 256) bw_probe<256><<<nb, 256>>>((const uint4*)pb, pout, nvec);
          else bw_probe<512><<<nb, 512>>>( (const uint4*)pb, pout, nvec);
        };
        for (int i = 0; i < 5; ++i) fn();
        HIP_CHECK(hipDeviceSynchronize());
        auto pr = time_iters(fn, iters, pl);
        double gbs = (double)probe_bytes / 1e9 / (pr.p50 / 1000.0);
        printf("  %6d %6d %9.4f %8.1f %6.1f%%   mean=%.4f\n", nb, th, pr.p50,
               gbs, gbs / PEAK_GBS * 100.0, pr.mean);
        fflush(stdout);
      }
    for (auto e : pl) hipEventDestroy(e);
    hipFree(pb);
    hipFree(pout);
    return 0;
  }

  // host data
  std::vector<unsigned char> hy(ybytes);
  std::vector<__half> hw16, hx16;
  std::vector<bf16_t> hwb, hxb;
  std::vector<float> hw32, hx32;
  void* hwp = nullptr;
  void* hxp = nullptr;
  if (dtype == "fp16") {
    hw16.resize((size_t)N * K); hx16.resize((size_t)M * K);
    fill_rand<__half>(hw16, seed); fill_rand<__half>(hx16, seed + 1);
    hwp = hw16.data(); hxp = hx16.data();
  } else if (dtype == "bf16") {
    hwb.resize((size_t)N * K); hxb.resize((size_t)M * K);
    fill_rand<bf16_t>(hwb, seed); fill_rand<bf16_t>(hxb, seed + 1);
    hwp = hwb.data(); hxp = hxb.data();
  } else {
    hw32.resize((size_t)N * K); hx32.resize((size_t)M * K);
    fill_rand<float>(hw32, seed); fill_rand<float>(hx32, seed + 1);
    hwp = hw32.data(); hxp = hx32.data();
  }

  std::vector<double> ref;
  cpu_ref(dtype, hxp, hwp, M, N, K, ref);

  void *dw = nullptr, *dx = nullptr, *dy = nullptr;
  float* dyacc = nullptr;
  HIP_CHECK(hipMalloc(&dw, wbytes));
  HIP_CHECK(hipMalloc(&dx, xbytes));
  HIP_CHECK(hipMalloc(&dy, ybytes));
  HIP_CHECK(hipMalloc((void**)&dyacc, (size_t)M * N * sizeof(float)));
  HIP_CHECK(hipMemcpy(dw, hwp, wbytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dx, hxp, xbytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dy, 0, ybytes));

  Args args{dw, dx, dy, dyacc, N, K, 0};

  if (burst < 1) burst = 1;
  std::vector<hipEvent_t> pool(iters + 1);
  for (auto& e : pool) HIP_CHECK(hipEventCreate(&e));

  const double traffic = (double)((double)N * K + (double)M * K + (double)M * N) * esz;
  const double traffic_gb = traffic / 1e9;

  // ------------- config table -------------
  // kern 0 = row-group (ROWS thread groups, one row each; split-K allowed)
  // kern 1 = multi-row register blocked (all threads on ROWS rows; x reused)
  struct Cfg { int th, ro, sp, mm, kern; };
  std::vector<Cfg> cfgs;
  if (mode == "sweep") {
    const int THS[] = {128, 256, 512};
    const int ROS[] = {1, 2, 4, 8, 16};
    const int SPS[] = {1, 2, 4, 8};
    for (int th : THS)
      for (int ro : ROS)
        for (int sp : SPS) {
          if (ro > th / 32) continue;          // need >=1 warp per row
          if ((th / ro) % 32) continue;        // TPR multiple of wave size
          if (N % ro) continue;                // grid.x must be exact
          if (K % sp) continue;
          if ((K / sp) % (16 / (int)esz)) continue;  // 16B alignment of slices
          cfgs.push_back({th, ro, sp, 1, 0});
        }
    const int ROS2[] = {1, 2, 4, 8};
    for (int th : THS)
      for (int ro : ROS2) {
        if (N % ro) continue;
        if (ro * M > th) continue;              // one lane must own (r,m)
        for (int mm = 1; mm <= M && mm <= 8; mm <<= 1) {
          if (M % mm) continue;
          cfgs.push_back({th, ro, 1, mm, 1});
        }
      }
  } else if (mode == "only") {
    // --only th,rows,split,mm,kern  (repeatable) - pin exact configs
    for (const auto& s : only_specs) {
      int th = 0, ro = 0, sp = 0, mm = 1, kern = 0;
      if (sscanf(s.c_str(), "%d,%d,%d,%d,%d", &th, &ro, &sp, &mm, &kern) < 3) {
        printf("bad --only spec %s\n", s.c_str());
        return 1;
      }
      cfgs.push_back({th, ro, sp, mm, kern});
    }
    if (cfgs.empty()) { printf("--mode only needs --only\n"); return 1; }
  } else if (mode == "best") {
    FrozenCfg f = frozen_lookup(dtype, M, N);
    printf("# frozen cfg for %s M=%d N=%d: th=%d rows=%d split=%d mm=%d kern=%d\n",
           dtype.c_str(), M, N, f.th, f.ro, f.sp, f.mm, f.kern);
    cfgs.push_back({f.th, f.ro, f.sp, f.mm, f.kern});
  } else {
    cfgs.push_back({256, 1, 1, 1, 0});
  }

  printf("# %-5s %3s %4s %5s %3s %3s %4s %9s %8s %7s %10s %10s\n", "dtype",
         "th", "rows", "split", "mm", "ker", "M", "ms", "GB/s", "%peak",
         "max_abs", "rel_fro");
  fflush(stdout);

  Result best{1e9, 0, 0, 0, 0};
  Cfg bestcfg{-1, -1, -1, -1, -1};
  double best_bulk = 0.0;
  std::vector<Result> rowres;

  for (const Cfg& c : cfgs) {
    // warmup
    for (int i = 0; i < 8; ++i) {
      if (c.sp > 1) HIP_CHECK(hipMemsetAsync(dyacc, 0, (size_t)M * N * 4, 0));
      dispatch_dt(dtype, c.kern, M, c.th, c.ro, c.mm, args, c.sp);
    }
    {
      hipError_t le = hipGetLastError();
      if (le != hipSuccess) {
        printf("  %-5s %3d %4d %5d %3d %3d  LAUNCH FAILED: %s\n", dtype.c_str(),
               c.th, c.ro, c.sp, c.mm, c.kern, hipGetErrorString(le));
        HIP_CHECK(hipDeviceSynchronize());
        continue;
      }
    }
    HIP_CHECK(hipDeviceSynchronize());

  std::vector<double> rms;
    double bulk_ms = 0.0;
    for (int rd = 0; rd < rounds; ++rd) {
      auto fn = [&]() {
        if (c.sp > 1) HIP_CHECK(hipMemsetAsync(dyacc, 0, (size_t)M * N * 4, 0));
        for (int b = 0; b < burst; ++b)
          dispatch_dt(dtype, c.kern, M, c.th, c.ro, c.mm, args, c.sp);
      };
      Stats pr = time_iters(fn, iters, pool);
      rms.push_back(pr.p50);
      bulk_ms = pr.mean;
      if (rounds > 1)
        printf("#   round %d: p10=%.4f p50=%.4f p90=%.4f mean=%.4f wall=%.4f\n",
               rd, pr.p10, pr.p50, pr.p90, pr.mean, pr.wall);
      if (gpu_pause_ms > 0) {
        hipDeviceSynchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(gpu_pause_ms));
      }
    }
    double ms = *std::min_element(rms.begin(), rms.end()) / burst;
    double spread = 0.0;
    if (rounds > 1) {
      double mx = *std::max_element(rms.begin(), rms.end());
      spread = (mx - ms) / ms * 100.0;
    }
    if (rounds > 1) {
      printf("#   rounds:");
      for (double v : rms) printf(" %.4f", v);
      printf("\n");
    }

    // correctness
    HIP_CHECK(hipMemcpy(hy.data(), dy, ybytes, hipMemcpyDeviceToHost));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    if (dtype == "fp16") {
      const __half* p = (const __half*)hy.data();
      for (size_t i = 0; i < (size_t)M * N; ++i) {
        double v = (double)__half2float(p[i]);
        double d = fabs(v - ref[i]);
        max_abs = std::max(max_abs, d);
        num += d * d; den += ref[i] * ref[i];
      }
    } else if (dtype == "bf16") {
      const bf16_t* p = (const bf16_t*)hy.data();
      for (size_t i = 0; i < (size_t)M * N; ++i) {
        double v = (double)Tr<bf16_t>::tof(p[i]);
        double d = fabs(v - ref[i]);
        max_abs = std::max(max_abs, d);
        num += d * d; den += ref[i] * ref[i];
      }
    } else {
      const float* p = (const float*)hy.data();
      for (size_t i = 0; i < (size_t)M * N; ++i) {
        double v = (double)p[i];
        double d = fabs(v - ref[i]);
        max_abs = std::max(max_abs, d);
        num += d * d; den += ref[i] * ref[i];
      }
    }
    double rel_fro = sqrt(num / den);

    double gbs = traffic_gb / (ms / 1000.0);
    double pct = gbs / PEAK_GBS * 100.0;
    printf("  %-5s %3d %4d %5d %3d %3d %4d %9.4f %8.1f %6.1f%% %10.3e %10.3e",
           dtype.c_str(), c.th, c.ro, c.sp, c.mm, c.kern, M, ms, gbs, pct,
           max_abs, rel_fro);
    if (rounds > 1) printf("  spread=%.2f%%", spread);
    printf("  bulk=%.4f", bulk_ms);
    printf("\n");
    fflush(stdout);

    Result r{ms, gbs, pct, max_abs, rel_fro};
    rowres.push_back(r);
    if (ms < best.ms) { best = r; bestcfg = c; best_bulk = bulk_ms; }
  }

  printf("# BEST dtype=%s M=%d N=%d K=%d kern=%d th=%d rows=%d split=%d mm=%d ms=%.4f bulk=%.4f GB/s=%.1f (%.1f%%) max_abs=%.3e rel_fro=%.3e\n",
         dtype.c_str(), M, N, K, bestcfg.kern, bestcfg.th, bestcfg.ro,
         bestcfg.sp, bestcfg.mm, best.ms, best_bulk, best.gbs, best.pct,
         best.max_abs, best.rel_fro);

  for (auto e : pool) hipEventDestroy(e);
  hipFree(dw); hipFree(dx); hipFree(dy); hipFree(dyacc);
  return 0;
}
