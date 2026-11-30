#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
// probe: several formulations of the RQ4 unpack+dot, dumped as gfx1010 asm
__global__ void k_mix(const uint4* q, const __half2* x, float* out){
  uint4 w = q[threadIdx.x];
  float acc = 0.f;
#pragma unroll
  for (int d=0; d<4; ++d){
    unsigned word = (&w.x)[d];
#pragma unroll
    for (int t=0; t<4; ++t){
      unsigned v = ((word >> (4*t)) & 0x000F000Fu) | 0x64006400u;
      __half2 q2 = *reinterpret_cast<__half2*>(&v);
      q2 = __hsub2(q2, __float2half2_rn(1024.f));
      __half2 x2 = x[threadIdx.x*16 + d*4 + t];
      acc = fmaf(__low2float(q2), __low2float(x2), acc);
      acc = fmaf(__high2float(q2), __high2float(x2), acc);
    }
  }
  out[threadIdx.x] = acc;
}
__global__ void k_v2(const uint4* q, const __half2* x, float* out){
  uint4 w = q[threadIdx.x];
  float acc = 0.f;
#pragma unroll
  for (int d=0; d<4; ++d){
    unsigned word = (&w.x)[d];
#pragma unroll
    for (int t=0; t<4; ++t){
      unsigned sh = (t==0||t==1) ? 0u : 8u;
      unsigned mask = (t==1||t==3) ? 0x00F000F0u : 0x000F000Fu;
      unsigned v = ((word >> sh) & mask) | 0x64006400u;
      __half2 q2 = *reinterpret_cast<__half2*>(&v);
      q2 = __hsub2(q2, __float2half2_rn(1024.f));
      __half2 x2 = x[threadIdx.x*16 + d*4 + t];
      acc = fmaf(__low2float(q2), __low2float(x2), acc);
      acc = fmaf(__high2float(q2), __high2float(x2), acc);
    }
  }
  out[threadIdx.x] = acc;
}
int main(){ return 0; }
