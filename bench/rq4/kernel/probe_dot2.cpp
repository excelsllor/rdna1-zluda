#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
__global__ void k(const __half2* a, const __half2* b, float* o){
  float acc = 0.f;
  acc = __builtin_amdgcn_fdot2(a[threadIdx.x], b[threadIdx.x], acc, false);
  o[threadIdx.x] = acc;
}
int main(){ return 0; }
