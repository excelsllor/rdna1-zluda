#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void dot2_probe(const float * a, const float * b, float * out) {
    uint32_t x = ((const uint32_t *) a)[threadIdx.x];
    uint32_t y = ((const uint32_t *) b)[threadIdx.x];
    float acc = out[threadIdx.x];
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(x), "v"(y));
    out[threadIdx.x] = acc;
}

__global__ void dot2acc_probe(const uint32_t * a, const uint32_t * b, float * out) {
    uint32_t x = a[threadIdx.x];
    uint32_t y = b[threadIdx.x];
    float acc = out[threadIdx.x];
    // f16x2 * f16x2 + f32 accumulate, both halves, one instruction
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(x), "v"(y));
    out[threadIdx.x] = acc;
}

int main() { return 0; }
