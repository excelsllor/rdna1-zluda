#include <hip/hip_runtime.h>

__global__ void dot4_probe(const uint32_t * a, const uint32_t * b, int * out) {
    uint32_t x = a[threadIdx.x];
    uint32_t y = b[threadIdx.x];
    int acc = out[threadIdx.x];
    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(x), "v"(y));
    // unsigned variant: a signed, b unsigned (like __builtin_amdgcn_sudot4)
    asm("v_dot4_u32_u8 %0, %1, %2, %0" : "+v"(acc) : "v"(x), "v"(y));
    out[threadIdx.x] = acc;
}

int main() { return 0; }
