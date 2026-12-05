#include <hip/hip_runtime.h>
__global__ void wave_probe(float * o, int n) {
    int i = threadIdx.x;
    float v = (float) i;
    for (int k = 0; k < 8; ++k) v = v * 1.0001f + (float) k;
    if (i < n) o[i] = v;
}
int main() { return 0; }
