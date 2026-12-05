#include "dequantize.cuh"
#include "dequantize-fast.cuh"

template<typename dst_t> __global__ void isa_q2_K(const void * vx, dst_t * yy) { dequantize_q2_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void isa_q3_K(const void * vx, dst_t * yy) { dequantize_q3_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void isa_q4_K(const void * vx, dst_t * yy) { dequantize_q4_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void isa_q5_K(const void * vx, dst_t * yy) { dequantize_q5_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }
template<typename dst_t> __global__ void isa_q6_K(const void * vx, dst_t * yy) { dequantize_q6_K(vx, blockIdx.x, yy + blockIdx.x*QK_K, threadIdx.x); }

__global__ void fisa_q2_K(const void * vx, half * yy, long long nb) { long long ib = (long long)blockIdx.x*4 + threadIdx.x/64; if (ib>=nb) return; dq_sb_q2_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63); }
__global__ void fisa_q3_K(const void * vx, half * yy, long long nb) { long long ib = (long long)blockIdx.x*4 + threadIdx.x/64; if (ib>=nb) return; dq_sb_q3_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63); }
__global__ void fisa_q4_K(const void * vx, half * yy, long long nb) { long long ib = (long long)blockIdx.x*4 + threadIdx.x/32; if (ib>=nb) return; dq_sb_q4_K(vx, ib, yy + ib*QK_K, threadIdx.x & 31); }
__global__ void fisa_q5_K(const void * vx, half * yy, long long nb) { long long ib = (long long)blockIdx.x*4 + threadIdx.x/64; if (ib>=nb) return; dq_sb_q5_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63); }
__global__ void fisa_q6_K(const void * vx, half * yy, long long nb) { long long ib = (long long)blockIdx.x*4 + threadIdx.x/64; if (ib>=nb) return; dq_sb_q6_K(vx, ib, yy + ib*QK_K, threadIdx.x & 63); }

void instantiate(const void * vx, half * y) {
    long long nb = 4;
    isa_q2_K<<<1,64>>>(vx, y); isa_q3_K<<<1,64>>>(vx, y); isa_q4_K<<<1,32>>>(vx, y);
    isa_q5_K<<<1,64>>>(vx, y); isa_q6_K<<<1,64>>>(vx, y);
    fisa_q2_K<<<1,256>>>(vx, y, nb); fisa_q3_K<<<1,256>>>(vx, y, nb); fisa_q4_K<<<1,128>>>(vx, y, nb);
    fisa_q5_K<<<1,256>>>(vx, y, nb); fisa_q6_K<<<1,256>>>(vx, y, nb);
}
