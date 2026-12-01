// probe_minw.cu - throw-away occupancy probe: the same MMV kernel with several
// __launch_bounds__ second arguments, to see what ptxas does with the gfx1010
// "waves per SIMD" hints on sm_86.  Built with the same flags as probe.cu.
#define Q4KT_STANDALONE
#define Q4KT_STATIC

#include "mmvq-q4kt-cuda.cu"

#define INST(T_, R_, NW_, W_)                                                       \
    template __global__ void mul_mat_vec_q4kt_multi_kernel<T_, R_, NW_, W_>(         \
            const uint4 *, const uint4 *, const float *, float *, float *,           \
            int, int, int64_t, int64_t, int, int, int, int);

INST(2, 1, 4, 1)
INST(2, 1, 4, 8)
INST(2, 1, 4, 12)
INST(2, 1, 4, 16)
INST(4, 1, 4, 6)
INST(4, 1, 4, 8)
INST(4, 1, 4, 12)
INST(8, 1, 4, 4)
INST(8, 1, 4, 6)
INST(8, 1, 4, 8)
