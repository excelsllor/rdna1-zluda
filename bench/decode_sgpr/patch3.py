import re

path = r"D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq-q4kt.cu"
src = open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")

old = """    mul_mat_vec_q4kt_kernel<Q4KT_NWARPS><<<grid, block, 0, stream>>>(
            (const uint4 *) qsT, (const uint4 *) metaT,
            (const block_q8_1 *) src1_q8_1.get(), (float *) dst->data,
            ks > 1 ? partials.get() : nullptr,
            (int) nrows, (int) nkb, y_stride, dst_stride, kb_per_split, ks);
"""
new = """    // GGML_Q4KT_PF / GGML_Q4KT_YST select the GEMV schedule (see the comment on
    // mul_mat_vec_q4kt_kernel).  The default 0/0 instantiates the shipped body.
    static int pf  = -1;
    static int yst = -1;
    if (pf < 0) {
        pf  = q4kt_env_int("GGML_Q4KT_PF",  0) ? 1 : 0;
        yst = q4kt_env_int("GGML_Q4KT_YST", 0) ? 1 : 0;
    }
#define Q4KT_LAUNCH_GEMV(PFV, YSTV)                                                \\
    mul_mat_vec_q4kt_kernel<Q4KT_NWARPS, PFV, YSTV><<<grid, block, 0, stream>>>(    \\
            (const uint4 *) qsT, (const uint4 *) metaT,                            \\
            (const block_q8_1 *) src1_q8_1.get(), (float *) dst->data,             \\
            ks > 1 ? partials.get() : nullptr,                                     \\
            (int) nrows, (int) nkb, y_stride, dst_stride, kb_per_split, ks)
    switch (pf*2 + yst) {
        case 1:  Q4KT_LAUNCH_GEMV(0, 1); break;
        case 2:  Q4KT_LAUNCH_GEMV(1, 0); break;
        case 3:  Q4KT_LAUNCH_GEMV(1, 1); break;
        default: Q4KT_LAUNCH_GEMV(0, 0); break;
    }
#undef Q4KT_LAUNCH_GEMV
"""
assert old in src
src = src.replace(old, new, 1)
open(path, "w", encoding="utf-8", newline="\r\n").write(src)
print("launcher patched")
