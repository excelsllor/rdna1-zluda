"""Block 10: conv families (the heavy non-GEMM rocBLAS users) and FLASH_ATTN_EXT.

Run with -j 1: two workers interleave their printf output and can garble a line, and the
conv question is exactly "which families abort" -- a mangled line would hide that.
"""
BLOCK = "b10"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}


def job(label, op, env, note, timeout=240):
    return dict(label=label, argv=[TBO, "test", "-o", op], env=env, timeout=timeout, note=note)


JOBS = [
    job("b10_conv2d_fallback", "CONV_2D", dict(LAYER),
        "the family that kills the full suite (hipErrorInvalidKernelFile), fallback pack", 120),
    job("b10_conv2d_tuned", "CONV_2D", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "same, tuned pack: does the pack change the abort?", 120),
    job("b10_conv2d_dw_fallback", "CONV_2D_DW", dict(LAYER),
        "depthwise conv, fallback (CONV_1D_DW does not exist in this build)", 120),
    job("b10_conv2d_dw_tuned", "CONV_2D_DW", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "depthwise conv, tuned", 120),
    job("b10_conv3d_fallback", "CONV_3D", dict(LAYER), "conv3d (im2col + GEMM), fallback", 180),
    job("b10_conv3d_tuned", "CONV_3D", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "conv3d, tuned", 180),
    job("b10_convT1d_fallback", "CONV_TRANSPOSE_1D", dict(LAYER), "transposed conv1d, fallback", 120),
    job("b10_convT1d_tuned", "CONV_TRANSPOSE_1D", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "transposed conv1d, tuned", 120),
    job("b10_convT2d_fallback", "CONV_TRANSPOSE_2D", dict(LAYER), "transposed conv2d, fallback", 120),
    job("b10_convT2d_tuned", "CONV_TRANSPOSE_2D", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "transposed conv2d, tuned", 120),
    job("b10_flashattn_fallback", "FLASH_ATTN_EXT", dict(LAYER),
        "flash attention family, fallback pack", 300),
    job("b10_flashattn_tuned", "FLASH_ATTN_EXT", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "flash attention family, tuned pack", 300),
]
