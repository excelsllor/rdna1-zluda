"""Block 5: conv families in both worlds.  CONV_2D is the heavy non-GEMM rocBLAS user and
the family that historically aborts the full suite with hipErrorInvalidKernelFile; the point
of this block is to find out whether the tuned pack changes that abort.
"""
BLOCK = "b5"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

JOBS = [
    dict(label="b5_conv2d_fallback",
         argv=[TBO, "test", "-o", "CONV_2D", "-j", "2"],
         env=dict(LAYER), timeout=180,
         note="the family that kills the full suite (hipErrorInvalidKernelFile), fallback pack"),
    dict(label="b5_conv2d_tuned",
         argv=[TBO, "test", "-o", "CONV_2D", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=180,
         note="same, tuned pack"),
    dict(label="b5_conv2d_dw_fallback",
         argv=[TBO, "test", "-o", "CONV_2D_DW", "-j", "2"],
         env=dict(LAYER), timeout=180, note="depthwise conv (CONV_1D_DW does not exist in this build)"),
    dict(label="b5_conv2d_dw_tuned",
         argv=[TBO, "test", "-o", "CONV_2D_DW", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=180, note="depthwise conv, tuned pack"),
    dict(label="b5_conv3d_fallback",
         argv=[TBO, "test", "-o", "CONV_3D", "-j", "2"],
         env=dict(LAYER), timeout=180, note="conv3d (im2col + GEMM), fallback pack"),
    dict(label="b5_conv3d_tuned",
         argv=[TBO, "test", "-o", "CONV_3D", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=180, note="conv3d, tuned pack"),
    dict(label="b5_convT1d_fallback",
         argv=[TBO, "test", "-o", "CONV_TRANSPOSE_1D", "-j", "2"],
         env=dict(LAYER), timeout=180, note="transposed conv1d, fallback pack"),
    dict(label="b5_convT1d_tuned",
         argv=[TBO, "test", "-o", "CONV_TRANSPOSE_1D", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=180, note="transposed conv1d, tuned pack"),
    dict(label="b5_convT2d_fallback",
         argv=[TBO, "test", "-o", "CONV_TRANSPOSE_2D", "-j", "2"],
         env=dict(LAYER), timeout=180, note="transposed conv2d, fallback pack"),
    dict(label="b5_convT2d_tuned",
         argv=[TBO, "test", "-o", "CONV_TRANSPOSE_2D", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=180, note="transposed conv2d, tuned pack"),
]
