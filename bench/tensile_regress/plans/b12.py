"""Block 12: try to reproduce the documented full-suite abort.

GPU_PROTOCOL says the full suite dies on CONV_2D with hipErrorInvalidKernelFile.  Run
family by family nothing aborts, so run MUL_MAT followed by CONV_2D in one process (the
order the full suite uses) in both worlds: that is the cheapest faithful reproduction, and
it answers whether the pack changes the abort.
"""
BLOCK = "b12"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

JOBS = [
    dict(label="b12_mulmat_conv2d_fallback",
         argv=[TBO, "test", "-o", "MUL_MAT,CONV_2D"],
         env=dict(LAYER), timeout=300,
         note="MUL_MAT then CONV_2D in one process, fallback pack: reproduce the full-suite abort?"),
    dict(label="b12_mulmat_conv2d_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT,CONV_2D"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=300,
         note="same, tuned pack"),
]
