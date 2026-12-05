"""Block 1: prove rocBLAS is reached, then MUL_MAT fallback vs tuned, plus the
rocBLAS-level numeric probe in both worlds.
"""
BLOCK = "b1"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"

JOBS = [
    dict(label="b1_probe_outprod_roclayer",
         argv=[TBO, "test", "-o", "OUT_PROD"],
         env={"ROCBLAS_LAYER": "1"},
         timeout=150,
         note="ROCBLAS_LAYER=1 trace of OUT_PROD: does a cublas-using op log rocblas_gemm_ex?"),
    dict(label="b1_mulmat_fallback",
         argv=[TBO, "test", "-o", "MUL_MAT"],
         env={},
         timeout=420,
         note="full MUL_MAT, default PATH, no ROCBLAS_TENSILE_LIBPATH"),
    dict(label="b1_mulmat_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT"],
         env={"ROCBLAS_TENSILE_LIBPATH": TUNED},
         timeout=420,
         note="full MUL_MAT with the tuned gfx1010 Tensile pack"),
    dict(label="b1_tnum_fallback",
         argv=["py", "-3.11", r"D:\Ai_Progs\Zluda\bench\tensile_gfx1010\t_num.py", "stock", "default"],
         env={},
         timeout=120,
         note="rocBLAS-level numerics, fallback pack"),
    dict(label="b1_tnum_tuned",
         argv=["py", "-3.11", r"D:\Ai_Progs\Zluda\bench\tensile_gfx1010\t_num.py", "stock", TUNED],
         env={},
         timeout=120,
         note="rocBLAS-level numerics, tuned pack"),
]
