"""Block 3: MUL_MAT tuned (pairs with b2), MUL_MAT_ID, OUT_PROD, ADD, MUL, and the
rocBLAS-level numeric probe in both worlds.

ROCBLAS_LAYER=1 is on for everything except MUL_MAT (whose b2 log has it off, to keep the
fallback/tuned MUL_MAT logs directly comparable): the trace lines prove which families
actually call rocBLAS, instead of assuming it.
"""
BLOCK = "b3"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

JOBS = [
    dict(label="b3_mulmat_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT", "-j", "2"],
         env={"ROCBLAS_TENSILE_LIBPATH": TUNED},
         timeout=240,
         note="canonical 2724-case MUL_MAT, tuned pack, 2 workers (pairs with b2)"),
    dict(label="b3_mulmatid_fallback",
         argv=[TBO, "test", "-o", "MUL_MAT_ID", "-j", "2"],
         env=dict(LAYER), timeout=240,
         note="Mixture-of-experts path, fallback pack"),
    dict(label="b3_mulmatid_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT_ID", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=240,
         note="Mixture-of-experts path, tuned pack"),
    dict(label="b3_outprod_fallback",
         argv=[TBO, "test", "-o", "OUT_PROD", "-j", "2"],
         env=dict(LAYER), timeout=120, note="outer product -> rocBLAS gemm/batched gemm"),
    dict(label="b3_outprod_tuned",
         argv=[TBO, "test", "-o", "OUT_PROD", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=120,
         note="outer product, tuned pack"),
    dict(label="b3_add_fallback",
         argv=[TBO, "test", "-o", "ADD", "-j", "2"],
         env=dict(LAYER), timeout=120, note="elementwise add: control, no BLAS expected"),
    dict(label="b3_add_tuned",
         argv=[TBO, "test", "-o", "ADD", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=120,
         note="elementwise add, tuned pack"),
    dict(label="b3_mul_fallback",
         argv=[TBO, "test", "-o", "MUL", "-j", "2"],
         env=dict(LAYER), timeout=120, note="elementwise mul: control, no BLAS expected"),
    dict(label="b3_mul_tuned",
         argv=[TBO, "test", "-o", "MUL", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=120,
         note="elementwise mul, tuned pack"),
    dict(label="b3_tnum_fallback",
         argv=["py", "-3.11", r"D:\Ai_Progs\Zluda\bench\tensile_gfx1010\t_num.py", "stock", "default"],
         env={}, timeout=120, note="rocBLAS-level numerics (ones->K, random vs f64), fallback pack"),
    dict(label="b3_tnum_tuned",
         argv=["py", "-3.11", r"D:\Ai_Progs\Zluda\bench\tensile_gfx1010\t_num.py", "stock", TUNED],
         env={}, timeout=120, note="rocBLAS-level numerics, tuned pack"),
]
