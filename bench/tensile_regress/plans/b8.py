"""Block 8: MUL_MAT_ID (fallback) on its own, because it is ~0.2 s/test and 1288 cases;
plus the small families that fit in the remaining budget.
"""
BLOCK = "b8"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

JOBS = [
    dict(label="b8_mulmatid_fallback",
         argv=[TBO, "test", "-o", "MUL_MAT_ID", "-j", "2"],
         env=dict(LAYER), timeout=420,
         note="full Mixture-of-experts MUL_MAT_ID, fallback pack"),
    dict(label="b8_outprod_tuned",
         argv=[TBO, "test", "-o", "OUT_PROD", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=120,
         note="OUT_PROD tuned (fallback already measured in b1, 71/71)"),
    dict(label="b8_add_fallback",
         argv=[TBO, "test", "-o", "ADD", "-j", "2"],
         env=dict(LAYER), timeout=120, note="elementwise add: control"),
    dict(label="b8_add_tuned",
         argv=[TBO, "test", "-o", "ADD", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=120,
         note="elementwise add: control, tuned pack"),
    dict(label="b8_mul_fallback",
         argv=[TBO, "test", "-o", "MUL", "-j", "2"],
         env=dict(LAYER), timeout=120, note="elementwise mul: control"),
    dict(label="b8_mul_tuned",
         argv=[TBO, "test", "-o", "MUL", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=120,
         note="elementwise mul: control, tuned pack"),
    dict(label="b8_tnum_fallback",
         argv=["py", "-3.11", r"D:\Ai_Progs\Zluda\bench\tensile_gfx1010\t_num.py", "stock", "default"],
         env={}, timeout=120, note="rocBLAS-level numerics, fallback pack"),
    dict(label="b8_tnum_tuned",
         argv=["py", "-3.11", r"D:\Ai_Progs\Zluda\bench\tensile_gfx1010\t_num.py", "stock", TUNED],
         env={}, timeout=120, note="rocBLAS-level numerics, tuned pack"),
]
