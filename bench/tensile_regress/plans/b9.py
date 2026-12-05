"""Block 9: MUL_MAT_ID tuned (pairs with b8), plus a focused route probe:
the same q4_K/q8_0 MUL_MAT cases with and without the variable, with the rocBLAS trace on.
The probe is expected to show 0 gemm calls in the fallback world and >0 in the tuned world
for the few cases above batch 128 that the shipped policy re-routes.
"""
BLOCK = "b9"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

JOBS = [
    dict(label="b9_mulmatid_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT_ID", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=440,
         note="full Mixture-of-experts MUL_MAT_ID, tuned pack"),
    dict(label="b9_routeprobe_fallback",
         argv=[TBO, "test", "-o", "MUL_MAT", "-p", "type_a=(q4_K|q8_0),", "-j", "2"],
         env=dict(LAYER), timeout=90,
         note="q4_K/q8_0 MUL_MAT subset, fallback: expect 0 gemm calls (MMQ route)"),
    dict(label="b9_routeprobe_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT", "-p", "type_a=(q4_K|q8_0),", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=90,
         note="same subset, tuned: expect gemm calls for the batch>128 cases"),
]
