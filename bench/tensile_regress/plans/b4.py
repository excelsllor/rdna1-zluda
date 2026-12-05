"""Block 4: FLASH_ATTN_EXT in both worlds (named in the task as a rocBLAS-capable family;
the trace proves yes/no), with ROCBLAS_LAYER=1 so the answer is measured, not assumed.
"""
BLOCK = "b4"

TUNED = r"F:\rocm\tensile-tuned"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

JOBS = [
    dict(label="b4_flashattn_fallback",
         argv=[TBO, "test", "-o", "FLASH_ATTN_EXT", "-j", "2"],
         env=dict(LAYER), timeout=420,
         note="flash attention family, fallback pack"),
    dict(label="b4_flashattn_tuned",
         argv=[TBO, "test", "-o", "FLASH_ATTN_EXT", "-j", "2"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=420,
         note="flash attention family, tuned pack"),
]
