"""Block 2: full MUL_MAT, fallback pack, with two test workers to fit the 12-min lease.
"""
BLOCK = "b2"

TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"

JOBS = [
    dict(label="b2_add_j2_sanity",
         argv=[TBO, "test", "-o", "ADD", "-j", "2"],
         env={},
         timeout=120,
         note="-j 2 works at all on this build/ROCm"),
    dict(label="b2_mulmat_fallback_j2",
         argv=[TBO, "test", "-o", "MUL_MAT", "-j", "2"],
         env={},
         timeout=560,
         note="canonical 2724-case MUL_MAT, fallback pack, 2 workers"),
]
