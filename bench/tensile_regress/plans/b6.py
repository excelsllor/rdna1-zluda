"""Block 6: real-model perplexity, fallback -> tuned -> fallback again, with the rocBLAS
trace on so the route difference is visible in the log (0 gemm calls vs thousands).

The third run (fallback again) is the rollback proof: unsetting the variable must
reproduce the first number exactly.
"""
BLOCK = "b6"

TUNED = r"F:\rocm\tensile-tuned"
MODEL = r"F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
PPLTXT = r"D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt"
PPL = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-perplexity.exe"
LAYER = {"ROCBLAS_LAYER": "1"}

def ppl(label, env, note):
    return dict(label=label,
                argv=[PPL, "-m", MODEL, "-f", PPLTXT, "-b", "512", "--chunks", "16",
                      "-c", "2048", "-ngl", "99"],
                env=env, timeout=240, note=note)

JOBS = [
    ppl("b6_ppl_fallback", dict(LAYER), "gemma-2b Q4_K_M, -b 512 --chunks 16, fallback pack"),
    ppl("b6_ppl_tuned", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "same, tuned pack: K-quants above batch 128 now take the hipBLAS route"),
    ppl("b6_ppl_fallback_again", dict(LAYER),
        "rollback: variable unset again, must reproduce b6_ppl_fallback exactly"),
]
