"""Block 7: the end-to-end numbers that justify the change (llama-bench pp512,
fallback -> tuned -> fallback) and one greedy 64-token generation per world.

llama-bench is measured with no ROCBLAS_LAYER (timing); the completion runs also carry no
trace, so the text is the only thing being compared.
"""
BLOCK = "b7"

TUNED = r"F:\rocm\tensile-tuned"
MODEL = r"F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
BENCH = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe"
COMP = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-completion.exe"
PROMPT = "The three primary colors are"

def bench(label, env, note):
    return dict(label=label,
                argv=[BENCH, "-m", MODEL, "-ngl", "99", "-p", "512", "-n", "0", "-r", "3"],
                env=env, timeout=240, note=note)

def comp(label, env, note):
    return dict(label=label,
                argv=[COMP, "-m", MODEL, "-ngl", "99", "-p", PROMPT, "-n", "64",
                      "--temp", "0", "-s", "1234", "--no-display-prompt", "-st", "-c", "512"],
                env=env, timeout=240, note=note)

JOBS = [
    bench("b7_bench_pp512_fallback", {}, "pp512, pure Q4_K, fallback pack (MMQ route)"),
    bench("b7_bench_pp512_tuned", {"ROCBLAS_TENSILE_LIBPATH": TUNED},
          "pp512 with the shipped policy: K-quants > batch 128 -> hipBLAS, tuned pack"),
    bench("b7_bench_pp512_fallback_again", {},
          "rollback: variable unset, pp512 must return to the first number"),
    comp("b7_gen_fallback", {}, "greedy 64 tokens, fallback pack (prompt < 128 -> MMQ)"),
    comp("b7_gen_tuned", {"ROCBLAS_TENSILE_LIBPATH": TUNED}, "greedy 64 tokens, tuned pack"),
]
