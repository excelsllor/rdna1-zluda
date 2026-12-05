"""Block 11: the real-model block.

  * llama-perplexity, gemma-2b Q4_K_M, -b 512 --chunks 16, fallback -> tuned -> fallback
    (third run = rollback proof).  ROCBLAS_LAYER=1 on the first two so the route change is
    visible as a call count, and on the third too so the rollback is like-for-like.
  * llama-bench pp512, fallback -> tuned -> fallback: the end-to-end number the change is
    sold on, and the rollback of that number.
  * one greedy 64-token llama-completion per world: text sanity.
"""
BLOCK = "b11"

TUNED = r"F:\rocm\tensile-tuned"
MODEL = r"F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
PPLTXT = r"D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt"
PPL = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-perplexity.exe"
BENCH = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe"
COMP = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-completion.exe"
PROMPT = "The three primary colors are"
LAYER = {"ROCBLAS_LAYER": "1"}


def ppl(label, env, note):
    return dict(label=label,
                argv=[PPL, "-m", MODEL, "-f", PPLTXT, "-b", "512", "--chunks", "16",
                      "-c", "2048", "-ngl", "99"],
                env=env, timeout=300, note=note)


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
    ppl("b11_ppl_fallback", dict(LAYER), "PPL, fallback pack"),
    ppl("b11_ppl_tuned", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "PPL, tuned pack (K-quants > batch 128 -> hipBLAS)"),
    ppl("b11_ppl_fallback_again", dict(LAYER),
        "rollback: variable unset, must reproduce b11_ppl_fallback"),
    bench("b11_bench_pp512_fallback", {}, "pp512 fallback (MMQ route)"),
    bench("b11_bench_pp512_tuned", {"ROCBLAS_TENSILE_LIBPATH": TUNED},
          "pp512 tuned (shipped policy route)"),
    bench("b11_bench_pp512_fallback_again", {},
          "rollback: pp512 must return to the first number"),
    comp("b11_gen_fallback", {}, "greedy 64 tokens, fallback"),
    comp("b11_gen_tuned", {"ROCBLAS_TENSILE_LIBPATH": TUNED}, "greedy 64 tokens, tuned"),
]
