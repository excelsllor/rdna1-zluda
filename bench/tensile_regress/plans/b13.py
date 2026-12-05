"""Block 13: fix-up + abort reproduction.

b11's perplexity runs did not evaluate anything: with -c 2048 the tool demands >= 2*ctx
tokens and ppl_text.txt only tokenizes to 2369. Re-run with the context the task implies
(-c 512, the default), which needs 1024 tokens and gets 4 chunks out of 2369.

Also: a longer greedy generation (the first prompt hit EOS after 17 tokens) and the
MUL_MAT+CONV_2D abort reproduction in both worlds.
"""
BLOCK = "b13"

TUNED = r"F:\rocm\tensile-tuned"
MODEL = r"F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
PPLTXT = r"D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt"
PPL = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-perplexity.exe"
COMP = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-completion.exe"
TBO = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\test-backend-ops.exe"
PROMPT = "Once upon a time, in a small village by the sea,"
LAYER = {"ROCBLAS_LAYER": "1"}


def ppl(label, env, note):
    return dict(label=label,
                argv=[PPL, "-m", MODEL, "-f", PPLTXT, "-b", "512", "--chunks", "16",
                      "-ngl", "99"],
                env=env, timeout=180, note=note)


def comp(label, env, note):
    return dict(label=label,
                argv=[COMP, "-m", MODEL, "-ngl", "99", "-p", PROMPT, "-n", "64",
                      "--temp", "0", "-s", "1234", "--no-display-prompt", "-st", "-c", "512"],
                env=env, timeout=180, note=note)


JOBS = [
    ppl("b13_ppl_fallback", dict(LAYER), "PPL, fallback pack, -b 512 (ctx 512 default)"),
    ppl("b13_ppl_tuned", {**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED},
        "PPL, tuned pack (K-quants > batch 128 -> hipBLAS)"),
    ppl("b13_ppl_fallback_again", dict(LAYER),
        "rollback: variable unset, must reproduce b13_ppl_fallback exactly"),
    comp("b13_gen_fallback", {}, "greedy 64 tokens, fallback pack"),
    comp("b13_gen_tuned", {"ROCBLAS_TENSILE_LIBPATH": TUNED}, "greedy 64 tokens, tuned pack"),
    dict(label="b13_mulmat_conv2d_fallback",
         argv=[TBO, "test", "-o", "MUL_MAT,CONV_2D"],
         env=dict(LAYER), timeout=300,
         note="MUL_MAT then CONV_2D in one process: does the documented abort reproduce?"),
    dict(label="b13_mulmat_conv2d_tuned",
         argv=[TBO, "test", "-o", "MUL_MAT,CONV_2D"],
         env={**LAYER, "ROCBLAS_TENSILE_LIBPATH": TUNED}, timeout=300,
         note="same, tuned pack"),
]
