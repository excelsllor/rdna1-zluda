"""Block 14: is the PPL delta caused by the pack or by the route?

Two controls, both with the tuned pack still pointed at by the variable:
  * force every K-quant back onto MMQ (runtime override): the pack then cannot be reached,
    so PPL must equal the fallback run bit for bit.  If it does, the pack kernel itself is
    numerically inert and the +0.043 PPL is a route artefact.
  * switch the hipBLAS route to fp32 accumulation (GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32):
    a third, also-valid route, to show the size of a route-induced PPL shift.
"""
BLOCK = "b14"

TUNED = r"F:\rocm\tensile-tuned"
MODEL = r"F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
PPLTXT = r"D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt"
PPL = r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-perplexity.exe"
MMQ_ALL = "Q2_K=mmq,Q3_K=mmq,Q4_K=mmq,Q5_K=mmq,Q6_K=mmq,Q8_0=mmq"


def ppl(label, env, note):
    return dict(label=label,
                argv=[PPL, "-m", MODEL, "-f", PPLTXT, "-b", "512", "--chunks", "16",
                      "-ngl", "99"],
                env=env, timeout=180, note=note)


JOBS = [
    ppl("b14_ppl_tuned_forcemmq", {"ROCBLAS_TENSILE_LIBPATH": TUNED,
                                   "GGML_CUDA_MMQ_TYPE_OVERRIDE": MMQ_ALL,
                                   "ROCBLAS_LAYER": "1"},
        "tuned pack present but K-quants forced back to MMQ: expect PPL == 8.3105, 0 gemm calls"),
    ppl("b14_ppl_tuned_f32acc", {"ROCBLAS_TENSILE_LIBPATH": TUNED,
                                 "GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32",
                                 "ROCBLAS_LAYER": "1"},
        "tuned pack, hipBLAS route with fp32 accumulation: third valid route"),
    ppl("b14_ppl_fallback_f32acc", {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32",
                                    "ROCBLAS_LAYER": "1"},
        "control: compute type set but no env var, still MMQ -> expect 8.3105"),
]
