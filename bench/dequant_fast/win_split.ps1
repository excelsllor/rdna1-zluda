# win_split.ps1 -- the split of the 636 tok/s plateau on Q4_K, in situ, plus the AWQ-variant
# re-run.  All llama-bench blocks are paired through quiet_gate.py.
#   B1  hipBLAS route with vs without the dequant kernel        -> dequant share
#   B2  hipBLAS route with the upstream vs the fast kernel      -> kernel speedup, end to end
#   B3  hipBLAS route F16 vs F32 compute type                   -> is the GEMM itself movable?
#   B4  the AWQ/exllamav2 fp16-domain variant (microbench, VRAM only)
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$BENCH = "D:\Ai_Progs\llama.cpp\build-dequant\bin\llama-bench.exe"
$M = "F:\models_llm\tmp_q\gemma-2b-pure-Q4_K.gguf"
$HBLAS = "GGML_CUDA_MMQ_TYPE_OVERRIDE=q4_K=cublas"
$QG = "py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 75 --wait-timeout 300"

"######## B1: dequant present (cand) vs skipped (base), hipBLAS route ########"
Invoke-Expression "$QG --base-tag nodequant --cand-tag dequant --base-env `"$HBLAS;GGML_CUDA_DEQUANT_QK=skip`" --cand-env `"$HBLAS;GGML_CUDA_DEQUANT_FAST=0`" -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1" | Out-String

"######## B2: upstream kernel (base) vs fast kernel (cand), hipBLAS route ########"
Invoke-Expression "$QG --base-tag old --cand-tag fast --base-env `"$HBLAS;GGML_CUDA_DEQUANT_FAST=0`" --cand-env `"$HBLAS;GGML_CUDA_DEQUANT_FAST=1`" -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1" | Out-String

"######## B3: compute type F16 (base) vs F32 (cand), same route ########"
Invoke-Expression "$QG --base-tag f16 --cand-tag f32 --base-env `"$HBLAS;GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16`" --cand-env `"$HBLAS;GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`" -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1" | Out-String

"######## B4: AWQ/exllamav2 fp16-domain variant vs bit-exact (microbench, VRAM only) ########"
$env:DEQUANT_WPB = "4"
.\dequant_bench2.exe 2000000 40 | Out-String
