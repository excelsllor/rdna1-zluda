# win1.ps1 -- window 1: (a) the dequant kernel itself, (b) in-situ dequant share on Q4_K,
# (c) in-situ old-vs-fast dequant, (d) is the plateau movable by the GEMM compute type.
# Order is by value: if the window is cut short, the earlier blocks are already done.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$BENCH = "D:\Ai_Progs\llama.cpp\build-dequant\bin\llama-bench.exe"
$M = "F:\models_llm\tmp_q\gemma-2b-pure-Q4_K.gguf"
$HBLAS = "GGML_CUDA_MMQ_TYPE_OVERRIDE=q4_K=cublas"
$QG = "py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 75 --wait-timeout 300"

"######## A. dequant kernel microbench (2 M super-blocks, ns/super-block) ########"
$NB = 2000000
foreach ($w in 4,1,2) {
  "== WPB=$w =="
  $env:DEQUANT_WPB = "$w"
  foreach ($t in "q2k","q3k","q4k","q5k","q6k") { .\dequant_bench.exe bench $t $NB 50 | Out-String }
}

"######## B. in-situ: dequant present vs skipped (hipBLAS route, Q4_K) ########"
Invoke-Expression "$QG --base-tag nodequant --cand-tag dequant --base-env `"$HBLAS;GGML_CUDA_DEQUANT_QK=skip`" --cand-env `"$HBLAS;GGML_CUDA_DEQUANT_FAST=0`" -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1"
Out-String

"######## C. in-situ: old vs fast dequant kernel (hipBLAS route, Q4_K) ########"
Invoke-Expression "$QG --base-tag old --cand-tag fast --base-env `"$HBLAS;GGML_CUDA_DEQUANT_FAST=0`" --cand-env `"$HBLAS;GGML_CUDA_DEQUANT_FAST=1`" -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1"
Out-String

"######## D. is the GEMM the plateau? F16 vs F32 compute type (hipBLAS route, no dequant change) ########"
Invoke-Expression "$QG --base-tag f16 --cand-tag f32 --base-env `"$HBLAS;GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16`" --cand-env `"$HBLAS;GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`" -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1"
Out-String
