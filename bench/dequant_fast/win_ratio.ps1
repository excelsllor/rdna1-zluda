# win_ratio.ps1 -- window C: the MMQ vs dequant+hipBLAS ratio table, paired, per type.
# base = the shipped dispatch (MMQ), cand = hipBLAS route with the fast dequant kernel.
param([string[]]$Types = @($env:WIN_RATIO_TYPES -split ","))
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$BENCH = "D:\Ai_Progs\llama.cpp\build-dequant\bin\llama-bench.exe"

foreach ($t in $Types) {
  $M = "F:\models_llm\tmp_q\gemma-2b-pure-$t.gguf"
  $key = $t.ToLower()   # q2_k; the matcher in mmq.cu lowercases both sides
  $envm = "GGML_CUDA_MMQ_TYPE_OVERRIDE=$key=mmq;GGML_CUDA_DEQUANT_FAST=0"
  $envc = "GGML_CUDA_MMQ_TYPE_OVERRIDE=$key=cublas;GGML_CUDA_DEQUANT_FAST=1"
  "==== $t : MMQ forced (base) vs hipBLAS+fast (cand) ===="
  py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 75 `
    --wait-timeout 300 `
    --base-tag mmq --cand-tag hblas_fast `
    --base-env $envm --cand-env $envc `
    -- $BENCH -m $M -ngl 99 -fa 0 -p 512 -n 0 -r 1 2>&1 | Out-String
}
