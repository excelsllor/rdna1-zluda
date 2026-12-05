# win_corr3.ps1 -- C6: GEMM cost (handle pinned to the timed stream).
# C7: prove that forcing K-quants onto the hipBLAS route aborts in the *non-contiguous*
#     dequant getter even with the upstream kernels (i.e. the abort is pre-existing, not ours).
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$TBO = "D:\Ai_Progs\llama.cpp\build-dequant\bin\test-backend-ops.exe"

"######## C6: rocBLAS fp16 GEMM cost of one gemma-2b prefill ########"
.\bench_gemm.exe 512 10 | Out-String
.\bench_gemm.exe 128 20 | Out-String

"######## C7: forced-cublas MUL_MAT with the UPSTREAM dequant kernel (FAST=0) ########"
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = "q2_k=cublas,q3_k=cublas,q4_k=cublas,q5_k=cublas,q6_k=cublas,q8_0=cublas"
$env:GGML_CUDA_DEQUANT_FAST = "0"
& $TBO test -o MUL_MAT 2>&1 | Select-String -Pattern "tests passed|GGML_ASSERT|FAILED" | Select-Object -Last 4 | ForEach-Object { $_.Line }
