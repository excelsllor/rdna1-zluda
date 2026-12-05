# win_corr2.ps1 -- window: test-backend-ops MUL_MAT, default dispatch and with every K-quant
# forced onto the hipBLAS route with the fast dequant kernel.  Pass/fail only.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$TBO = "D:\Ai_Progs\llama.cpp\build-dequant\bin\test-backend-ops.exe"

"######## D1: MUL_MAT, default dispatch (expect 2724/2724) ########"
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = ""
$env:GGML_CUDA_DEQUANT_FAST = "0"
& $TBO test -o MUL_MAT 2>&1 | Select-String -Pattern "tests passed|FAILED|failed" | Select-Object -Last 4 | ForEach-Object { $_.Line }

"######## D2: MUL_MAT, K-quants forced to hipBLAS + fast dequant ########"
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = "q2_k=cublas,q3_k=cublas,q4_k=cublas,q5_k=cublas,q6_k=cublas,q8_0=cublas"
$env:GGML_CUDA_DEQUANT_FAST = "1"
& $TBO test -o MUL_MAT 2>&1 | Select-String -Pattern "tests passed|FAILED|failed" | Select-Object -Last 4 | ForEach-Object { $_.Line }
