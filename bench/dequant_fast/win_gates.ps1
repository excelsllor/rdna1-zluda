# win_gates.ps1 -- window E: regression gates.
#   E1  test-backend-ops test -o MUL_MAT, default dispatch            (expect 2724/2724)
#   E2  test-backend-ops test -o MUL_MAT, every K-quant forced onto the hipBLAS route
#       with the fast dequant kernel                                 (exercises the new code)
#   E3  run_accept.py                                                (expect 110/110)
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$TBO = "D:\Ai_Progs\llama.cpp\build-dequant\bin\test-backend-ops.exe"

"==== E1: MUL_MAT, default dispatch ===="
& $TBO test -o MUL_MAT 2>&1 | Select-String -Pattern "^\s*[0-9]+/[0-9]+|FAIL|passed|not supported" | Select-Object -Last 6 | ForEach-Object { $_.Line }

"==== E2: MUL_MAT, K-quants forced to hipBLAS + fast dequant ===="
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = "q2_k=cublas,q3_k=cublas,q4_k=cublas,q5_k=cublas,q6_k=cublas,q8_0=cublas"
$env:GGML_CUDA_DEQUANT_FAST = "1"
& $TBO test -o MUL_MAT 2>&1 | Select-String -Pattern "^\s*[0-9]+/[0-9]+|FAIL|passed|not supported" | Select-Object -Last 6 | ForEach-Object { $_.Line }

"==== E3: run_accept.py ===="
$env:GGML_CUDA_DEQUANT_FAST = "0"
py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py 2>&1 | Select-Object -Last 12 | ForEach-Object { $_ }
