# win_gemm.ps1 -- rocBLAS fp16 GEMM cost of one gemma-2b prefill, with the handle pinned to
# the timed stream.  VRAM-bound loop, no host work in the timed region.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
"== n=512 (pp512) =="
.\bench_gemm.exe 512 10 | Out-String
"== n=128 (pp128) =="
.\bench_gemm.exe 128 20 | Out-String
