# win_ratio_b.ps1 -- window: (a) is the fast kernel faster at the *per-op* sizes the model
# actually uses (16k / 131k super-blocks, not 2M)? (b) ratio table for Q5_K and Q6_K.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast

"######## per-op sizes: 2048x2048 Q4_K = 16384 sb, ffn gate 2048x16384 = 131072 sb, lm_head = 2097152 sb ########"
$env:DEQUANT_WPB = "4"
foreach ($n in 16384,131072,2097152) { .\dequant_bench.exe bench q4k $n 200 | Out-String }
$env:DEQUANT_WPB = "1"
foreach ($n in 16384,131072) { .\dequant_bench.exe bench q4k $n 200 | Out-String }

"######## ratio table: Q5_K, Q6_K (MMQ forced vs hipBLAS+fast) ########"
$env:WIN_RATIO_TYPES = "Q5_K,Q6_K"
& "D:\Ai_Progs\Zluda\bench\dequant_fast\win_ratio.ps1"
