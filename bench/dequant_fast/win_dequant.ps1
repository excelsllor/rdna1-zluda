# win_dequant.ps1 -- window A: the dequant kernel itself, reference vs fast, all five
# K-quants, plus the launch-geometry sweep.  Pure GPU microbench, ~3 min.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast

# 2.506 G elements per prefill = 9,789,440 super-blocks; we benchmark 2 M and report
# ns/super-block so the per-prefill cost is nb_real * ns.
$NB = 2000000
"== WPB=4 (shipped default) =="
$env:DEQUANT_WPB = "4"
foreach ($t in "q2k","q3k","q4k","q5k","q6k") { .\dequant_bench.exe bench $t $NB 50 | Out-String }

"== WPB=1 =="
$env:DEQUANT_WPB = "1"
foreach ($t in "q2k","q3k","q4k","q5k","q6k") { .\dequant_bench.exe bench $t $NB 50 | Out-String }

"== WPB=2 =="
$env:DEQUANT_WPB = "2"
foreach ($t in "q4k","q3k") { .\dequant_bench.exe bench $t $NB 50 | Out-String }
