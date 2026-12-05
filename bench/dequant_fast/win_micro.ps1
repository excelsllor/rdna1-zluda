# win_micro.ps1 -- the dequant kernel itself: tree kernel vs bit-exact fast vs the
# AWQ/exllamav2 fp16-domain variant, plus the launch geometry.  Pure VRAM work: no host
# dispatch in the timed region, and every run prints a store-only reference so the window
# can be validated afterwards (425 GB/s = the card's 448 GB/s rated peak).
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast

"######## Q4_K: reference vs bit-exact fast vs AWQ/exl2 fp16-domain, 3 geometries ########"
foreach ($w in 4,2,1) {
  "== WPB=$w =="
  $env:DEQUANT_WPB = "$w"
  .\dequant_bench2.exe 2000000 40 | Out-String
}

"######## all five K-quants, bit-exact fast vs reference ########"
$NB = 2000000
foreach ($w in 4,1) {
  "== WPB=$w =="
  $env:DEQUANT_WPB = "$w"
  foreach ($t in "q2k","q3k","q4k","q5k","q6k") { .\dequant_bench.exe bench $t $NB 50 | Out-String }
}
