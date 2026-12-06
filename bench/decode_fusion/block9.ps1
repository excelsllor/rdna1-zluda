# block9.ps1 -- close the loop on identity: 48 greedy tokens on the MMQ route (bit-exact
# expected) vs the rocBLAS route (diverges), same 137-token prompt.
$ErrorActionPreference = "Continue"
$BENCH = "D:\Ai_Progs\llama.cpp\build-fusion\bin"
$D     = "D:\Ai_Progs\Zluda\bench\decode_fusion"
$out   = Join-Path $D "logs"
$model = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"

$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
if (Test-Path $lock) {
    $parts = ((Get-Content $lock -Raw).Trim()) -split '\s+'
    $age   = ([datetime]::Now - [datetime]::ParseExact($parts[1], "HH:mm:ss", $null)).TotalMinutes
    if ($parts[0] -ne "decode-fusion" -and $age -lt [int]$parts[2]) { Write-Host "[lock] busy"; exit 3 }
}
"decode-fusion $((Get-Date).ToString('HH:mm:ss')) 12" | Set-Content -Path $lock -Encoding ascii
Write-Host "[lock] acquired $((Get-Date).ToString('HH:mm:ss'))"

$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BENCH;" + $env:PATH

$p137 = "In the beginning the Universe was created. This has made a lot of people very angry and been widely regarded as a bad move. Many races believe that it was created by some sort of God, though the Jatravartid people of Viltvodle VI believe that the entire Universe was in fact sneezed out of the nose of a being called the Great Green Arkleseizure. The Jatravartids, who live in perpetual fear of the time they call The Coming of the Great White Handkerchief, are small blue creatures with more than fifty arms each, and are therefore unique in being the only race in history to have invented the aerosol deodorant before the wheel."

function Run([string]$tag, [bool]$fuse, [bool]$tuned) {
    if ($fuse) { $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1" }
    else { Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue }
    if ($tuned) { $env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned" }
    else { Remove-Item Env:\ROCBLAS_TENSILE_LIBPATH -ErrorAction SilentlyContinue }
    & "$D\tokid.exe" $model 48 "$out\lg7_$tag.bin" $p137 2>&1 | Out-File -Encoding utf8 "$out\tokid_$tag.txt"
    Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue
}

try {
    Run "k48_base" $false $false      # no tuned pack -> MMQ route
    Run "k48_both" $true  $false
    Write-Host "=== 137-token prompt, 48 tokens, MMQ route (no ROCBLAS_TENSILE_LIBPATH) ==="
    & py -3.11 "$D\cmp_tokid.py" "$out\tokid_k48_base.txt" "$out\tokid_k48_both.txt" "$out\lg7_k48_base.bin" "$out\lg7_k48_both.bin"
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
