# block5.ps1 -- identity across the *batched* prefill routes: one prompt of ~230
# tokens (MMQ, ubatch 230 > 1) and a batch of 400 tokens (K-quants switch to hipBLAS
# above 128 when the tuned Tensile pack is active), base vs fused.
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
$env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned"

$p1 = "In the beginning the Universe was created. This has made a lot of people very angry and been widely regarded as a bad move. Many races believe that it was created by some sort of God, though the Jatravartid people of Viltvodle VI believe that the entire Universe was in fact sneezed out of the nose of a being called the Great Green Arkleseizure. The Jatravartids, who live in perpetual fear of the time they call The Coming of the Great White Handkerchief, are small blue creatures with more than fifty arms each, and are therefore unique in being the only race in history to have invented the aerosol deodorant before the wheel."
$p2 = $p1 + " " + $p1 + " " + $p1 + " " + $p1

try {
    foreach ($case in @(@("long", $p2), @("mid", $p1))) {
        $tag = $case[0]; $prompt = $case[1]
        Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue
        & "$D\tokid.exe" $model 8 "$out\lg3_$($tag)_base.bin" $prompt  2>&1 | Out-File -Encoding utf8 "$out\tokid_${tag}_base.txt"
        $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1"
        & "$D\tokid.exe" $model 8 "$out\lg3_$($tag)_both.bin" $prompt  2>&1 | Out-File -Encoding utf8 "$out\tokid_${tag}_both.txt"
        Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue
        Get-Content "$out\tokid_${tag}_base.txt" | Select-String -Pattern "prompt tokens" | ForEach-Object { "  $tag " + $_.Line }
    }

    Write-Host "=== mid (MMQ, batch ~115) ==="
    & py -3.11 "$D\cmp_tokid.py" "$out\tokid_mid_base.txt" "$out\tokid_mid_both.txt" "$out\lg3_mid_base.bin" "$out\lg3_mid_both.bin"
    Write-Host "=== long (>128 tokens -> hipBLAS route) ==="
    & py -3.11 "$D\cmp_tokid.py" "$out\tokid_long_base.txt" "$out\tokid_long_both.txt" "$out\lg3_long_base.bin" "$out\lg3_long_both.bin"
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
