# block4.ps1 -- identity for the two single-lever variants, plus a re-run of the
# graph/kernel count on the final binary.
$ErrorActionPreference = "Continue"
$LL    = "D:\Ai_Progs\llama.cpp"
$BENCH = Join-Path $LL "build-fusion\bin"
$D     = "D:\Ai_Progs\Zluda\bench\decode_fusion"
$out   = Join-Path $D "logs"
$model = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"

$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$me   = "decode-fusion"
if (Test-Path $lock) {
    $line  = (Get-Content $lock -Raw).Trim()
    $parts = $line -split '\s+'
    $age   = ([datetime]::Now - [datetime]::ParseExact($parts[1], "HH:mm:ss", $null)).TotalMinutes
    if ($parts[0] -ne $me -and $age -lt [int]$parts[2]) { Write-Host "[lock] busy ($line)"; exit 3 }
}
"$me $((Get-Date).ToString('HH:mm:ss')) 12" | Set-Content -Path $lock -Encoding ascii
Write-Host "[lock] acquired $((Get-Date).ToString('HH:mm:ss'))"

$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BENCH;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned"

$prompt = "In the beginning the Universe was created. This has made a lot of people very angry and been widely regarded as a bad move. Many races believe that it was created by some sort of God, though the Jatravartid people of Viltvodle VI believe that the entire Universe was in fact sneezed out of the nose of a being called the Great Green Arkleseizure. The Jatravartids, who live in perpetual fear of the time they call The Coming of the Great White Handkerchief, are small blue creatures with more than fifty arms each"

try {
    Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue
    Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue
    & "$D\tokid.exe" $model 32 "$out\lg2_base.bin" $prompt 2>&1 | Out-File -Encoding utf8 "$out\tokid32b_base.txt"

    $env:LLAMA_FUSION_QKV = "1"
    & "$D\tokid.exe" $model 32 "$out\lg2_qkv.bin" $prompt 2>&1 | Out-File -Encoding utf8 "$out\tokid32b_qkv.txt"
    Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue

    $env:LLAMA_FUSION_FFN = "1"
    & "$D\tokid.exe" $model 32 "$out\lg2_ffn.bin" $prompt 2>&1 | Out-File -Encoding utf8 "$out\tokid32b_ffn.txt"
    Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue

    Write-Host "=== base vs qkv ==="
    & py -3.11 "$D\cmp_tokid.py" "$out\tokid32b_base.txt" "$out\tokid32b_qkv.txt" "$out\lg2_base.bin" "$out\lg2_qkv.bin"
    Write-Host "=== base vs ffn ==="
    & py -3.11 "$D\cmp_tokid.py" "$out\tokid32b_base.txt" "$out\tokid32b_ffn.txt" "$out\lg2_base.bin" "$out\lg2_ffn.bin"

    Write-Host "=== graph counts (LLAMA_FUSION_QKV=1 LLAMA_FUSION_FFN=1) ==="
    $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1"
    $env:GGML_SCHED_DEBUG = "2"
    & "$D\tokid.exe" $model 3 2>&1 | Out-File -Encoding utf8 "$out\sched_both2.txt"
    Remove-Item Env:\GGML_SCHED_DEBUG -ErrorAction SilentlyContinue
    Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue
    Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue
    & py -3.11 "$D\parse_sched.py" "$out\sched_both2.txt" | Select-Object -First 3
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
