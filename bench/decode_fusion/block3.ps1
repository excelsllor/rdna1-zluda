# block3.ps1 -- arithmetic identity: greedy decode, identical token ids and logits,
# with a prompt long enough (300+ tokens) to push the prefill through the batched
# MUL_MAT path as well as the decode path.
$ErrorActionPreference = "Continue"
$LL    = "D:\Ai_Progs\llama.cpp"
$BENCH = Join-Path $LL "build-fusion\bin"
$D     = "D:\Ai_Progs\Zluda\bench\decode_fusion"
$out   = Join-Path $D "logs"
$model = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
New-Item -ItemType Directory -Force -Path $out | Out-Null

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
    foreach ($v in @("base","both")) {
        if ($v -eq "both") { $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1" }
        else { Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue; Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue }
        Write-Host "--- tokid 32 $v ---"
        & "$D\tokid.exe" $model 32 "$out\lg_$v.bin" $prompt 2>&1 | Out-File -Encoding utf8 "$out\tokid32_$v.txt"
        Write-Host "  exit=$LASTEXITCODE  lines=$((Get-Content "$out\tokid32_$v.txt" | Measure-Object -Line).Lines)"
        Get-Content "$out\tokid32_$v.txt" | Select-String -Pattern "fused \d+ qkv" | ForEach-Object { "  " + $_.Line }
    }
    Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue
    Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue

    Write-Host "=== identity comparison ==="
    & py -3.11 "$D\cmp_tokid.py" "$out\tokid32_base.txt" "$out\tokid32_both.txt" "$out\lg_base.bin" "$out\lg_both.bin" 2>&1 |
        ForEach-Object { $_ }
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
