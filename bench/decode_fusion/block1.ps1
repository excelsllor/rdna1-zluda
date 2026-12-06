# block1.ps1 -- smoke test + arithmetic identity + graph/kernel counts.
# One lock block, no llama-bench pairing yet: this only has to prove the fused
# weights load, run, and produce the same tokens.
$ErrorActionPreference = "Continue"
$LL     = "D:\Ai_Progs\llama.cpp"
$BENCH  = Join-Path $LL "build-fusion\bin"
$D      = "D:\Ai_Progs\Zluda\bench\decode_fusion"
$out    = Join-Path $D "logs"
$model  = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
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
Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue
Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue

function Run-Tokid([string]$tag, [string]$envqkv, [string]$envffn) {
    if ($envqkv) { $env:LLAMA_FUSION_QKV = $envqkv } else { Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue }
    if ($envffn) { $env:LLAMA_FUSION_FFN = $envffn } else { Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue }
    Write-Host "--- tokid $tag (qkv=$envqkv ffn=$envffn) ---"
    & "$D\tokid.exe" $model 24 "$out\logits_$tag.bin" 2>&1 | Tee-Object -FilePath "$out\tokid_$tag.txt" |
        Select-String -Pattern "^ *\d+ tok|^tokens:|fused .* weight tensor|llama_model_load|model buffer size|error|abort" |
        Select-Object -First 40 | ForEach-Object { $_.Line }
}

function Run-Sched([string]$tag, [string]$envqkv, [string]$envffn) {
    if ($envqkv) { $env:LLAMA_FUSION_QKV = $envqkv } else { Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue }
    if ($envffn) { $env:LLAMA_FUSION_FFN = $envffn } else { Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue }
    $env:GGML_SCHED_DEBUG = "2"
    Write-Host "--- sched dump $tag ---"
    & "$D\tokid.exe" $model 3 2>&1 | Out-File -Encoding utf8 "$out\sched_$tag.txt"
    Remove-Item Env:\GGML_SCHED_DEBUG -ErrorAction SilentlyContinue
    Write-Host ("  log lines: " + (Get-Content "$out\sched_$tag.txt" | Measure-Object -Line).Lines)
}

try {
    Run-Tokid "base"  ""   ""
    Run-Tokid "qkv"   "1"  ""
    Run-Tokid "ffn"   ""   "1"
    Run-Tokid "both"  "1"  "1"
    Run-Sched "base"  ""   ""
    Run-Sched "both"  "1"  "1"
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
