# measure.ps1 -- one paired quiet_gate window: base = no fusion, cand = $env:FUSION
# usage: .\measure.ps1 -CandFusion "LLAMA_FUSION_QKV=1;LLAMA_FUSION_FFN=1" -Tag qkvffn
param(
    [string]$CandFusion = "LLAMA_FUSION_QKV=1;LLAMA_FUSION_FFN=1",
    [string]$Tag = "qkvffn",
    [int]$Rounds = 2,
    [int]$Pairs = 3,
    [int]$Reps = 2
)
$ErrorActionPreference = "Continue"

$LL      = "D:\Ai_Progs\llama.cpp"
$BUILD   = "build-fusion"
$BENCHDIR = Join-Path $LL "$BUILD\bin"
$model   = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
$out     = "D:\Ai_Progs\Zluda\bench\decode_fusion\logs"
New-Item -ItemType Directory -Force -Path $out | Out-Null

$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$me   = "decode-fusion"

if (Test-Path $lock) {
    $line  = (Get-Content $lock -Raw).Trim()
    $parts = $line -split '\s+'
    $stamp = [datetime]::ParseExact($parts[1], "HH:mm:ss", $null)
    $age   = ([datetime]::Now - $stamp).TotalMinutes
    Write-Host "[lock] existing: $line (age $([math]::Round($age,1)) min)"
    if ($parts[0] -ne $me -and $age -lt [int]$parts[2]) {
        Write-Host "[lock] fresh lock of another owner -- abort"
        exit 3
    }
}
"$me $((Get-Date).ToString('HH:mm:ss')) 12" | Set-Content -Path $lock -Encoding ascii
Write-Host "[lock] acquired $((Get-Date).ToString('HH:mm:ss'))"

$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BENCHDIR;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned"
Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue
Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue

$log = Join-Path $out "gate_$Tag.txt"
try {
    Write-Host "[gate] base=-  cand=$CandFusion  rounds=$Rounds pairs=$Pairs reps=$Reps"
    & py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py `
        --rounds $Rounds --pairs $Pairs --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
        --cand-env $CandFusion `
        -- "$BENCHDIR\llama-bench.exe" -m $model -ngl 99 -fa 0 -p 512 -n 128 -r $Reps 2>&1 |
        Tee-Object -FilePath $log | Select-Object -Last 45
    Write-Host "[gate] exit=$LASTEXITCODE"
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
