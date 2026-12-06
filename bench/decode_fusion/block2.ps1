# block2.ps1 -- regression gates before any default flip.
#   1. test-backend-ops test -o MUL_MAT   (expect 2724/2724)
#   2. py -3.11 bench\q4kt_accept\run_accept.py  (expect 110/110, CPU only)
$ErrorActionPreference = "Continue"
$LL    = "D:\Ai_Progs\llama.cpp"
$BENCH = Join-Path $LL "build-fusion\bin"
$out   = "D:\Ai_Progs\Zluda\bench\decode_fusion\logs"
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

try {
    Write-Host "=== gate 1: test-backend-ops MUL_MAT (fusion build) ==="
    & "$BENCH\test-backend-ops.exe" test -o MUL_MAT 2>&1 | Tee-Object -FilePath "$out\gate_mulmat.txt" |
        Select-String -Pattern "MUL_MAT|FAIL|tests passed|Total" | Select-Object -Last 6 | ForEach-Object { $_.Line }
    Write-Host "  exit=$LASTEXITCODE"

    Write-Host "=== gate 1b: same, with the fused weights enabled ==="
    $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1"
    & "$BENCH\test-backend-ops.exe" test -o MUL_MAT 2>&1 | Tee-Object -FilePath "$out\gate_mulmat_fused.txt" |
        Select-String -Pattern "MUL_MAT|FAIL|tests passed|Total" | Select-Object -Last 6 | ForEach-Object { $_.Line }
    Write-Host "  exit=$LASTEXITCODE"
    Remove-Item Env:\LLAMA_FUSION_QKV -ErrorAction SilentlyContinue
    Remove-Item Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue

    Write-Host "=== gate 2: q4kt acceptance (CPU, no GPU) ==="
    & py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py 2>&1 | Tee-Object -FilePath "$out\gate_accept.txt" |
        Select-Object -Last 6 | ForEach-Object { $_ }
    Write-Host "  exit=$LASTEXITCODE"
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
