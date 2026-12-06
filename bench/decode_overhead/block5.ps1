# Block 5 (lock held): the two paired A/B windows through quiet_gate (fa 1 vs fa 0,
# HIP graphs off vs on) plus the fixed opbench modes.
param([int]$MaxWaitMin = 30, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
New-Item -ItemType Directory -Force "$dir\logs" | Out-Null
$Log = "$dir\logs\block5.log"
$MODEL = 'F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
$RUNHIP = 'D:\Ai_Progs\Zluda\run-hip.cmd'
function L($msg) { $line = ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg); Write-Host $line; Add-Content -Path $Log -Value $line }
function TakeLock() {
    $deadline = (Get-Date).AddMinutes($MaxWaitMin)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Path $LockPath)) {
            "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii
            L "lock taken by $Owner"; return $true
        }
        $line = (Get-Content $LockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
        $p = $line -split '\s+'; $fresh = $false
        if ($p.Count -ge 3) { try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay)
                if (((Get-Date) - $t).TotalMinutes -lt [int]$p[2]) { $fresh = $true } } catch {} }
        if (-not $fresh) { L "stale lock ($line) -> overwrite"; "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii; return $true }
        L "lock busy ($line), wait 25 s"; Start-Sleep -Seconds 25
    }
    return $false
}
function ReleaseLock() {
    if (Test-Path $LockPath) {
        $line = (Get-Content $LockPath | Select-Object -First 1)
        if ($line -match "^$Owner ") { Remove-Item $LockPath -Force; L "lock released" } else { L "not mine, leaving: $line" }
    }
}
if (-not (TakeLock)) { L "gave up"; exit 3 }
try {
    foreach ($m in @(@('small', '8', '64'), @('full', '8', '32'), @('perop', '8', '64'))) {
        $tag = "opbench_$($m[0])"
        L "=== opbench $($m -join ' ') ==="
        & $RUNHIP "$dir\opbench.exe" $m[0] $m[1] $m[2] 2>&1 | Set-Content "$dir\logs\$tag.txt"
        Get-Content "$dir\logs\$tag.txt" | Where-Object { $_ -match 'RESULT|graph:|t\(|ASSERT|error' } | ForEach-Object { L $_ }
    }

    $env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;" + $env:PATH
    $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'

    L "=== quiet_gate A/B: -fa 1 vs -fa 0 (tg128, d0) ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 3 --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
        --base-tag fa0 --cand-tag fa1 --cand-args "-fa 1" -- tests tg128 -- `
        D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe -m $MODEL -ngl 99 -fa 0 -p 0 -n 128 -r 1 2>&1 |
        ForEach-Object { L $_ }

    L "=== quiet_gate A/B: HIP graphs off vs on ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 3 --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
        --base-tag graphs_on --cand-tag graphs_off --cand-env "GGML_CUDA_DISABLE_GRAPHS=1" -- tests tg128 -- `
        D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe -m $MODEL -ngl 99 -fa 0 -p 0 -n 128 -r 1 2>&1 |
        ForEach-Object { L $_ }
} finally { ReleaseLock }
