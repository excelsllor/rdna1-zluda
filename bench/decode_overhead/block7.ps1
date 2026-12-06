# Block 7 (lock held): locate the small-mode crash + the Q6_K byte-scaling check.
param([int]$MaxWaitMin = 20, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
$MODEL = 'F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
$MODEL6 = 'F:\models_llm\gemma-2b-pure-Q6_K.gguf'
function L($msg) { $line = ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg); Write-Host $line; Add-Content -Path "$dir\logs\block7.log" -Value $line }
function TakeLock() {
    $deadline = (Get-Date).AddMinutes($MaxWaitMin)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Path $LockPath)) { "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii; L "lock taken"; return $true }
        $line = (Get-Content $LockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
        $p = $line -split '\s+'; $fresh = $false
        if ($p.Count -ge 3) { try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay)
                if (((Get-Date) - $t).TotalMinutes -lt [int]$p[2]) { $fresh = $true } } catch {} }
        if (-not $fresh) { L "stale lock -> overwrite"; "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii; return $true }
        L "busy ($line), wait 25 s"; Start-Sleep -Seconds 25
    }
    return $false
}
function ReleaseLock() {
    if (Test-Path $LockPath) {
        $line = (Get-Content $LockPath | Select-Object -First 1)
        if ($line -match "^$Owner ") { Remove-Item $LockPath -Force; L "lock released" } else { L "not mine: $line" }
    }
}
if (-not (TakeLock)) { exit 3 }
try {
    L "=== opbench small 8 64 (verbose) ==="
    & "$dir\run-opbench.cmd" small 8 64 2>&1 | Set-Content "$dir\logs\opbench_small_v.txt"
    Get-Content "$dir\logs\opbench_small_v.txt" | Select-Object -Last 8 | ForEach-Object { L $_ }

    L "=== Q6_K model (2.062 GB) baseline, -fa 0, n128 ==="
    & "$dir\..\..\run-hip.cmd" llama-bench.exe -m $MODEL6 -ngl 99 -fa 0 -p 0 -n 128 -r 2 2>&1 |
        Set-Content "$dir\logs\q6k_n128.txt"
    Get-Content "$dir\logs\q6k_n128.txt" | Where-Object { $_ -match 'tg128|error' } | ForEach-Object { L $_ }
} finally { ReleaseLock }
