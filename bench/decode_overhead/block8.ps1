# Block 8 (lock held): the non-matvec op total (small) and the whole token (full).
param([int]$MaxWaitMin = 20, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
function L($msg) { $line = ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg); Write-Host $line; Add-Content -Path "$dir\logs\block8.log" -Value $line }
function TakeLock() {
    $deadline = (Get-Date).AddMinutes($MaxWaitMin)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Path $LockPath)) { "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii; L "lock taken"; return $true }
        $line = (Get-Content $LockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
        $p = $line -split '\s+'; $fresh = $false
        if ($p.Count -ge 3) { try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay)
                if (((Get-Date) - $t).TotalMinutes -lt [int]$p[2]) { $fresh = $true } } catch {} }
        if (-not $fresh) { "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii; L "stale->took"; return $true }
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
    foreach ($m in @(@('small', '8', '64'), @('full', '8', '32'), @('perop', '8', '64'))) {
        L "=== opbench $($m -join ' ') ==="
        & "$dir\run-opbench.cmd" $m[0] $m[1] $m[2] 2>&1 | Set-Content "$dir\logs\opbench_$($m[0])_v.txt"
        Get-Content "$dir\logs\opbench_$($m[0])_v.txt" | Where-Object { $_ -match 'RESULT|graph:|nodes|crashed|ASSERT|us/call' } | ForEach-Object { L $_ }
    }
} finally { ReleaseLock }
