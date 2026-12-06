# Block 2 (lock held): the op price list from opbench -- mat-vec chain, the same
# bytes as one kernel, the non-matvec ops, and the whole token without llama.cpp.
param([int]$MaxWaitMin = 15, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
New-Item -ItemType Directory -Force "$dir\logs" | Out-Null
$Log = "$dir\logs\block2.log"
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
        L "lock busy ($line), wait 20 s"; Start-Sleep -Seconds 20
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
    foreach ($m in @(@('chain', '8', '64'), @('big', '8', '32'), @('small', '8', '64'), @('full', '8', '64'), @('perop', '8', '64'), @('single', '4', '16'))) {
        $tag = "opbench_$($m[0])"
        L "=== opbench $($m -join ' ') ==="
        & $RUNHIP "$dir\opbench.exe" $m[0] $m[1] $m[2] 2>&1 | Set-Content "$dir\logs\$tag.txt"
        Get-Content "$dir\logs\$tag.txt" | Where-Object { $_ -match 'RESULT|graph:|device:|one matvec|GB_per_s|t\(' } | ForEach-Object { L $_ }
    }
} finally { ReleaseLock }
