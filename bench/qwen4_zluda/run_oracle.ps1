# qwen4_zluda\run_oracle.ps1 -- the required correctness gate after a ZLUDA change:
#   bench\zluda_oracle\run.cmd            -> expect 17/17 and exit 0
#   bench\zluda_oracle\run.cmd --defect   -> must still exit 2
# Takes the GPU lock once, runs both, releases it.
param([string]$Tag = 'qwen4-oracle', [int]$Wait = 45)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$lock = Join-Path $root '.rocmlibs\gpu.lock'

function Get-LockState {
    if (-not (Test-Path $lock)) { return 'FREE' }
    return ((Get-Content $lock -TotalCount 1) -replace '\s+$', '')
}
function Test-Stale([string]$line) {
    $p = $line -split '\s+'
    if ($p.Count -lt 3) { return $true }
    try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null) } catch { return $true }
    $ttl = 12; if (-not [int]::TryParse($p[2], [ref]$ttl)) { $ttl = 12 }
    $age = ((Get-Date) - $t).TotalMinutes
    if ($age -lt -1) { $age += 1440 }
    return ($age -gt $ttl)
}

$deadline = (Get-Date).AddMinutes($Wait)
$got = $false
while ((Get-Date) -lt $deadline) {
    $s = Get-LockState
    if ($s -eq 'FREE' -or (Test-Stale $s)) {
        [System.IO.File]::WriteAllText($lock, "$Tag $((Get-Date).ToString('HH:mm:ss')) 12")
        Write-Host "LOCK ACQUIRED: $Tag (was $s)"
        $got = $true
        break
    }
    Start-Sleep -Seconds 20
}
if (-not $got) { Write-Host 'ABORT: could not acquire the GPU lock'; exit 9 }

try {
    Write-Host '=== oracle: normal run (expect 17/17, exit 0) ==='
    & cmd /c "`"$root\bench\zluda_oracle\run.cmd`"" 2>&1 | Tee-Object -FilePath "$root\bench\qwen4_zluda\probe\oracle.log"
    $ok = $LASTEXITCODE

    Write-Host '=== oracle: --defect (expect exit 2) ==='
    & cmd /c "`"$root\bench\zluda_oracle\run.cmd`" --defect" 2>&1 | Tee-Object -FilePath "$root\bench\qwen4_zluda\probe\oracle_defect.log"
    $bad = $LASTEXITCODE
} finally {
    $s = Get-LockState
    if ($s -like "$Tag *") { Remove-Item $lock -Force; Write-Host 'LOCK RELEASED' }
}
Write-Host "[run_oracle] normal_exit=$ok defect_exit=$bad"
if ($ok -ne 0) { exit 1 }
if ($bad -ne 2) { exit 2 }
exit 0
