# qwen4_zluda\run_probe.ps1 -- take the GPU lock, run one binary through ZLUDA,
# release the lock.  Short blocks only (the probe translates a 1-warp module).
#
# Usage: run_probe.ps1 -Exe <path.exe> [-Tag qwen4-probe] [-Wait 25]
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [string]$Tag = 'qwen4-probe',
    [int]$Wait = 25,
    [string[]]$Args = @()
)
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
    $env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
    $env:ZLUDA_CC = '8.6'
    $env:HIP_VISIBLE_DEVICES = '0'
    $env:PATH = "$root\target\release;$(Split-Path $Exe -Parent);D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$env:PATH"
    & "$root\target\release\zluda.exe" -- $Exe @Args 2>&1
    $code = $LASTEXITCODE
} finally {
    $s = Get-LockState
    if ($s -like "$Tag *") { Remove-Item $lock -Force; Write-Host 'LOCK RELEASED' }
}
Write-Host "[run_probe] exit=$code"
exit $code
