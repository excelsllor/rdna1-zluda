# qwen4_zluda\run_zluda.ps1 -- run one llama.cpp CUDA binary under ZLUDA with the
# qwen4_zluda environment, holding the shared GPU lock for the whole run.
#
# Usage:
#   run_zluda.ps1 -Exe <llama-bench.exe> -Args @('-m','...','-p','8') [-Tag qwen4-zluda]
#                 [-Lease 12] [-Wait 45] [-NoLock] [-Dump <dir>]
#
# The lock is taken once and never renewed (GPU_PROTOCOL.md: no in-place renewal;
# release, wait 60 s, take it again).  A ZLUDA translation pass longer than the
# 12-minute lease therefore lets the lease expire -- that is intended: such a run
# is warm-up, not a measurement, and another agent may take the card.
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [string[]]$Args = @(),
    [string]$Tag = 'qwen4-zluda',
    [int]$Lease = 12,
    [int]$Wait = 45,
    [switch]$NoLock,
    [string]$Dump,
    [string]$Log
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

if (-not $NoLock) {
    $deadline = (Get-Date).AddMinutes($Wait)
    $got = $false
    while ((Get-Date) -lt $deadline) {
        $s = Get-LockState
        if ($s -eq 'FREE' -or (Test-Stale $s)) {
            $mine = "$Tag $((Get-Date).ToString('HH:mm:ss')) $Lease"
            [System.IO.File]::WriteAllText($lock, $mine)
            Write-Host "LOCK ACQUIRED: $mine (was $s)"
            $got = $true
            break
        }
        Write-Host ("[{0}] lock busy ({1}) -- wait 60 s" -f (Get-Date -Format 'HH:mm:ss'), $s)
        Start-Sleep -Seconds 60
    }
    if (-not $got) { Write-Host 'ABORT: could not acquire the GPU lock'; exit 9 }
}

$env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:ZLUDA_CC = '8.6'
$env:HIP_VISIBLE_DEVICES = '0'
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'   # tuned kernels: without it rocBLAS loads fallback GEMMs (~3.2x slower)
if ($Dump) {
    if (Test-Path $Dump) { Remove-Item $Dump -Recurse -Force }
    New-Item -ItemType Directory -Path $Dump | Out-Null
    $env:ZLUDA_DUMP_DIR = $Dump
}
$env:PATH = "$root\target\release;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-cuda\bin;$env:PATH"

$sw = [Diagnostics.Stopwatch]::StartNew()
if ($Log) {
    & "$root\target\release\zluda.exe" -- $Exe @Args 2>&1 | Tee-Object -FilePath $Log
} else {
    & "$root\target\release\zluda.exe" -- $Exe @Args 2>&1
}
$code = $LASTEXITCODE
$sw.Stop()

$s = Get-LockState
if ($s -like "$Tag *") { Remove-Item $lock -Force; Write-Host 'LOCK RELEASED' }
Write-Host ("[run_zluda] exit={0} wall={1:n1} min" -f $code, ($sw.Elapsed.TotalMinutes))
exit $code
