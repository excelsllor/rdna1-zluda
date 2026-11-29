# Safe-run wrapper for the ZLUDA/RDNA1 stack (audit P0).
# Preflight -> safe env -> kill-only watchdog -> recovery hints.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\safe-run.ps1 -Command "venv\Scripts\python.exe bench\phase2_kernels.py"
param(
    [Parameter(Mandatory = $true)][string]$Command,
    [int]$PreflightTimeoutSec = 90,
    [int]$StallLimit = 6,
    [int]$PollSeconds = 20,
    [switch]$NoWatchdog
)
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo "venv\Scripts\python.exe"

function Recovery {
    Write-Host "Recovery: tools\doctor.ps1 summarises state; wait 2-5 min, then reboot. Do NOT PnP-restart the GPU."
}

# absolute interpreter so the watchdog can start it from any cwd
$parts = $Command -split ' ', 2
if ($parts[0].StartsWith('venv') -and $parts.Count -eq 2) {
    $Command = "$py " + $parts[1]
}

Write-Host "SAFE-RUN: preflight"
$probe = Join-Path $env:TEMP "safe_run_preflight.py"
Set-Content -Path $probe -Encoding ascii -Value @'
import sys
try:
    import torch
    ok = torch.cuda.is_available()
    print("cuda_available:", ok)
    if ok:
        x = torch.ones(256, device="cuda")
        print("sanity_sum:", float(x.sum()))
        free, total = torch.cuda.mem_get_info()
        print("free_mb:", round(free / 1024**2))
    sys.exit(0 if ok else 1)
except Exception as exc:
    print("init_error:", type(exc).__name__, str(exc)[:200])
    sys.exit(1)
'@
$pre = Start-Process -FilePath (Join-Path $repo "run-zluda.cmd") -ArgumentList @($py, $probe) `
    -PassThru -WindowStyle Hidden -WorkingDirectory $repo `
    -RedirectStandardOutput (Join-Path $env:TEMP "safe_run_preflight.log") `
    -RedirectStandardError (Join-Path $env:TEMP "safe_run_preflight.err")
$pre | Wait-Process -Timeout $PreflightTimeoutSec -ErrorAction SilentlyContinue | Out-Null
if (-not $pre.HasExited) {
    Get-Process python,zluda -ErrorAction SilentlyContinue |
        Where-Object { $_.StartTime -gt (Get-Date).AddMinutes(-3) } | Stop-Process -Force
    Write-Host "SAFE-RUN: FAIL - CUDA init hung (driver wedged -> reboot needed)"
    Recovery
    exit 2
}
Get-Content (Join-Path $env:TEMP "safe_run_preflight.log") -ErrorAction SilentlyContinue |
    Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
if ($pre.ExitCode -ne 0) { Write-Host "SAFE-RUN: FAIL - preflight"; Recovery; exit 2 }

$env:ZLUDA_AUTO_OPS = "1"
$env:GGML_CUDA_DISABLE_GRAPHS = "1"
$env:GGML_CUDA_PDL = "0"
$env:ZLUDA_SAFE_RUN = "1"

# The workload must run with the ZLUDA environment (run-zluda.cmd). If the
# caller passed a bare python command, wrap it in a temp .cmd that calls the
# launcher; the watchdog then only has to start that .cmd.
if ($Command -notmatch 'run-zluda') {
    $bat = Join-Path $env:TEMP ("safe_run_wrap_" + (Get-Date -Format "HHmmssfff") + ".cmd")
    $lines = @('@echo off',
               "call `"$repo\run-zluda.cmd`" $Command",
               'exit /b %ERRORLEVEL%')
    Set-Content -Path $bat -Value $lines -Encoding ascii
    $Command = $bat
}
Write-Host "SAFE-RUN: launching: $Command"
$log = Join-Path $env:TEMP ("safe_run_" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
if ($NoWatchdog) {
    $inner = "$Command > `"$log`" 2>&1"
} else {
    $inner = "powershell -NoProfile -ExecutionPolicy Bypass -File `"$repo\tools\gpu_watchdog.ps1`" " +
             "-Command `"$Command`" -PollSeconds $PollSeconds -StallLimit $StallLimit > `"$log`" 2>&1"
}
$p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $inner -PassThru -WindowStyle Hidden -WorkingDirectory $repo
$p | Wait-Process -Timeout 3600 -ErrorAction SilentlyContinue | Out-Null
$rc = 0
if (-not $p.HasExited) {
    Get-Process python,zluda -ErrorAction SilentlyContinue |
        Where-Object { $_.StartTime -gt (Get-Date).AddMinutes(-70) } | Stop-Process -Force
    $rc = 3
} else {
    $rc = $p.ExitCode
}
# watchdog exits 0 after a killed/stalled workload: read its log for the truth
$wd = Get-ChildItem (Join-Path $repo "watchdog") -Filter "watchdog-*.log" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($wd -and -not $NoWatchdog) {
    $last = Get-Content $wd.FullName -ErrorAction SilentlyContinue | Select-String "reason=" | Select-Object -Last 1
    if ($last) {
        Write-Host "SAFE-RUN: watchdog -> $($last.Line.Trim())"
        if ($last.Line -match 'exit=(-?\d+)') { $rc = [int]$Matches[1] }
        if ($last.Line -match 'reason=(stall|killed)') { $rc = 3 }
    }
}
Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }
Write-Host "SAFE-RUN: exit=$rc log=$log"
if ($rc -ne 0) { Recovery }
exit $rc
