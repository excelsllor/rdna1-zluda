# GPU CI runner for the ZLUDA/RDNA1 stack (audit item P1).
#
# Runs the regression gate under the safe ZLUDA launcher, stores logs, and exits
# non-zero on failure so it can be wired into CI / pre-commit hooks.
#
# Safe defaults: crashy SDPA fast backends are disabled by zluda_ops.auto, the
# gate only uses the well-tested suites (phase-2 kernels, shim smoke, training),
# and never touches llama.cpp MMQ/FA or raw PyTorch SDPA selection.
#
# A 6-second GPU warm-up (bench/gpu_warmup.py) runs first: RDNA1 downclocks when
# idle, and a cold card can show bogus 1.5-5x "timing regressions" against a
# baseline recorded on a warm GPU. The gate is followed by the tf32-mma and VMM
# checks (bench/tf32_mma_test.py, bench/vmm_test.py).
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\run_gpu_ci.ps1 [-Update]
param([switch]$Update)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $repo "bench\results\infra"
New-Item -ItemType Directory -Force $outDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$log = Join-Path $outDir "gpu_ci-$stamp.log"
$logTf32 = Join-Path $outDir "gpu_ci-$stamp-tf32.log"
$logVmm = Join-Path $outDir "gpu_ci-$stamp-vmm.log"
$args2 = "bench\regression_gate.py --tag ci-$stamp"
if ($Update) { $args2 += " --update" }
$bat = Join-Path $env:TEMP "gpu_ci_$stamp.cmd"
$lines = @('@echo off',
           "call `"$repo\run-zluda.cmd`" venv\Scripts\python.exe `"$repo\bench\gpu_warmup.py`" > NUL 2>&1",
           "call `"$repo\run-zluda.cmd`" venv\Scripts\python.exe `"$repo\$args2`" > `"$log`" 2>&1",
           'set RC=%ERRORLEVEL%',
           "call `"$repo\run-zluda.cmd`" venv\Scripts\python.exe `"$repo\bench\tf32_mma_test.py`" > `"$logTf32`" 2>&1",
           'if errorlevel 1 set RC=1',
           "call `"$repo\run-zluda.cmd`" venv\Scripts\python.exe `"$repo\bench\vmm_test.py`" > `"$logVmm`" 2>&1",
           'if errorlevel 1 set RC=1',
           'exit /b %RC%')
Set-Content -Path $bat -Value $lines -Encoding ascii
Write-Host "GPU CI: running $args2"
$p = Start-Process -FilePath $bat -PassThru -WindowStyle Hidden
$p | Wait-Process -Timeout 2400 -ErrorAction SilentlyContinue | Out-Null
if (-not $p.HasExited) {
    # Kill only our own process tree: a broad Stop-Process could hit other
    # sessions' python/training jobs sharing the GPU.
    & taskkill /F /T /PID $p.Id | Out-Null
    Write-Host "GPU CI: TIMEOUT (log $log)"
    exit 1
}
Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 12 |
    ForEach-Object { Write-Host "  $_" }
Get-Content $logTf32 -ErrorAction SilentlyContinue | Select-Object -Last 3 |
    ForEach-Object { Write-Host "  [tf32] $_" }
Get-Content $logVmm -ErrorAction SilentlyContinue | Select-Object -Last 3 |
    ForEach-Object { Write-Host "  [vmm] $_" }
if ($p.ExitCode -eq 0) {
    Write-Host "GPU CI: PASS (log $log, tf32 $logTf32, vmm $logVmm)"
    exit 0
}
Write-Host "GPU CI: FAIL (exit $($p.ExitCode), log $log)"
exit 1
