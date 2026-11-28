# Doctor / recovery helper for the ZLUDA/RDNA1 stack.
#
# Prints the state of the GPU driver, the ZLUDA/HIP environment and the common
# failure modes, and gives concrete recovery steps. Read-only by default; use
# -ResetCudaInit to terminate stuck python/zluda processes (never restarts the
# driver - that crashed Windows on 2025-11-25).
param([switch]$ResetCudaInit)

$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo "venv\Scripts\python.exe"

Write-Host "=== GPU / driver ==="
Get-PnpDevice -Class Display -ErrorAction SilentlyContinue |
    Where-Object { $_.FriendlyName -match 'Radeon' } |
    Select-Object FriendlyName, Status, Problem | Format-Table -AutoSize

Write-Host "=== ZLUDA environment ==="
Write-Host ("repo:      " + $repo)
Write-Host ("HIP_PATH:  " + (Join-Path $repo "hip"))
Write-Host ("torch:     " + (& $py -c "import torch;print(torch.__version__)" 2>$null))
Write-Host ("triton:    " + (& $py -c "import triton;print(triton.__version__)" 2>$null))

Write-Host "=== stuck processes ==="
$stuck = Get-Process python, zluda -ErrorAction SilentlyContinue |
    Where-Object { $_.StartTime -gt (Get-Date).AddHours(-6) }
$stuck | Select-Object Id, ProcessName, StartTime | Format-Table -AutoSize
if ($ResetCudaInit) {
    foreach ($p in $stuck) {
        if ($p.ProcessName -in @("python", "zluda")) {
            try { Stop-Process -Id $p.Id -Force; Write-Host "killed $($p.ProcessName) $($p.Id)" } catch { }
        }
    }
}

Write-Host "=== CUDA init check (60 s timeout) ==="
$probe = Join-Path $env:TEMP "doctor_probe.py"
Set-Content -Path $probe -Encoding ascii -Value "import torch;print('cuda:',torch.cuda.is_available())"
$log = Join-Path $env:TEMP "doctor_probe.log"
$p = Start-Process -FilePath (Join-Path $repo "run-zluda.cmd") -ArgumentList @($py, $probe) `
    -PassThru -WindowStyle Hidden -RedirectStandardOutput $log `
    -RedirectStandardError (Join-Path $env:TEMP "doctor_probe.err")
$p | Wait-Process -Timeout 60 -ErrorAction SilentlyContinue | Out-Null
if (-not $p.HasExited) {
    Get-Process python, zluda -ErrorAction SilentlyContinue |
        Where-Object { $_.StartTime -gt (Get-Date).AddMinutes(-3) } | Stop-Process -Force
    Write-Host "CUDA INIT: HUNG -> the driver is wedged. Reboot is the only reliable fix."
    Write-Host "  (The desktop can stay usable while HIP/ZLUDA init hangs; PnP may still report OK.)"
} else {
    Get-Content $log -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
}

Write-Host ""
Write-Host "Common failure modes:"
Write-Host "  * raw PyTorch SDPA fast backends -> 'unspecified launch failure' + driver wedge."
Write-Host "    Always use zluda_ops.auto (tools\safe-run.ps1 sets ZLUDA_AUTO_OPS=1)."
Write-Host "  * llama.cpp -fa 1 / Q4_K_M MMQ -> named symbol not found / MMQ hang."
Write-Host "    Use the custom compute_86-PTX build, F16, -fa 0, GGML_CUDA_DISABLE_GRAPHS=1."
Write-Host "  * docker/cudaCheck 'no healthy Radeon' -> app-local MSVC runtime; use run-zluda.cmd env."
Write-Host "Recovery order: wait 2-5 min (sometimes recovers) -> normal reboot -> do not PnP-restart the GPU."
