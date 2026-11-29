# GPU lock wrapper for parallel agents: serialises GPU test runs via a named
# mutex so concurrent agents do not corrupt each other's measurements.
#
# Usage (from any agent):
#   powershell -NoProfile -ExecutionPolicy Bypass -File G:\zluda\tools\gpu_lock_run.ps1 -Command "G:\zluda\run-zluda.cmd venv\Scripts\python.exe G:\zluda\bench\phase2_kernels.py"
#
# Prints "GPU LOCK: acquired/released" and the workload output; exits with the
# workload exit code (3 on lock timeout).
param(
    [Parameter(Mandatory = $true)][string]$Command,
    [int]$LockWaitSec = 7200,
    [int]$WorkloadTimeoutSec = 0
)
$mutex = New-Object System.Threading.Mutex($false, "zluda_gpu_lock")
$ok = $false
try {
    $ok = $mutex.WaitOne($LockWaitSec * 1000)
} catch {
    $ok = $false
}
if (-not $ok) {
    Write-Output "GPU LOCK: TIMEOUT after ${LockWaitSec}s"
    exit 3
}
Write-Output "GPU LOCK: acquired"
$rc = 1
try {
    if ($WorkloadTimeoutSec -gt 0) {
        $p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $Command `
            -NoNewWindow -PassThru
        $p | Wait-Process -Timeout $WorkloadTimeoutSec -ErrorAction SilentlyContinue | Out-Null
        if (-not $p.HasExited) {
            Write-Output "GPU LOCK: workload timeout after ${WorkloadTimeoutSec}s -> killing tree"
            & taskkill /T /F /PID $p.Id 2>$null | Out-Null
            $rc = 4
        } else {
            $rc = $p.ExitCode
        }
    } else {
        $p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $Command `
            -NoNewWindow -PassThru
        $p | Wait-Process -ErrorAction SilentlyContinue | Out-Null
        $rc = $p.ExitCode
    }
} finally {
    try { $mutex.ReleaseMutex() } catch { }
    $mutex.Dispose()
}
Write-Output "GPU LOCK: released rc=$rc"
exit $rc
