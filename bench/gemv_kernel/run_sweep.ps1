# Sweep all shapes/dtypes with the HIP GEMV harness.
# Usage: powershell -File run_sweep.ps1 [-Iters 40] [-Rounds 1] [-Tag "sweep"]
param(
  [int]$Iters = 40,
  [int]$Rounds = 1,
  [int]$Pause = 0,
  [string]$Tag = "sweep",
  [string]$Dtypes = "fp16,bf16,fp32",
  [string]$Shapes = "1:4096:4096;1:11008:4096;8:4096:4096"
)
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin;$env:PATH"
$root = "D:\Ai_Progs\Zluda\bench\gemv_kernel"
$exe = Join-Path $root "gemv_hip.exe"
$log = Join-Path $root "results_$Tag.txt"
$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"

if (Test-Path $lock) { Write-Output "GPU LOCKED: $(Get-Content $lock -Raw)"; exit 2 }
"gemv-kernel/subagent pid=$PID tag=$Tag started=$(Get-Date -Format o)" | Set-Content -Path $lock -Encoding utf8

$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"===== run tag=$Tag iters=$Iters rounds=$Rounds started=$stamp =====" | Set-Content -Path $log -Encoding utf8
try {
  foreach ($dt in $Dtypes.Split(",")) {
    foreach ($shape in $Shapes.Split(";")) {
      $p = $shape.Split(":")
      $m = $p[0]; $n = $p[1]; $k = $p[2]
      $out = & $exe --dtype $dt --m $m --n $n --k $k --mode sweep --iters $Iters --rounds $Rounds --pause $Pause 2>&1
      $out | Add-Content -Path $log -Encoding utf8
      $out | Write-Output
      if ($LASTEXITCODE -ne 0) { "!! exit=$LASTEXITCODE for $dt $shape" | Add-Content $log }
      Start-Sleep -Seconds 2
    }
  }
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
  "===== done $(Get-Date -Format o) =====" | Add-Content -Path $log -Encoding utf8
}
Write-Output "log: $log"
