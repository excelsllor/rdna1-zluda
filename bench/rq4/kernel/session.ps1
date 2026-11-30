# B7 / rq4: one short GPU-lock session - variant x config sweep on the four
# real gemma-2b shapes.  Usage: powershell -File session.ps1 [-Tag s1] [-Iters 50] [-Rounds 3]
param([string]$Tag = "s1", [int]$Iters = 50, [int]$Rounds = 3, [int]$Pause = 150)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\rq4\kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(20)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 20 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"rq4-bench $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
try {
  $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  $exe   = Join-Path $dir 'rq4_mmvq.exe'
  $model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
  "=== all four shapes, all variants, 12 configs ===" | Out-File $log -Append
  & $exe --gguf $model --shapes --iters $Iters --rounds $Rounds --pause $Pause 2>&1 | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
