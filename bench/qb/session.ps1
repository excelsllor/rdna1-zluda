# QB replica: one short GPU-lock session.
# Usage: powershell -File bench/qb/session.ps1 -Tag qb1 -ArgLine '--shapes --variants 0,5,15,16' -WaitMin 20
param([string]$Tag = "qb1", [string]$ArgLine = "--shapes --variants 0,5,15,16", [int]$WaitMin = 25)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\qb'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 20 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"qb-variants $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
try {
  $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  $exe   = Join-Path $dir 'qb_var.exe'
  $model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
  "=== $ArgLine ===" | Out-File $log -Append
  $argv = @('--gguf', $model) + ($ArgLine -split '\s+' | Where-Object { $_ })
  & $exe @argv 2>&1 | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
