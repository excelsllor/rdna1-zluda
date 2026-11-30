# h_adaptive: one short GPU session under gpu.lock (never deletes a foreign lock).
# Usage: powershell -File run_session.ps1 -Tag rot -Exe rot_probe.exe -ArgLine "2000" -WaitMin 25
param([string]$Tag = "rot", [string]$Exe = "rot_probe.exe",
      [string]$ArgLine = "2000", [int]$WaitMin = 25)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\h_adaptive'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 15 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock ($Tag)" | Out-File $log -Append; exit 2 }
"h-adaptive $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
try {
  $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  "=== $Exe $ArgLine ===" | Out-File $log -Append
  $argv = ($ArgLine -split '\s+' | Where-Object { $_ })
  & (Join-Path $dir $Exe) @argv 2>&1 | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
