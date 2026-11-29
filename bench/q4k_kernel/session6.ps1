# B6 / q4k session 6: cheap variants + same-compiler control for the table.
#   A  tuned (1,2) + -fa 1
#   B  tuned (1,2) + -ctk q8_0 -ctv q8_0
#   C  nwarps=4 rows=1  (GENERIC-equivalent table, same hipcc build)  <- isolates nwarps
#   D  back to tuned (1,2), repeatability
param([string]$Tag = "s6")
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
$bin  = 'D:\Ai_Progs\llama.cpp\build-scratch\bin'
$model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(15)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 10 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;$bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
function Run($tag, $extra) {
  "=== $tag ===" | Out-File $log -Append
  $a = @('-m',$model,'-ngl','99','-fa','0','-p','512','-n','128','-r','2') + $extra
  & "$bin\llama-bench.exe" @a 2>&1 |
      Where-Object { $_ -match 'pp512|tg128|error|Error' } | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
}
try {
  Copy-Item (Join-Path $dir 'logs\ggml-hip.rdna1-112.dll') "$bin\ggml-hip.dll" -Force
  Run "A: tuned (1,2) -fa 1" @('-fa','1')
  Run "B: tuned (1,2) -fa 0 -ctk q8_0 -ctv q8_0" @('-ctk','q8_0','-ctv','q8_0')
  "=== C: patch nwarps=4 rows=1 (GENERIC-equivalent), rebuild ===" | Out-File $log -Append
  powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $dir 'apply_patch.ps1') -Nwarps 4 -Rows 1 2>&1 | Out-File $log -Append
  Run "C: nwarps=4 rows=1 (same hipcc build)" @()
  "=== D: restore tuned (1,2), rebuild ===" | Out-File $log -Append
  powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $dir 'apply_patch.ps1') -Nwarps 1 -Rows 2 2>&1 | Out-File $log -Append
  Copy-Item "$bin\ggml-hip.dll" (Join-Path $dir 'logs\ggml-hip.rdna1-112.dll') -Force
  Run "D: tuned (1,2) again" @()
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
