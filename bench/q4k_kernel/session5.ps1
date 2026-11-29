# B6 / q4k session 5: HIP end-to-end A/B, stock vs tuned table, one window.
# rocBLAS needs a Tensile library dir that matches its dll -> put
# rocm-sdk\bin\rocblas.stock (stock rocblas.dll + library\) first on PATH.
# The two ggml-hip.dll variants are swapped in place, so no rebuild between runs.
param([string]$Tag = "s5", [switch]$SmokeOnly)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
$bin  = 'D:\Ai_Progs\llama.cpp\build-scratch\bin'
$model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(12)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 10 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;$bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
function Run($tag, $extra) {
  "=== $tag ===" | Out-File $log -Append
  $a = @('-m',$model,'-ngl','99','-fa','0','-p','512','-n','128','-r','2') + $extra
  & "$bin\llama-bench.exe" @a 2>&1 |
      Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)  elapsed=$([math]::Round(((Get-Date)-$t0).TotalSeconds,0))s" | Out-File $log -Append
}
try {
  "=== smoke (stock rocblas on PATH) ===" | Out-File $log -Append
  & "$bin\llama-bench.exe" -m $model -ngl 99 -fa 0 -p 32 -n 8 -r 1 2>&1 |
      Where-Object { $_ -notmatch '^\s*$' } | Out-File $log -Append
  "smoke exit=$LASTEXITCODE" | Out-File $log -Append
  if (-not $SmokeOnly) {
    Copy-Item (Join-Path $dir 'logs\ggml-hip.rdna1-111.dll') "$bin\ggml-hip.dll" -Force
    Run "HIP stock RDNA1 table (nwarps=1 rows=1)" @()
    Copy-Item (Join-Path $dir 'logs\ggml-hip.rdna1-112.dll') "$bin\ggml-hip.dll" -Force
    Run "HIP tuned RDNA1 table (nwarps=1 rows=2)" @()
  }
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
