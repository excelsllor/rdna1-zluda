# B6 / q4k: baseline decode+prefill on gemma-2b-it Q4_K_M for both backends.
#   A: build-scratch  = native HIP backend (GGML_HIP=ON, hipcc, device cc gfx1010)
#                      -> mmvq table: MMVQ_PARAMETERS_RDNA1
#   B: build-cuda     = CUDA backend under ZLUDA (nvcc sm_86-virtual, ZLUDA_CC=8.6)
#                      -> mmvq table: MMVQ_PARAMETERS_GENERIC
# Usage: powershell -File bench_baseline.ps1 [-Tag name]
param([string]$Tag = "base")
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $work ('bench\q4k_kernel\logs\' + "base_$Tag.log")
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(20)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 30 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k baseline $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
try {
  $model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'

  "=== A: HIP backend (build-scratch/bin, ggml-hip.dll) ===" | Out-File $log -Append
  $env:PATH = 'D:\Ai_Progs\llama.cpp\build-scratch\bin;D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  & 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
      Where-Object { $_ -notmatch '^ggml_cuda_init|^Device ' } | Out-File $log -Append
  "exitA=$LASTEXITCODE" | Out-File $log -Append

  "=== B: CUDA backend under ZLUDA (build-cuda/bin) ===" | Out-File $log -Append
  $env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
  $env:PATH = 'D:\Ai_Progs\llama.cpp\build-cuda\bin;D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  & 'D:\Ai_Progs\Zluda\run-zluda.cmd' 'D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
      Where-Object { $_ -notmatch '^ggml_cuda_init|^Device ' } | Out-File $log -Append
  "exitB=$LASTEXITCODE" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
