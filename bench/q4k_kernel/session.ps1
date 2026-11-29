# B6 / q4k: one short GPU-lock session.
#  1) llama-bench (tg128 + pp512) on the HIP build (RDNA1 mmvq table)
#  2) llama-bench on the ZLUDA build (GENERIC mmvq table)  -- optional, -SkipZluda
#  3) replica sweep of NWARPS x ROWS on the 5 real gemma-2b shapes
# Usage: powershell -File session.ps1 [-Tag s1] [-Iters 60] [-Rounds 3] [-SkipZluda]
param([string]$Tag = "s1", [int]$Iters = 60, [int]$Rounds = 3, [switch]$SkipZluda, [switch]$SkipBench)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(20)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 20 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
try {
  $model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'

  if (-not $SkipBench) {
    "=== HIP build (build-scratch, ggml-hip.dll, RDNA1 table) ===" | Out-File $log -Append
    $env:PATH = 'D:\Ai_Progs\llama.cpp\build-scratch\bin;D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
    & 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
        Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
    "exitHIP=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append

    if (-not $SkipZluda) {
      "=== ZLUDA build (build-cuda, nvcc sm_86, GENERIC table) ===" | Out-File $log -Append
      $env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
      $env:PATH = 'D:\Ai_Progs\llama.cpp\build-cuda\bin;D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
      & 'D:\Ai_Progs\Zluda\run-zluda.cmd' 'D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
          Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
      "exitZLUDA=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
    }
  }

  # ---- replica sweep ----
  $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  $exe = Join-Path $dir 'q4k_mmvq.exe'
  $shapes = @(
    @{ t = 'token_embd.weight';      n = 'lm_head      N=256000 K=2048' },
    @{ t = 'blk.0.ffn_gate.weight';  n = 'ffn_gate/up  N=16384  K=2048' },
    @{ t = 'blk.10.ffn_down.weight'; n = 'ffn_down     N=2048   K=16384' },
    @{ t = 'blk.0.attn_q.weight';    n = 'attn_q/out   N=2048   K=2048' },
    @{ t = 'blk.0.attn_k.weight';    n = 'attn_k       N=256    K=2048' }
  )
  foreach ($s in $shapes) {
    "### $($s.n)  tensor=$($s.t)" | Out-File $log -Append
    & $exe --gguf $model --tensor $s.t --sweep --iters $Iters --rounds $Rounds --pause 1000 2>&1 | Out-File $log -Append
    "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  }
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
