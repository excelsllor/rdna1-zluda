# B6 / q4k: replica sweep under the shared GPU lock.
# Usage: powershell -File run_sweep.ps1 [-Tag t1] [-Iters 60] [-Rounds 3]
param([string]$Tag = "sweep", [int]$Iters = 60, [int]$Rounds = 3)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(25)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 30 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
try {
  $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  $model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
  $exe   = Join-Path $dir 'q4k_mmvq.exe'
  # real gemma-2b shapes, all Q4_K tensors taken from the checkpoint itself
  $shapes = @(
    @{ t = 'token_embd.weight';       n = 'lm_head       N=256000 K=2048' },
    @{ t = 'blk.0.ffn_gate.weight';   n = 'ffn_gate/up   N=16384  K=2048' },
    @{ t = 'blk.10.ffn_down.weight';  n = 'ffn_down      N=2048   K=16384' },
    @{ t = 'blk.0.attn_q.weight';     n = 'attn_q/out    N=2048   K=2048' },
    @{ t = 'blk.0.attn_k.weight';     n = 'attn_k        N=256    K=2048' }
  )
  foreach ($s in $shapes) {
    "### $($s.n)  tensor=$($s.t)" | Out-File $log -Append
    & $exe --gguf $model --tensor $s.t --sweep --iters $Iters --rounds $Rounds --pause 1200 2>&1 | Out-File $log -Append
    "exit=$LASTEXITCODE" | Out-File $log -Append
  }
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
