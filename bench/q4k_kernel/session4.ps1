# B6 / q4k session 4: fits a ~4 minute window.
#   1. HIP build, stock RDNA1 table (1,1)      -> llama-bench tg128/pp512
#   2. patch mmvq.cu -> RDNA1 (1,2), rebuild   -> CPU only, ~65 s
#   3. HIP build, tuned (1,2)                  -> llama-bench
#   4. replica: burst-timed small shapes (attn_q, attn_k) + rows=2 correctness
param([string]$Tag = "s4", [switch]$SkipReplica)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
$dlls = Join-Path $dir 'dlls'
$bin  = 'D:\Ai_Progs\llama.cpp\build-scratch\bin'
$model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(30)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 10 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
$env:PATH = "$dlls;$bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
function Bench($tag) {
  "=== $tag ===" | Out-File $log -Append
  & "$bin\llama-bench.exe" -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
      Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)  elapsed=$([math]::Round(((Get-Date)-$t0).TotalSeconds,0))s" | Out-File $log -Append
}
try {
  Bench "1: HIP build, stock RDNA1 table (nwarps=1 rows=1)"
  "=== 2: patch -> RDNA1 nwarps=1 rows=2, rebuild ===" | Out-File $log -Append
  powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $dir 'apply_patch.ps1') -Nwarps 1 -Rows 2 2>&1 | Out-File $log -Append
  Copy-Item "$bin\ggml-hip.dll" (Join-Path $dir 'logs\ggml-hip.rdna1-112.dll') -Force
  Bench "3: HIP build, tuned RDNA1 table (nwarps=1 rows=2)"
  if (-not $SkipReplica) {
    $exe = Join-Path $dir 'q4k_mmvq.exe'
    foreach ($s in @(
      @{ t='blk.0.attn_q.weight';  n='attn_q/out N=2048 K=2048 burst16'; only=@('1,1','2,1','4,1'); b=16 },
      @{ t='token_embd.weight';    n='lm_head rows=2 correctness';     only=@('1,1','1,2');       b=1 })) {
      "### $($s.n)" | Out-File $log -Append
      $a = @('--gguf',$model,'--tensor',$s.t,'--iters','40','--rounds','2','--pause','600','--burst',"$($s.b)")
      foreach ($o in $s.only) { $a += @('--only',$o) }
      & $exe @a 2>&1 | Out-File $log -Append
    }
  }
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
