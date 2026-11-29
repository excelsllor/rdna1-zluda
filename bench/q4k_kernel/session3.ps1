# B6 / q4k session 3: one GPU window, A/B + tuning.
#   1. HIP build, RDNA1 table as shipped (nwarps=1, rows=1)        <- native gfx1010
#   2. ZLUDA build, GENERIC table (nwarps=4, rows=1)               <- where 133 tok/s came from
#   3. apply tuned RDNA1 table (nwarps=1, rows=2) + rebuild (CPU, ~65 s)
#   4. HIP build, tuned                                            <- the delta
#   5. replica: corrected rows>1 correctness + burst-timed small shapes
param([string]$Tag = "s3", [switch]$SkipReplica)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
$dlls = Join-Path $dir 'dlls'
$bin  = 'D:\Ai_Progs\llama.cpp\build-scratch\bin'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(30)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 20 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
$model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
function Bench($tag) {
  "=== $tag ===" | Out-File $log -Append
  & "$bin\llama-bench.exe" -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
      Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
  "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
}
try {
  $env:PATH = "$dlls;$bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
  Bench "1: HIP build, stock RDNA1 table (nwarps=1 rows=1)"

  "=== 2: ZLUDA build, GENERIC table (nwarps=4 rows=1) ===" | Out-File $log -Append
  $env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
  & 'D:\Ai_Progs\Zluda\run-zluda.cmd' 'D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
      Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
  "exitZLUDA=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append

  Copy-Item "$bin\ggml-hip.dll" (Join-Path $dir 'logs\ggml-hip.rdna1-111.dll') -Force
  "=== 3: patch RDNA1 table -> nwarps=1 rows=2, rebuild ===" | Out-File $log -Append
  powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $dir 'apply_patch.ps1') -Nwarps 1 -Rows 2 2>&1 | Out-File $log -Append
  Copy-Item "$bin\ggml-hip.dll" (Join-Path $dir 'logs\ggml-hip.rdna1-112.dll') -Force

  $env:PATH = "$dlls;$bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
  Bench "4: HIP build, tuned RDNA1 table (nwarps=1 rows=2)"

  if (-not $SkipReplica) {
    $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
    $exe = Join-Path $dir 'q4k_mmvq.exe'
    foreach ($s in @(
        @{ t='token_embd.weight';     n='lm_head     N=256000 K=2048 rows-fix'; only=@('1,1','1,2','2,2'); b=1 },
        @{ t='blk.0.ffn_gate.weight'; n='ffn_gate    N=16384  K=2048 rows-fix'; only=@('1,1','1,2','2,2'); b=1 },
        @{ t='blk.0.attn_q.weight';   n='attn_q/out  N=2048   K=2048 burst16'; only=@('1,1','2,1','4,1'); b=16 },
        @{ t='blk.0.attn_k.weight';   n='attn_k      N=256    K=2048 burst16'; only=@('1,1','2,1','4,1'); b=16 })) {
      "### $($s.n)  tensor=$($s.t)" | Out-File $log -Append
      $a = @('--gguf',$model,'--tensor',$s.t,'--iters','50','--rounds','3','--pause','800','--burst',"$($s.b)")
      foreach ($o in $s.only) { $a += @('--only',$o) }
      & $exe @a 2>&1 | Out-File $log -Append
      "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
    }
  }
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
