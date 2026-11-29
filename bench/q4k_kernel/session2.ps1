# B6 / q4k session 2: HIP build (RDNA1 table) end-to-end + corrected replica sweep.
# The HIP binary only starts when the *stock* rocblas.dll (8/22, rocblas.stock) is
# in front of rocm-sdk\bin: rocm-sdk\bin\rocblas.dll is the gfx1010-tuned 5/18 build
# and hipblas.dll (8/22) needs exports it does not have -> 0xC0000139 at load time.
# Usage: powershell -File session2.ps1 [-Tag s2] [-SkipBench]
param([string]$Tag = "s2", [switch]$SkipBench, [int]$Rounds = 3)
$ErrorActionPreference = 'Continue'
$work = 'D:\Ai_Progs\Zluda'
$dir  = Join-Path $work 'bench\q4k_kernel'
$lock = Join-Path $work '.rocmlibs\gpu.lock'
$log  = Join-Path $dir "logs\$Tag.log"
$dlls = Join-Path $dir 'dlls'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$deadline = (Get-Date).AddMinutes(25)
while ((Test-Path $lock) -and ((Get-Date) -lt $deadline)) { Start-Sleep 20 }
if (Test-Path $lock) { "TIMEOUT waiting for gpu.lock" | Out-File $log -Append; exit 2 }
"b6-q4k $Tag pid=$PID $(Get-Date -Format s)" | Out-File $lock
$t0 = Get-Date
try {
  $model = 'D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
  if (-not $SkipBench) {
    "=== HIP build (native, gfx1010, MMVQ_PARAMETERS_RDNA1: nwarps=1 rows=1) ===" | Out-File $log -Append
    $env:PATH = "$dlls;D:\Ai_Progs\llama.cpp\build-scratch\bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
    & 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 |
        Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
    "exitHIP=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
    "=== HIP build, -ctk q8_0 -ctv q8_0 ===" | Out-File $log -Append
    & 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe' -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 2 -ctk q8_0 -ctv q8_0 2>&1 |
        Where-Object { $_ -notmatch '^ggml_cuda_init|^Device |^\s*$' } | Out-File $log -Append
    "exitHIPq8=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  }

  $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH
  $exe = Join-Path $dir 'q4k_mmvq.exe'
  # (a) big shapes: rows>1 candidates now that the reduction is xor-correct
  foreach ($s in @(
      @{ t='token_embd.weight';      n='lm_head      N=256000 K=2048'; only=@('1,1','1,2','2,2','4,4') },
      @{ t='blk.0.ffn_gate.weight';  n='ffn_gate/up  N=16384  K=2048'; only=@('1,1','1,2','2,2','4,4') },
      @{ t='blk.10.ffn_down.weight'; n='ffn_down     N=2048   K=16384'; only=@('1,1','2,1','4,1','8,1','2,2','4,2') })) {
    "### $($s.n)  tensor=$($s.t)" | Out-File $log -Append
    $args = @('--gguf',$model,'--tensor',$s.t,'--iters','60','--rounds',"$Rounds",'--pause','1000')
    foreach ($o in $s.only) { $args += @('--only',$o) }
    & $exe @args 2>&1 | Out-File $log -Append
    "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  }
  # (b) small shapes: burst=16 so host launch latency is amortised
  foreach ($s in @(
      @{ t='blk.0.attn_q.weight';    n='attn_q/out   N=2048   K=2048  burst16'; only=@('1,1','2,1','4,1') },
      @{ t='blk.0.attn_k.weight';    n='attn_k       N=256    K=2048  burst16'; only=@('1,1','2,1','4,1') })) {
    "### $($s.n)  tensor=$($s.t)" | Out-File $log -Append
    $args = @('--gguf',$model,'--tensor',$s.t,'--iters','40','--rounds',"$Rounds",'--pause','800','--burst','16')
    foreach ($o in $s.only) { $args += @('--only',$o) }
    & $exe @args 2>&1 | Out-File $log -Append
    "exit=$LASTEXITCODE  t=$(Get-Date -Format s)" | Out-File $log -Append
  }
  "session seconds = $([math]::Round(((Get-Date)-$t0).TotalSeconds,1))" | Out-File $log -Append
} finally {
  Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
Get-Content $log
