# run_gates.ps1 -- the paired measurement block for the token step.
#   powershell -File run_gates.ps1 -Which pp512        # TSTEP 2 and 4 vs 1, pp512
#   powershell -File run_gates.ps1 -Which pp128        # TSTEP 2 and 4 vs 1, pp128
# Each gate is its own paired window (base TSTEP=1 interleaved with the
# candidate), exactly as .rocmlibs/GPU_PROTOCOL.md asks; the lock is held by the
# caller around the whole block.  Omit --json (the path leaks into argv).
param(
    [ValidateSet('pp512', 'pp128')][string]$Which = 'pp512',
    [int]$Rounds = 2,
    [int]$Pairs = 2,
    [int]$P = 512,
    [int]$WaitTimeout = 600,
    [int[]]$Steps = @(2, 4)
)
$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-tokstep\bin;$env:PATH"
$bench = 'D:\Ai_Progs\llama.cpp\build-tokstep\bin\llama-bench.exe'
$model = 'D:\models_llm\gemma-side-cand.gguf'
$gate = 'D:\Ai_Progs\Zluda\bench\quiet_gate.py'

foreach ($ts in $Steps) {
    $log = Join-Path $here "logs\gate_${Which}_ts1_ts$ts.log"
    Write-Host "===== $Which : TSTEP=1 vs TSTEP=$ts  -> $log"
    $args = @($gate, '--rounds', $Rounds, '--pairs', $Pairs, '--gpu-max', 85, '--cpu-max', 95,
              '--wait-timeout', $WaitTimeout,
              '--base-env', 'GGML_Q4KT_MMQ_TOKSTEP=1', '--cand-env', "GGML_Q4KT_MMQ_TOKSTEP=$ts",
              '--', $bench, '-m', $model, '-ngl', '99', '-fa', '0', '-p', $P, '-n', '128', '-r', '2')
    py -3.11 @args *> $log
    Write-Host "  exit=$LASTEXITCODE"
    Get-Content $log | Select-String -Pattern 'ratio|base |cand |dropped|quiet gate|aborted' | Select-Object -Last 8 |
        ForEach-Object { Write-Host "  $($_.Line)" }
}
