# Paired A/B per quant type: MMQ vs dequant+hipBLAS on the *current* tree.
# base = GGML_CUDA_MMQ_TYPE_OVERRIDE=<T>=mmq, cand = <T>=cublas, everything else identical.
# Every run goes through bench/quiet_gate.py (contamination is rejected, not averaged in).
# The GPU lock (D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock) is taken by the caller, not here.
param(
    [string]$BinDir  = "D:\Ai_Progs\llama.cpp\build-policy\bin",
    [string]$OutDir  = "D:\Ai_Progs\Zluda\bench\policy_hardening",
    [string]$Tag     = "table",
    [string]$Prompts = "128,512,2048",
    [string[]]$Types = @("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"),
    [string]$ModelDir = "F:\models_llm\tmp_q",
    [string]$ExtraEnv = ""          # extra env for BOTH sides, e.g. "GGML_Q4KT_MMQ_DOT=0;GGML_CUDA_DEQUANT_FAST=0"
)

$ErrorActionPreference = "Continue"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BinDir;" + $env:Path
$gate  = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$bench = Join-Path $BinDir "llama-bench.exe"
$log   = Join-Path $OutDir "run_$Tag.log"

function Wait-QuietMachine([int]$TimeoutSec = 240) {
    # Protocol: a measurement window needs no clang|hipcc|ninja|cmake and CPU < 20%.
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $cpu = -1.0
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        $procs = @(Get-Process -Name clang, clang++, hipcc, ninja, cmake, lld-link -ErrorAction SilentlyContinue)
        try { $cpu = [double](Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction Stop).CounterSamples[0].CookedValue } catch { $cpu = -1.0 }
        if ($procs.Count -eq 0 -and $cpu -ge 0 -and $cpu -lt 20) {
            return "cpu=$([math]::Round($cpu,1))% compilers=none waited=$([math]::Round($sw.Elapsed.TotalSeconds,0))s"
        }
        Start-Sleep -Seconds 5
    }
    if ($procs.Count -eq 0) { return "DEGRADED cpu=$([math]::Round($cpu,1))% compilers=none waited=$([math]::Round($sw.Elapsed.TotalSeconds,0))s" }; return "TIMEOUT cpu=$([math]::Round($cpu,1))% compilers=$($procs.Count) FAILED"
}

foreach ($t in $Types) {
    $model = Join-Path $ModelDir "gemma-2b-pure-$t.gguf"
    if (-not (Test-Path $model)) { "MISSING $model" | Tee-Object -FilePath $log -Append; continue }

    $rep = Join-Path $OutDir "rep_${Tag}_$t.json"
    $lg  = Join-Path $OutDir "run_${Tag}_$t.log"
    $envBase = "GGML_CUDA_MMQ_TYPE_OVERRIDE=$t=mmq"
    $envCand = "GGML_CUDA_MMQ_TYPE_OVERRIDE=$t=cublas"
    if ($ExtraEnv -ne "") {
        $envBase = "$envBase;$ExtraEnv"
        $envCand = "$envCand;$ExtraEnv"
    }

    $cond = Wait-QuietMachine
    "=== $t  start=$(Get-Date -Format o)  window=$cond ===" | Tee-Object -FilePath $lg
    "=== $t  $cond" | Out-File -FilePath $log -Append -Encoding utf8

    $cmd = 'py -3.11 "' + $gate + '" --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 --progress stderr' +
           ' --report "' + $rep + '"' +
           ' --base-env "' + $envBase + '" --cand-env "' + $envCand + '"' +
           ' -- "' + $bench + '" -m "' + $model + '" -ngl 99 -fa 0 -p ' + $Prompts + ' -n 0 -r 2'
    cmd /c $cmd 2>&1 | Tee-Object -FilePath $lg -Append
    $rc = $LASTEXITCODE
    $cond2 = Wait-QuietMachine
    "=== $t done rc=$rc  $(Get-Date -Format o)  window_end=$cond2 ===" | Tee-Object -FilePath $lg -Append
    "=== $t rc=$rc window_start=[$cond] window_end=[$cond2]" | Out-File -FilePath $log -Append -Encoding utf8
}
"=== $Tag finished $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8

