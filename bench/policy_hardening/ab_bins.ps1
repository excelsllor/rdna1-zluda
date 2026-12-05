# Paired A/B of two *binaries* in one window: the frozen morning build (bin-ref, taken before
# the dot16 / tokstep / dequant-fast / rdna1-config work) against the current tree.
# This is the only way to separate "the code got faster" from "the morning numbers were taken
# while the box was compiling": both sides run in the same quiet window, same model, same args.
#   base = old binary, cand = new binary  (ratio = new/old, > 1 means the new code is faster)
# quiet_gate substitutes %side% in the command, so each side runs its own copy of llama-bench
# next to its own DLLs.
# The GPU lock is taken by the caller, not here.
param(
    [string]$StageDir = "D:\Ai_Progs\Zluda\bench\policy_hardening\bins",
    [string]$OldBin   = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-ref",
    [string]$NewBin   = "D:\Ai_Progs\llama.cpp\build-policy\bin",
    [string]$OutDir   = "D:\Ai_Progs\Zluda\bench\policy_hardening",
    [string]$Tag      = "bins",
    [string]$Prompts  = "512",
    [string[]]$Types  = @("Q2_K", "Q4_K"),
    [string]$ModelDir = "F:\models_llm\tmp_q",
    [string]$Route    = "mmq",        # mmq | cublas | both
    [string]$EnvOld   = "",           # extra env for the old side
    [string]$EnvNew   = ""            # extra env for the new side
)

$ErrorActionPreference = "Continue"
# ROCm runtime only: deliberately NOT the bin dir of either side, so each side loads the DLLs
# that sit next to its own llama-bench.exe (Windows searches the exe's directory first).
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$gate = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$log  = Join-Path $OutDir "run_$Tag.log"

$dlls = @("llama-bench.exe", "llama-bench-impl.dll", "llama.dll", "llama-common.dll",
          "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-hip.dll")
foreach ($pair in @(@("old", $OldBin), @("new", $NewBin))) {
    $dst = Join-Path $StageDir $pair[0]
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    foreach ($f in $dlls) {
        $src = Join-Path $pair[1] $f
        if (-not (Test-Path $src)) { throw "missing $src" }
        Copy-Item -Force $src $dst
    }
}

function Wait-QuietMachine([int]$TimeoutSec = 240) {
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

$routes = if ($Route -eq "both") { @("mmq", "cublas") } else { @($Route) }
$bench  = Join-Path $StageDir "%side%\llama-bench.exe"

foreach ($t in $Types) {
    $model = Join-Path $ModelDir "gemma-2b-pure-$t.gguf"
    if (-not (Test-Path $model)) { "MISSING $model" | Tee-Object -FilePath $log -Append; continue }
    foreach ($r in $routes) {
        $suffix = "${t}_$r"
        $rep = Join-Path $OutDir "rep_${Tag}_$suffix.json"
        $lg  = Join-Path $OutDir "run_${Tag}_$suffix.log"
        $envB = "GGML_CUDA_MMQ_TYPE_OVERRIDE=$t=$r"
        $envC = "GGML_CUDA_MMQ_TYPE_OVERRIDE=$t=$r"
        if ($EnvOld -ne "") { $envB = "$envB;$EnvOld" }
        if ($EnvNew -ne "") { $envC = "$envC;$EnvNew" }

        $cond = Wait-QuietMachine
        "=== $suffix  start=$(Get-Date -Format o)  window=$cond ===" | Tee-Object -FilePath $lg
        "=== $suffix  $cond" | Out-File -FilePath $log -Append -Encoding utf8

        $cmd = 'py -3.11 "' + $gate + '" --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 --progress stderr' +
               ' --report "' + $rep + '" --base-tag old --cand-tag new' +
               ' --base-env "' + $envB + '" --cand-env "' + $envC + '"' +
               ' -- "' + $bench + '" -m "' + $model + '" -ngl 99 -fa 0 -p ' + $Prompts + ' -n 0 -r 2'
        cmd /c $cmd 2>&1 | Tee-Object -FilePath $lg -Append
        $rc = $LASTEXITCODE
        $cond2 = Wait-QuietMachine
        "=== $suffix done rc=$rc  $(Get-Date -Format o)  window_end=$cond2 ===" | Tee-Object -FilePath $lg -Append
        "=== $suffix rc=$rc window_start=[$cond] window_end=[$cond2]" | Out-File -FilePath $log -Append -Encoding utf8
    }
}
"=== $Tag finished $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8

