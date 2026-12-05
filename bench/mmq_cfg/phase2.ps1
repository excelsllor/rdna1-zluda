# Phase 2 GPU block: MoE MUL_MAT_ID microbenchmark, nwarps A/B for ncols==1,
# and the small-batch crossover scan for the types that tied at pp128.
$ErrorActionPreference = "Continue"
$out  = "D:\Ai_Progs\Zluda\bench\mmq_cfg"
$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$gate = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$log2 = "$out\phase2.log"
$owner = (Get-Content $lock -ErrorAction SilentlyContinue | Select-Object -First 1)
if ($owner -and $owner -notmatch '^mmq-cfg') { "LOCK NOT FREE: $owner" | Out-File $log2 -Append -Encoding utf8; exit 9 }
"mmq-cfg $(Get-Date -Format o)" | Out-File $lock -Encoding utf8
"=== phase2 start $(Get-Date -Format o) ===" | Out-File $log2 -Encoding utf8

# --- 1: MoE MUL_MAT_ID (fixed: perf mode, forward slashes) --------------------
"--- moe $(Get-Date -Format T)" | Out-File $log2 -Append -Encoding utf8
$tbo   = "D:/Ai_Progs/Zluda/bench/mmq_cfg/bin-ref/test-backend-ops.exe"
$types = @("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS")
foreach ($side in @("mmq", "cublas")) {
    $envs = ($types | ForEach-Object { "$_=$side" }) -join ","
    $env:GGML_CUDA_MMQ_TYPE_OVERRIDE = $envs
    cmd /c ('"' + $tbo + '" perf -o MUL_MAT_ID -b ROCm0 -p "n_mats=256" > "' + $out + '\moe_' + $side + '.log" 2>&1')
    "override_$side rc=$LASTEXITCODE" | Out-File $log2 -Append -Encoding utf8
}
Remove-Item Env:\GGML_CUDA_MMQ_TYPE_OVERRIDE
"moe done $(Get-Date -Format T)" | Out-File $log2 -Append -Encoding utf8

# --- 2: nwarps A/B (forward-slash paths: quiet_gate shlex-splits extra args) ---
"--- nwarps $(Get-Date -Format T)" | Out-File $log2 -Append -Encoding utf8
$wrap = "$out\run_tg.cmd"
$w4   = "D:/Ai_Progs/Zluda/bench/mmq_cfg/bin-w4/llama-bench.exe"
$w1   = "D:/Ai_Progs/Zluda/bench/mmq_cfg/bin-ref/llama-bench.exe"
$models = @(
    @{ name = "gemma2b-Q4_K_M";      path = "D:/models_llm/gemma-2b-it/gemma-2b-it.Q4_K_M.gguf" },
    @{ name = "gemma-side-cand-Q4_K_T"; path = "D:/models_llm/gemma-side-cand.gguf" }
)
foreach ($m in $models) {
    $l = "$out\tg2_$($m.name).log"
    "=== $($m.name) $(Get-Date -Format o) ===" | Out-File $l -Encoding utf8
    cmd /c ('py -3.11 "' + $gate + '" --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 --progress stderr --report "' + $out + '\rep_tg_' + $m.name + '.json" --base-env "MMQ_MODEL=' + $m.path + '" --cand-env "MMQ_MODEL=' + $m.path + '" --base-args "' + $w4 + '" --cand-args "' + $w1 + '" -- cmd /c "' + $wrap + '" >> "' + $l + '" 2>&1')
    "rc=$LASTEXITCODE" | Out-File $l -Append -Encoding utf8
    Get-Content $l | Select-String -Pattern '^(tg|pp)' | ForEach-Object { "$($m.name)  $($_.Line)" } | Out-File "$out\summary_tg2.txt" -Append -Encoding utf8
}
"nwarps done $(Get-Date -Format T)" | Out-File $log2 -Append -Encoding utf8

# --- 3: small-batch crossover scan -------------------------------------------
"--- smallbatch $(Get-Date -Format T)" | Out-File $log2 -Append -Encoding utf8
$bench = "D:/Ai_Progs/Zluda/bench/mmq_cfg/bin-ref/llama-bench.exe"
foreach ($t in @("Q2_K", "Q4_K", "Q5_K", "Q6_K")) {
    $model = "D:/models_llm/tmp_q/gemma-2b-pure-$t.gguf"
    $l = "$out\small_$t.log"
    "=== $t $(Get-Date -Format o) ===" | Out-File $l -Encoding utf8
    cmd /c ('py -3.11 "' + $gate + '" --rounds 2 --pairs 1 --gpu-max 85 --cpu-max 95 --wait-timeout 600 --progress stderr --report "' + $out + '\rep_small_' + $t + '.json" --base-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=' + $t + '=mmq" --cand-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=' + $t + '=cublas" -- "' + $bench + '" -m "' + $model + '" -ngl 99 -fa 0 -p 9,16,32,64,128 -n 0 -r 2 >> "' + $l + '" 2>&1')
    "rc=$LASTEXITCODE" | Out-File $l -Append -Encoding utf8
    Get-Content $l | Select-String -Pattern '^pp' | ForEach-Object { "$t  $($_.Line)" } | Out-File "$out\summary_small.txt" -Append -Encoding utf8
}
"smallbatch done $(Get-Date -Format T)" | Out-File $log2 -Append -Encoding utf8

Remove-Item $lock -Force -ErrorAction SilentlyContinue
"=== phase2 end $(Get-Date -Format o) lock released ===" | Out-File $log2 -Append -Encoding utf8
