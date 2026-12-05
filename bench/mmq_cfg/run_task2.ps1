# Task 2: nwarps A/B for RDNA1 ncols_dst == 1.
#   base = bin-w4  (MMVQ_PARAMETERS_RDNA1, ncols_dst==1 -> 4 warps; pre-PR-32389 value)
#   cand = bin-ref (-> 1 warp; what this tree ships today)
# Identical sources otherwise, so the pair isolates nwarps only.
$ErrorActionPreference = "Continue"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$gate = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$out  = "D:\Ai_Progs\Zluda\bench\mmq_cfg"
$wrap = "$out\run_tg.cmd"
$w4   = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-w4\llama-bench.exe"
$w1   = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-ref\llama-bench.exe"

$models = @(
    @{ name = "gemma2b-Q4_K_M"; path = "D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf" },
    @{ name = "gemma-side-cand-Q4_K_T"; path = "D:\models_llm\gemma-side-cand.gguf" }
)

foreach ($m in $models) {
    $log = "$out\tg2_$($m.name).log"
    "=== $($m.name)  $(Get-Date -Format o) ===" | Out-File $log -Encoding utf8
    cmd /c ('py -3.11 "' + $gate + '" --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 --progress stderr --report "' + $out + '\rep_tg_' + $m.name + '.json" --base-env "MMQ_MODEL=' + $m.path + '" --cand-env "MMQ_MODEL=' + $m.path + '" --base-args "' + $w4 + '" --cand-args "' + $w1 + '" -- cmd /c "' + $wrap + '" >> "' + $log + '" 2>&1')
    "rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Get-Content $log | Select-String -Pattern '^(tg|pp)' | ForEach-Object { "$($m.name)  $($_.Line)" } | Tee-Object -FilePath "$out\summary_tg2.txt" -Append
}
"=== task2 done ===" | Out-File "$out\run_tg2.log" -Append -Encoding utf8


