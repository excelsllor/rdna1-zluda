# Task 1b: MUL_MAT_ID (MoE expert tensors) MMQ vs dequant+hipBLAS, RDNA1.
# Shape: 256 experts, top-8, 2048x2048 expert matrices, n = 32/128/512 tokens.
# This is the dispatch path a real MoE takes for its expert tensors; the exact type mix of a
# real model is irrelevant for the per-type decision, so one type is forced per run.
$ErrorActionPreference = "Continue"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$out = "D:\Ai_Progs\Zluda\bench\mmq_cfg"
$tbo = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-ref\test-backend-ops.exe"
$types = @("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS")
$filt = 'n_mats=256'

foreach ($side in @("mmq", "cublas")) {
    $envs = ($types | ForEach-Object { "$_=$side" }) -join ","
    $env:GGML_CUDA_MMQ_TYPE_OVERRIDE = $envs
    $log = "$out\moe_$side.log"
    cmd /c ('"' + $tbo + '" perf -o MUL_MAT_ID -b ROCm0 -p "' + $filt + '" > "' + $log + '" 2>&1')
    "override=$envs rc=$LASTEXITCODE" | Out-File "$out\moe_runs.txt" -Append -Encoding utf8
}
"=== moe done ===" | Out-File "$out\moe_runs.txt" -Append -Encoding utf8

