# MoE MUL_MAT_ID microbenchmark (perf mode) after rebuilding test-backend-ops with the
# perf-mode cases.  Two runs: all types forced to MMQ, then all forced to hipBLAS.
$ErrorActionPreference = "Continue"
$out  = "D:\Ai_Progs\Zluda\bench\mmq_cfg"
$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$log  = "$out\moe_stage.log"
$owner = (Get-Content $lock -ErrorAction SilentlyContinue | Select-Object -First 1)
if ($owner -and $owner -notmatch '^mmq-cfg') { "LOCK NOT FREE: $owner" | Out-File $log -Append -Encoding utf8; exit 9 }
"mmq-cfg $(Get-Date -Format o)" | Out-File $lock -Encoding utf8
"=== moe stage $(Get-Date -Format o) ===" | Out-File $log -Encoding utf8

$vcv   = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$ninja = "C:\Users\doman\AppData\Local\Programs\Python\Python311\Scripts\ninja.exe"
cmd /c ('call "' + $vcv + '" >nul && cd /d D:\Ai_Progs\llama.cpp && "' + $ninja + '" -C build-mmqcfg test-backend-ops >> "' + $out + '\stage0_build2.log" 2>&1')
"build rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
Copy-Item "D:\Ai_Progs\llama.cpp\build-mmqcfg\bin\test-backend-ops.exe" "$out\bin-ref\" -Force

$tbo   = "D:/Ai_Progs/Zluda/bench/mmq_cfg/bin-ref/test-backend-ops.exe"
$types = @("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS")
foreach ($side in @("mmq", "cublas")) {
    $envs = ($types | ForEach-Object { "$_=$side" }) -join ","
    $env:GGML_CUDA_MMQ_TYPE_OVERRIDE = $envs
    cmd /c ('"' + $tbo + '" perf -o MUL_MAT_ID -b ROCm0 -p "n_mats=256" > "' + $out + '\moe_' + $side + '.log" 2>&1')
    "override_$side rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
}
Remove-Item Env:\GGML_CUDA_MMQ_TYPE_OVERRIDE
Remove-Item $lock -Force -ErrorAction SilentlyContinue
"=== moe stage end $(Get-Date -Format o) lock released ===" | Out-File $log -Append -Encoding utf8
