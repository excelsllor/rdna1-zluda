# qwen4_zluda\run_next.ps1 -- unattended queue for the remaining acceptance work:
#   1. strided 2D-copy probe (validates cuMemcpy2DAsync_v2 / copy_2d_rows)
#   2. correctness oracle (17/17, then --defect exit 2)
#   3. Qwen4 under ZLUDA, the task's config: -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 8 -n 4
# Each stage takes the GPU lock only when free, releases it, never renews.
param(
    [int]$Ncmoe = 30,
    [int]$PP = 8,
    [int]$TG = 4
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$model = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$probe = Join-Path $root 'bench\qwen4_zluda\probe'

Write-Host '=== 1/3 strided 2D copy probe ==='
& (Join-Path $root 'bench\qwen4_zluda\run_probe.ps1') -Exe (Join-Path $probe 'probe_cpy2d.exe') -Tag qwen4-probe -Wait 40 *>&1 |
    Tee-Object -FilePath (Join-Path $probe 'probe_cpy2d.log')
$cpy = $LASTEXITCODE
Start-Sleep -Seconds 60

Write-Host '=== 2/3 oracle ==='
& (Join-Path $root 'bench\qwen4_zluda\run_oracle.ps1') -Tag qwen4-oracle -Wait 40 *>&1 |
    Tee-Object -FilePath (Join-Path $probe 'oracle_run.out.log') | Select-Object -Last 4
$oracle = $LASTEXITCODE
Start-Sleep -Seconds 60

Write-Host "=== 3/3 Qwen4 -ncmoe $Ncmoe -p $PP -n $TG ==="
& (Join-Path $root 'bench\qwen4_zluda\run_zluda.ps1') -Exe 'D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe' `
    -Args @('-m', $model, '-ngl', '99', '-ncmoe', "$Ncmoe", '-fa', '0', '-lm', 'mmap', '-p', "$PP", '-n', "$TG", '-r', '1') `
    -Tag 'qwen4-zluda' -Wait 40 -Log (Join-Path $probe "qwen4_pp${PP}_ncmoe${Ncmoe}.log")
$bench = $LASTEXITCODE

Write-Host '=== Qwen4 log tail ==='
Get-Content (Join-Path $probe "qwen4_pp${PP}_ncmoe${Ncmoe}.log") -ErrorAction SilentlyContinue | Select-Object -Last 25
Write-Host "=== status: cpy=$cpy oracle=$oracle bench=$bench ==="
