# qwen4_zluda\run_ncmoe40.ps1 -- Qwen4 under ZLUDA at -ncmoe 40 (the value that gets past
# the first-graph hang), first a short pp8/tg4 validation run, then the numbers.
# Each stage takes the GPU lock when free, releases it, never renews.
param([int]$Ncmoe = 40, [int]$Wait = 40)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$model = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$probe = Join-Path $root 'bench\qwen4_zluda\probe'
$exe = 'D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe'

Write-Host "=== stage A: -ncmoe $Ncmoe -p 8 -n 4 ==="
& (Join-Path $root 'bench\qwen4_zluda\run_zluda.ps1') -Exe $exe `
    -Args @('-m', $model, '-ngl', '99', '-ncmoe', "$Ncmoe", '-fa', '0', '-lm', 'mmap', '-p', '8', '-n', '4', '-r', '1') `
    -Tag 'qwen4-zluda' -Wait $Wait -Log (Join-Path $probe "qwen4_pp8_ncmoe${Ncmoe}_b.log")
$a = $LASTEXITCODE
Get-Content (Join-Path $probe "qwen4_pp8_ncmoe${Ncmoe}_b.log") -ErrorAction SilentlyContinue | Select-Object -Last 20
Start-Sleep -Seconds 60

Write-Host "=== stage B: -ncmoe $Ncmoe -p 512 -n 128 ==="
& (Join-Path $root 'bench\qwen4_zluda\run_zluda.ps1') -Exe $exe `
    -Args @('-m', $model, '-ngl', '99', '-ncmoe', "$Ncmoe", '-fa', '0', '-lm', 'mmap', '-p', '512', '-n', '128', '-r', '3') `
    -Tag 'qwen4-zluda' -Wait $Wait -Log (Join-Path $probe "qwen4_pp512_ncmoe${Ncmoe}.log")
$b = $LASTEXITCODE
Get-Content (Join-Path $probe "qwen4_pp512_ncmoe${Ncmoe}.log") -ErrorAction SilentlyContinue | Select-Object -Last 20

Write-Host "=== status: pp8=$a pp512=$b ==="
