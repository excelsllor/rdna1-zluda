# zluda_gaps/probe_qwen4.ps1 -- run Qwen4 (UD-Q2_K_XL, 2 shards) under ZLUDA with
# the kernel-name diagnostic build of nvcuda.dll and full module dumps.
#
# Purpose: the "MUL_MAT failed / named symbol not found" blocker. ZLUDA's
# ModuleMutable::get_function now prints the mangled name of the kernel that is
# missing from the translated module, so one run names the gap exactly.
#
# GPU lock: this script does NOT take the lock itself; the caller must hold it.
param(
    [int]$PP = 8,
    [int]$TG = 4,
    [int]$Ncmoe = 30
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$model = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
if (-not (Test-Path $model)) { Write-Host "ABORT: $model missing"; exit 2 }

$dump = Join-Path $root 'bench\zluda_gaps\probe\dumps_qwen4'
if (Test-Path $dump) { Remove-Item $dump -Recurse -Force }
New-Item -ItemType Directory -Path $dump | Out-Null

$env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:ZLUDA_DUMP_DIR = $dump
$env:HIP_VISIBLE_DEVICES = '0'
$env:PATH = "$root\target\release;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-cuda\bin;$env:PATH"

$log = Join-Path $root 'bench\zluda_gaps\probe\qwen4_zluda.log'
& "$root\target\release\zluda.exe" -- `
    D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe `
    -m $model -ngl 99 -ncmoe $Ncmoe -lm none -fa 0 -p $PP -n $TG -r 1 2>&1 |
    Tee-Object -FilePath $log
Write-Host "[probe] exit=$LASTEXITCODE  log=$log  dumps=$dump"
