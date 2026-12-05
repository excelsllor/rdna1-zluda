# qwen4_zluda\pair.ps1 -- one side of a paired ZLUDA-vs-HIP llama-bench comparison.
#
# quiet_gate.py substitutes its side tag into the command line, so this script
# takes the side name first and dispatches:
#   zluda -> D:\Ai_Progs\Zluda\target\release\zluda.exe -- <build-cuda>\llama-bench.exe
#   hip   -> <build-scratch>\llama-bench.exe (native ROCm, untouched production build)
#
# Usage (normally through quiet_gate.py, tag substituted for %SIDE%):
#   pair.ps1 <zluda|hip> -m <model.gguf> -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 512 -n 128
param(
    [Parameter(Position = 0)][string]$Side,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$llama = 'D:\Ai_Progs\llama.cpp'

switch ($Side) {
    'zluda' {
        $env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
        $env:ZLUDA_CC = '8.6'
        $env:HIP_VISIBLE_DEVICES = '0'
        $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
        $env:PATH = "$root\target\release;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$llama\build-cuda\bin;$env:PATH"
        & "$root\target\release\zluda.exe" -- "$llama\build-cuda\bin\llama-bench.exe" @Rest
    }
    'hip' {
        $env:HIP_VISIBLE_DEVICES = '0'
        $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
        $env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$llama\build-scratch\bin;$env:PATH"
        & "$llama\build-scratch\bin\llama-bench.exe" @Rest
    }
    default {
        Write-Host "pair.ps1: unknown side '$Side' (expected zluda or hip)"
        exit 2
    }
}
exit $LASTEXITCODE
