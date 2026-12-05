# build.ps1 -- configure/build D:\Ai_Progs\llama.cpp into build-rdnacfg.
# The MMQ config family for RDNA1 is selected either by -DGGML_HIP_MMQ_RDNA1_CFG=<family> at
# configure time (ggml/src/ggml-hip/CMakeLists.txt) or, for the measurement sweep, by editing
# ggml/src/ggml-cuda/mmq-rdna1-cfg.h and rebuilding with -Inc (no reconfigure).
#   & .\build.ps1 -Family rdna2             # configure + build
#   & .\build.ps1 -Inc                      # build only, no reconfigure (23 TUs after a header edit)
param(
    [string]$Family = 'rdna2',
    [switch]$Inc,
    [int]$Jobs = 10
)
$ErrorActionPreference = 'Continue'
$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Cmake  = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$Tree   = 'D:\Ai_Progs\llama.cpp'
$Build  = "$Tree\build-rdnacfg"

$CfgArgs = @(
    '-DCMAKE_BUILD_TYPE=Release', '-DGGML_HIP=ON', '-DGGML_HIP_MMQ_MFMA=ON',
    '-DGGML_HIP_NO_VMM=ON', '-DGGML_HIP_GRAPHS=ON', '-DGGML_CUDA_FA=ON',
    '-DGGML_CUDA_GRAPHS=ON', '-DGGML_NATIVE=ON',
    '-DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe',
    '-DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe',
    '-DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe',
    '-DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1010',
    "-DGGML_HIP_MMQ_RDNA1_CFG=$Family"
)
$Targets = @('llama-bench', 'test-backend-ops')

# NOTE: ROCM_PATH/HIP_PATH must NOT be set: with them set, hipcc.exe stops deriving the ROCm
# device-library path from its own location and every C++/HIP compile fails with
# "cannot find ROCm device library". The SDK is found through CMAKE_PREFIX_PATH instead.
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;$env:PATH"

$lines = @('@echo off', "call `"$Vcvars`" >nul")
if (-not $Inc) {
    $lines += "`"$Cmake`" -S `"$Tree`" -B `"$Build`" -G Ninja $($CfgArgs -join ' ')"
    $lines += "if errorlevel 1 exit /b 1"
}
$lines += "`"$Cmake`" --build `"$Build`" --target $($Targets -join ' ') -- -j $Jobs"
$lines += "exit /b %errorlevel%"

$batfile = Join-Path $env:TEMP "mmq_rdnacfg_build.bat"
Set-Content -Path $batfile -Value ($lines -join "`r`n") -Encoding ASCII
$mode = 'configure+build'
if ($Inc) { $mode = 'incremental build' }
Write-Host "== $mode, family=$Family"
& cmd /c $batfile 2>&1
exit $LASTEXITCODE
