# build.ps1 -- configure + build the tree into D:\Ai_Progs\llama.cpp\build-tokstep
# (never build-scratch / build-cuda; see .rocmlibs/GPU_PROTOCOL.md).
#   powershell -File build.ps1            # configure (if needed) + build our targets
#   powershell -File build.ps1 -Inc       # incremental: build only (after a .cu edit)
#   powershell -File build.ps1 -Cfg       # configure only
param(
    [switch]$Inc,
    [switch]$Cfg,
    [int]$Jobs = 14
)
$ErrorActionPreference = 'Stop'
$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Cmake  = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$Tree   = 'D:\Ai_Progs\llama.cpp'
$Build  = "$Tree\build-tokstep"
$CfgArgs = @(
    '-DCMAKE_BUILD_TYPE=Release', '-DGGML_HIP=ON', '-DGGML_HIP_MMQ_MFMA=ON',
    '-DGGML_HIP_NO_VMM=ON', '-DGGML_HIP_GRAPHS=ON', '-DGGML_CUDA_FA=ON',
    '-DGGML_CUDA_GRAPHS=ON', '-DGGML_NATIVE=ON',
    '-DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe',
    '-DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe',
    # hipcc for both languages + an explicit gfx1010, exactly like build-scratch
    # (without these cmake picks MSVC and c1xx chokes on the HIP headers)
    '-DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe',
    '-DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1010'
)
$Targets = @('llama-bench', 'llama-cli', 'test-backend-ops')

$env:PATH = "D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;$env:PATH"

$joined = $CfgArgs -join ' '
$tgts   = $Targets -join ' '

if (-not $Inc) {
    $bat = '@call "' + $Vcvars + '" >nul' + "`r`n" + '"' + $Cmake + '" -S "' + $Tree + '" -B "' + $Build + '" -G Ninja ' + $joined
    $batfile = Join-Path $env:TEMP 'mmq_tokstep_cfg.bat'
    Set-Content -Path $batfile -Value $bat -Encoding ASCII
    Write-Host '== configure'; Write-Host $bat
    & cmd /c $batfile
    if ($LASTEXITCODE -ne 0) { throw "configure failed ($LASTEXITCODE)" }
    if ($Cfg) { exit 0 }
}

$bat = '@call "' + $Vcvars + '" >nul' + "`r`n" + '"' + $Cmake + '" --build "' + $Build + '" -j ' + $Jobs + ' --target ' + $tgts
$batfile = Join-Path $env:TEMP 'mmq_tokstep_build.bat'
Set-Content -Path $batfile -Value $bat -Encoding ASCII
$sw = [Diagnostics.Stopwatch]::StartNew()
Write-Host '== build'; Write-Host $bat
& cmd /c $batfile
$rc = $LASTEXITCODE
$sw.Stop()
Write-Host "== build exit=$rc  $([math]::Round($sw.Elapsed.TotalMinutes,1)) min"
exit $rc
