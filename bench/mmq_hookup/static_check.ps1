# static_check.ps1 -- compile the *patched* MMQ source with the exact command lines
# the tree's own build uses, and read the resources back out of the ISA object.
#
# Nothing is built inside the llama.cpp tree (objects land in bench/mmq_hookup/static),
# the GPU is never touched, and no tree file is written:
#   * the hipcc line is copied from `ninja -C build-scratch -t commands ggml-hip`
#     and only the source/output paths are swapped;
#   * the nvcc line from `ninja -C build-cuda -t commands ggml-cuda` likewise.
#
#   pwsh -NoProfile -File static_check.ps1            # both back ends
#   pwsh -NoProfile -File static_check.ps1 -Hip       # HIP only
#   pwsh -NoProfile -File static_check.ps1 -Cuda      # CUDA only

param(
    [switch]$Hip,
    [switch]$Cuda
)
$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$out  = Join-Path $here 'static'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Set-Location $out

$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Tree   = 'D:\Ai_Progs\llama.cpp'
$Src    = (Join-Path $here 'patch-src\mmq-q4kt.cu') -replace '\\', '/'
$LLVM   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$KD     = 'D:\Ai_Progs\Zluda\bench\rga_study\kd_parse.py'
$env:PATH = "$LLVM;$env:PATH"

if (-not $Hip -and -not $Cuda) { $Hip = $true; $Cuda = $true }

function Get-Rule($build, $target, $needle) {
    $lines = & ninja -C (Join-Path $Tree $build) -t commands $target 2>&1
    $m = $lines | Where-Object { $_ -like "*$needle*" } | Select-Object -First 1
    if (-not $m) { throw "no ninja rule for $needle in $build ($($lines.Count) lines)" }
    return [string]$m
}

function Run-Cmd($cmd, $log) {
    # the ggml headers emit ~600 dllimport warnings per file: keep them in the log
    # and only report errors + the filtered summary
    cmd /c "`"$Vcvars`" >nul && $cmd" *> $log
    $rc = $LASTEXITCODE
    $errs = Select-String -Path $log -Pattern "error|fatal" | Select-Object -First 12
    if ($errs) { $errs | ForEach-Object { Write-Host $_.Line } }
    return $rc
}

# --------------------------------------------------------------------------- HIP
if ($Hip) {
    Write-Host "== HIP (hipcc, gfx1010) -- same command as ninja would use"
    $cmd = Get-Rule 'build-scratch' 'ggml-hip' 'mmvq-q4kt.cu'
    $cmd = $cmd -replace '-MD -MT \S+ -MF \S+ ', ''
    $cmd = $cmd -replace '-o \S+mmvq-q4kt\.cu\.obj', "-o $out/mmq-q4kt.hip.obj"
    $cmd = $cmd -replace ' -c \S+mmvq-q4kt\.cu', " -c $Src"
    # the tree's own dir, so that #include "common.cuh" resolves from patch-src/
    $cmd = $cmd -replace '-ID:/Ai_Progs/llama.cpp/ggml/src/ggml-hip/\.\.',
                        '-ID:/Ai_Progs/llama.cpp/ggml/src/ggml-hip/.. -ID:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda'
    $cmd = $cmd + ' --save-temps'
    $cmd | Out-File -Encoding ascii hipcc.cmd.txt
    $rc = Run-Cmd $cmd (Join-Path $out 'hip_build.log')
    Write-Host "hipcc exit=$rc"

    $devobj = Get-ChildItem -Filter '*hip-amdgcn-amd-amdhsa-gfx1010.o' | Select-Object -First 1
    if ($devobj) {
        cmd /c "`"$LLVM\ld.lld.exe`" -m elf64_amdgpu --shared -o $out/mmq.hsaco `"$($devobj.FullName)`"" 2>&1 | Out-Null
        Write-Host "== resources (kd_parse.py, block 128)"
        py -3.11 $KD mmq.hsaco --block 128
    } else {
        Write-Host "NO DEVICE OBJECT -- see hipcc output above"
    }
}

# -------------------------------------------------------------------------- CUDA
if ($Cuda) {
    Write-Host ""
    Write-Host "== CUDA (nvcc, compute_86 for ZLUDA) -- same command as ninja would use"
    $cmd = Get-Rule 'build-cuda' 'ggml-cuda' 'mmvq-q4kt.cu'
    $cmd = $cmd -replace '-MD -MT \S+ -MF \S+ ', ''
    $cmd = $cmd -replace '-o \S+mmvq-q4kt\.cu\.obj', "-o $out/mmq-q4kt.cuda.obj"
    $cmd = $cmd -replace ' -c \S+mmvq-q4kt\.cu', " -c $Src"
    # the tree's own dir, so that #include "common.cuh" resolves from patch-src/
    $cmd = $cmd -replace '-ID:\\Ai_Progs\\llama\.cpp\\ggml\\src\\ggml-cuda\\\.\.',
                        '-ID:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\.. -ID:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda'
    $cmd = $cmd + ' -Xptxas -v'
    $cmd | Out-File -Encoding ascii nvcc.cmd.txt
    $rc = Run-Cmd $cmd (Join-Path $out 'cuda_build.log')
    Write-Host "nvcc exit=$rc"
    Select-String -Path (Join-Path $out 'cuda_build.log') -Pattern "ptxas info.*Used|Function properties|bytes spill" |
        Select-Object -First 24 | ForEach-Object { Write-Host $_.Line }
}
