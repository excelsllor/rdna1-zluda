# analysis.ps1 -- reproduce the static numbers and the MMV baseline without a GPU.
#
#   powershell -NoProfile -File analysis.ps1
#
# 1) our kernel: build + kd_parse + isa_count2 + loops.py   (= build.ps1 -Static)
# 2) our kernel: dynamic per-(32w*tok) count from the same dump
# 3) MMV baseline: the same counters on the real MMV kernel from the llama.cpp
#    tree.  NOTE: another agent is editing mmvq-q4kt.cu, so the recorded number
#    belongs to the 2026-12-01 22:0x state of that file
#    (template <T,R,NW,MINW,TU>, T=8 -> ILi8ELi1ELi4ELi16ELi1E).

$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Hipcc  = 'D:\Ai_Progs\rocm-sdk\bin\hipcc.exe'
$Llvm   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$LLVMCPP = 'D:\Ai_Progs\llama.cpp'
$env:PATH = "$Llvm;$env:PATH"

if (-not (Test-Path mmq_gfx1010.s)) {
    Write-Host "== building our kernel first"
    powershell -NoProfile -File build.ps1 -Static
}

Write-Host ""
Write-Host "== [2] our kernel, dynamic per-group count (k-block loop + fill iterations)"
foreach ($c in @(
        @('Li16ELi128ELi1ELi0ELi16E', '16'),
        @('Li16ELi256ELi1ELi0ELi16E', '16'),
        @('Li8ELi128ELi1ELi0ELi20E',  '8'))) {
    py -3.11 count_dynamic.py mmq_gfx1010.s --func $c[0] --tokens $c[1]
}

Write-Host ""
Write-Host "== [3] MMV baseline (T=8), same counter"
$src = "$LLVMCPP/ggml/src/ggml-cuda/mmvq-q4kt.cu"
$argl = @(
    '-DGGML_USE_HIP', '-D__HIP_PLATFORM_AMD__=1',
    "-I$LLVMCPP/ggml/src/ggml-hip/..", "-I$LLVMCPP/ggml/src/../include",
    '-isystem', 'D:/Ai_Progs/rocm-sdk/include',
    '-x', 'hip', '-O3', '-DNDEBUG', '-std=gnu++17',
    '-D_CRT_SECURE_NO_WARNINGS', '-D_XOPEN_SOURCE=600',
    '--offload-arch=gfx1010', '--cuda-device-only', '-S', $src, '-o', 'mmv_ref.s'
)
cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" $($argl -join ' ') 2>nul"
if ((Test-Path mmv_ref.s) -and (Select-String -Path mmv_ref.s -Pattern 'ILi8ELi1ELi4ELi16ELi1E' -Quiet)) {
    py -3.11 count_dynamic.py mmv_ref.s --func 'ILi8ELi1ELi4ELi16ELi1E' --tokens 8
    py -3.11 count_dynamic.py mmv_ref.s --func 'ILi16ELi1ELi4ELi6ELi4E' --tokens 16
} else {
    Write-Host "  (mmvq-q4kt.cu did not compile / changed -- another agent is editing it;"
    Write-Host "   the number recorded in RESULTS.md is 61.4 for T=8)"
}

Write-Host ""
Write-Host "== [4] CPU proof"
if (-not (Test-Path cpu_check.exe)) {
    cmd /c "`"$Vcvars`" >nul && `"$Llvm\clang++.exe`" -O2 -std=c++17 -DMMQ_HOST_MODEL cpu_check.cpp -o cpu_check.exe"
}
& .\cpu_check.exe
