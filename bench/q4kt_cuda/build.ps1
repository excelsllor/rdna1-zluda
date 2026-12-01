# build.ps1 - static ISA check of the Q4_K_T CUDA port.  No GPU, no lock, no
# runtime: everything below is compilation and counting.
#
#   powershell -File bench\q4kt_cuda\build.ps1
#
# 1. mkpatch.py          HIP kernel -> CUDA port (mmvq-q4kt-cuda.cu) + patch
# 2. clang 22 -> PTX     -target nvptx64 via CUDA mode, sm_86, device only
# 3. ptxas 11.8          PTX -> cubin (proves the PTX is real sm_86) + resources
# 4. count_groups.py     instructions per 32-weight group, same unit both ISAs
#
# WHY NOT nvcc: nvcc 11.8 cannot run on this machine at all (its EDG front-end
# dies on the VS 18 STL even for a file with no #include).  clang's CUDA device
# pass + the real CUDA 11.8 headers produces the same PTX that nvcc would emit
# for this file; ptxas 11.8 accepting it is the check that it is valid sm_86.
#
# SASS is NOT available: CUDA 11.8 on this machine ships no nvdisasm/cuobjdump
# (checked), so the binary-level evidence is ptxas -v (registers / spills /
# smem) rather than a SASS listing.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$llama = if ($args.Count -ge 1) { $args[0] } else { 'D:\Ai_Progs\llama.cpp' }
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8'
$clang = 'C:\Program Files\LLVM\bin\clang.exe'
if (-not (Test-Path $clang)) { $clang = 'D:\Soft\LLVM\bin\clang.exe' }
$ptxas = Join-Path $cuda 'bin\ptxas.exe'
$vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$py = 'py -3.11'

Push-Location $root
try {
    Write-Host '== 1. HIP kernel -> CUDA port + integration patch'
    & py -3.11 mkpatch.py $llama

    Write-Host '== 2. clang -> PTX (sm_86, device only)'
    $cmd = "`"$vcvars`" >nul 2>&1 && `"$clang`" -x cuda --cuda-device-only " +
           "--cuda-path=`"$cuda`" --cuda-gpu-arch=sm_86 -nocudalib -O3 -S -I. " +
           "-o q4kt_sm86.ptx probe.cu"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw 'clang failed' }
    Write-Host "   q4kt_sm86.ptx: $((Get-Item q4kt_sm86.ptx).Length) bytes"

    Write-Host '== 3. ptxas 11.8 -> cubin'
    & $ptxas -arch=sm_86 -v -o q4kt_sm86.cubin q4kt_sm86.ptx 2>&1 |
        Select-String -Pattern 'Compiling entry|Used [0-9]+ registers|spill stores'
    if ($LASTEXITCODE -ne 0) { throw 'ptxas rejected the PTX' }

    Write-Host '== 4. instructions per 32-weight group'
    Write-Host '-- CUDA PTX, decode path (T=2, chunks inlined: the shipped config)'
    & py -3.11 count_groups.py q4kt_sm86.ptx ILi2ELi1ELi4ELi8ELi4 ptx 2
    Write-Host '-- CUDA PTX, prefill path (T=8, chunks inlined: same arithmetic as the shipped rolled loop)'
    & py -3.11 count_groups.py q4kt_sm86.ptx ILi8ELi1ELi4ELi4ELi4 ptx 8
    Write-Host '-- CUDA PTX, T=4'
    & py -3.11 count_groups.py q4kt_sm86.ptx ILi4ELi1ELi4ELi8ELi4 ptx 4
    Write-Host '-- HIP gfx1010 reference (same unit, T=2)'
    $hip = 'D:\Ai_Progs\Zluda\bench\q4kt\regs\dis.txt'
    & py -3.11 count_groups.py $hip multi_kernelILi2E gcn 2
    Write-Host '-- dp4a GEMV (must NOT be the decode path on CUDA)'
    & py -3.11 count_groups.py q4kt_sm86.ptx mul_mat_vec_q4kt_kernelILi4E ptx 1
}
finally {
    Pop-Location
}
