# Reproduce the Q4_K_T PTX cost model (no GPU, no CUDA runtime config needed).
#
#   powershell -File bench\zluda_cost\build.ps1
#
# 1. cost.c -> cost_sm86.ptx   (clang -target nvptx64-nvidia-cuda -march=sm_86)
# 2. cost_sm86.ptx -> .cubin   (ptxas 11.8, proof the PTX really is valid sm_86)
# 3. counts                    (isa_count2.py, per 32-weight group)
# 4. ZLUDA dump scan           (scan_zluda_dumps.py, proves the fma.mix fusion)
#
# WHY NOT nvcc: nvcc 11.8 cannot be used on this machine at all. Its EDG
# front-end dies on the VS 18 (14.51) STL even for a file with no #include:
#   yvals_core.h(911): error: static assertion failed with
#     "error STL1002: Unexpected compiler version, expected CUDA 13.2 or newer."
#   type_traits(2470): error: operator may not be a static member function
# -allow-unsupported-compiler and -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH do
# not help; an older MSVC toolset would be needed.  q4kt_cuda.cu is the same
# kernel written with real __half2 intrinsics for that future toolchain; the
# asm-relevant code (cvt.f32.f16 + fma.rn.f32) is identical to cost.c, and
# ptxas accepts cost_sm86.ptx, so the instruction mix below is valid sm_86 PTX.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$clang = 'C:\Program Files\LLVM\bin\clang.exe'
if (-not (Test-Path $clang)) { $clang = 'D:\Soft\LLVM\bin\clang.exe' }
$ptxas = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\ptxas.exe'

Push-Location $root
try {
    Write-Host '== 1. clang -> PTX (sm_86)'
    & $clang -target nvptx64-nvidia-cuda -march=sm_86 `
        -Xclang -target-feature -Xclang +ptx71 -O3 -S -o cost_sm86.ptx cost.c
    if ($LASTEXITCODE -ne 0) { throw 'clang failed' }

    Write-Host '== 2. ptxas validation'
    & $ptxas -arch=sm_86 -o cost_sm86.cubin cost_sm86.ptx
    if ($LASTEXITCODE -ne 0) { throw 'ptxas rejected the PTX' }
    Write-Host '   ptxas: OK'

    Write-Host '== 3. instructions per 32-weight group (PTX, CUDA path)'
    foreach ($f in 'mmv_a', 'mmv_b', 'mmv_c') {
        py -3.11 isa_count2.py cost_sm86.ptx $f
    }

    Write-Host '== 4. reference: HIP kernel, same counter, same unit'
    py -3.11 isa_count2.py ..\rq4\kernel\rq4_mmvq_gfx1010.s 'rq4_mmvqILi2ELi1ELi2' gcn

    Write-Host '== 5. reference: a real ZLUDA dump, same counter'
    $dump = '..\..\.rocmlibs\dumpwgp'
    if (Test-Path $dump) { py -3.11 scan_zluda_dumps.py $dump | Select-Object -First 20 }
}
finally {
    Pop-Location
}
