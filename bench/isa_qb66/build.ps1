# build.ps1 -- reproduce every number in RESULTS.md.  Device-only, no GPU, no
# GPU lock, nothing written outside bench/isa_qb66 (llama.cpp / bench/qb /
# bench/q4kt are only read or copied).
#
#   pwsh -File build.ps1            # everything
#   pwsh -File build.ps1 -Counts    # only re-parse existing dumps
param([switch]$Counts)

$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Hipcc  = 'D:\Ai_Progs\rocm-sdk\bin\hipcc.exe'
$Llvm   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$env:PATH = "$Llvm;$env:PATH"

function Build-Asm([string]$src, [string]$out) {
    Write-Host "== device asm  $src -> $out"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" --offload-arch=gfx1010 -O3 --cuda-device-only -S `"$src`" -o `"$out`""
}

function Build-Hsaco([string]$src, [string]$obj, [string]$hsaco) {
    Write-Host "== device obj  $src -> $obj"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" --offload-arch=gfx1010 -O3 --cuda-device-only -c `"$src`" -o `"$obj`""
    # the .o is a COFF with a bundled amdgcn image; unbundle it
    & clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input=$obj --output=$hsaco
}

if (-not $Counts) {
    # 1. row-major Q4_K (verbatim ggml mmvq) + row-major QB-66u + QB-84
    #    (copied from bench/qb, built here so both use one toolchain)
    Build-Asm  qb_var.cpp qb_var_gfx1010.s
    Build-Hsaco qb_var.cpp qb_var_dev.o rowmajor.hsaco

    # 2. QB-66u-T (new, this task): c32 / q4korder / f16 kernels
    Build-Asm  qb66t.cu qb66t_gfx1010.s
    Build-Hsaco qb66t.cu qb66t_dev.o qb66t.hsaco

    # 3. shipped Q4_K-T: rebuild from llama.cpp (read-only) with the exact
    #    ninja ggml-hip flags; writes into .\q4kt_rebuild\
    cmd /c regscan_q4kt.cmd
    Copy-Item q4kt_rebuild\q4kt.hsaco q4kt.hsaco -Force
    $lto = Get-ChildItem q4kt_rebuild\*.img.lto.s | Select-Object -First 1
    Copy-Item $lto.FullName q4kt.hsaco.s -Force

    # 4. metadata pack/unpack bit-exactness of the new 16-byte record
    py -3.11 check_meta.py
}

# ---- counts -----------------------------------------------------------------
# NOTE the loop divisor: row-major kernels have 4 rows per block body, the
# transposed ones 8 groups (one k-block) per body.
py -3.11 isa_count2.py qb_var_gfx1010.s --func 'q4_K_1ILi4ELi4'        --groups 4
py -3.11 isa_count2.py qb_var_gfx1010.s --func 'qb45_mmvqILi4ELi4ELi0' --groups 4
py -3.11 isa_count2.py qb_var_gfx1010.s --func 'qb45_mmvqILi4ELi4ELi1' --groups 4
py -3.11 isa_count2.py q4kt.hsaco.s     --func 'q4kt_kernelILi4'       --groups 8
py -3.11 isa_count2.py qb66t_gfx1010.s  --groups 8
py -3.11 isa_weighted.py

# ---- registers / LDS / occupancy -------------------------------------------
py -3.11 kd_parse.py rowmajor.hsaco --block 256
py -3.11 kd_parse.py q4kt.hsaco     --block 256
py -3.11 kd_parse.py qb66t.hsaco    --block 256

# ---- per-tensor instruction count and conditional time ----------------------
py -3.11 model.py
