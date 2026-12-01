# build.ps1 -- static (device-only) build + analysis of the Q4_K_T MMQ skeleton.
# No GPU, no GPU lock, nothing written outside bench/q4kt_mmq.
#   pwsh -File build.ps1            # compile + analyse every instantiation
#   pwsh -File build.ps1 -Counts    # only re-parse existing dumps

$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Hipcc  = 'D:\Ai_Progs\rocm-sdk\bin\hipcc.exe'
$Llvm   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$KD     = 'D:\Ai_Progs\Zluda\bench\rga_study\kd_parse.py'
$ISA    = 'D:\Ai_Progs\Zluda\bench\isa_qb66\isa_count2.py'
$env:PATH = "$Llvm;$env:PATH"

if (-not $Counts) {
    Write-Host "== device asm"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" --offload-arch=gfx1010 -O3 --cuda-device-only -S mmq_q4kt_skel.cu -o mmq_gfx1010.s"
    Write-Host "== device obj"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" --offload-arch=gfx1010 -O3 --cuda-device-only -c mmq_q4kt_skel.cu -o mmq_dev.o"
    & clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input=mmq_dev.o --output=mmq.hsaco
}

Write-Host ""
Write-Host "== resources / occupancy  (LDS is dynamic here: extern __shared__, so the"
Write-Host "   descriptor shows 0 -- the real budget is in DESIGN.md section 2)"
py -3.11 $KD mmq.hsaco --block 128,256

Write-Host ""
Write-Host "== instructions per (32 weights x 1 token); divisor = 8 groups * M_TILE"
py -3.11 $ISA mmq_gfx1010.s --groups 128 --func 'Li128ELi16ELi256ELi1ELi0ELi0ELi16ELi1E'
py -3.11 $ISA mmq_gfx1010.s --groups 64  --func 'Li128ELi8ELi256ELi1ELi0ELi0ELi20ELi1E'
py -3.11 $ISA mmq_gfx1010.s --groups 128 --func 'Li128ELi16ELi128ELi1ELi0ELi0ELi16ELi1E'
py -3.11 $ISA mmq_gfx1010.s --groups 128 --func 'Li128ELi16ELi256ELi1ELi1ELi0ELi16ELi1E'
py -3.11 $ISA mmq_gfx1010.s --groups 256 --func 'Li128ELi32ELi256ELi1ELi0ELi0ELi12ELi1E'

Write-Host ""
Write-Host "== loop structure of the hot kernel (isa_count2 alone is not enough:"
Write-Host "   the k-block body is fully unrolled and holds the token loop)"
py -3.11 loops.py mmq_gfx1010.s 'Li128ELi16ELi256ELi1ELi0ELi0ELi16ELi1E'

Write-Host ""
Write-Host "== CPU index model (meta round-trip, float64 reference, one-hot probes)"
py -3.11 cpu_model.py
