# build.ps1 -- static (device-only) build + analysis of the Q4_K_T MoE path.
# No GPU, no GPU lock: hipcc compiles for gfx1010, kd_parse/isa_count2 read the
# code object and the asm.  Everything is written inside bench/q4kt_moe.
#
#   pwsh -File build.ps1            # compile + metrics + CPU proof
#   pwsh -File build.ps1 -Static    # compile + metrics only
#   pwsh -File build.ps1 -Cpu       # CPU proof only
#
# Baselines are measured in the same compile, from the same source text:
#   2D GEMV  mul_mat_vec_q4kt_kernel<4>            (M = 1)
#   2D MMV   mul_mat_vec_q4kt_multi_kernel<8,1,4,16,1>
#   MoE GEMV mul_mat_vec_q4kt_moe_kernel<4>
#   MoE MMV  mul_mat_vec_q4kt_moe_mmv_kernel<4>

param(
    [switch]$Static,
    [switch]$Cpu
)

$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Hipcc  = 'D:\Ai_Progs\rocm-sdk\bin\hipcc.exe'
$Llvm   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$LLVMCPP = 'D:\Ai_Progs\llama.cpp'
$KD     = 'D:\Ai_Progs\Zluda\bench\rga_study\kd_parse.py'
$ISA    = 'D:\Ai_Progs\Zluda\bench\isa_qb66\isa_count2.py'
$env:PATH = "$Llvm;$env:PATH"

$Inc = @(
    '-DGGML_USE_HIP', '-D__HIP_PLATFORM_AMD__=1',
    "-I$LLVMCPP/ggml/src/ggml-cuda", "-I$LLVMCPP/ggml/src", "-I$LLVMCPP/ggml/include",
    '-isystem', 'D:/Ai_Progs/rocm-sdk/include',
    '-x', 'hip', '-O3', '-DNDEBUG', '-std=gnu++17',
    '-D_CRT_SECURE_NO_WARNINGS', '-D_XOPEN_SOURCE=600',
    '--offload-arch=gfx1010'
)

if (-not $Cpu) {
    Write-Host "== device asm"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" $($Inc -join ' ') --cuda-device-only -S mmvq-q4kt.cu -o moe_gfx1010.s 2>&1" | Select-Object -Last 3
    Write-Host "== device obj"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" $($Inc -join ' ') --cuda-device-only -c mmvq-q4kt.cu -o moe_dev.o 2>&1" | Select-Object -Last 3
    & clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input=moe_dev.o --output=moe.hsaco

    py -3.11 $KD moe.hsaco --block 128 --json | Out-File -Encoding utf8 moe_res.json
    Write-Host ""
    Write-Host "== resources (kd_parse on the gfx1010 code object; block = 128)"
    py -3.11 -c @"
import json
d = json.load(open('moe_res.json', encoding='utf-8-sig'))
want = [
    ('2D  GEMV  M=1        ', 'mul_mat_vec_q4kt_kernelILi4E'),
    ('2D  MMV   T=8 R=1    ', 'multi_kernelILi8ELi1ELi4ELi16ELi1E'),
    ('MoE GEMV (q8_1)      ', 'mul_mat_vec_q4kt_moe_kernelILi4E'),
    ('MoE MMV  (f32, T=1)  ', 'mul_mat_vec_q4kt_moe_mmv_kernelILi4E'),
    ('MoE reduce           ', 'reduce_q4kt_moe_kernel'),
]
print('%-22s %6s %6s %6s %7s %7s %6s %s' % ('kernel','VGPR','SGPR','priv','vspill','waves','vgprA','limiter'))
for lbl, sub in want:
    hit = [k for k in d['kernels'] if sub in k['name']]
    if not hit:
        print('%-22s  (not found)' % lbl); continue
    for k in hit:
        o = k['occupancy'].get('128', {})
        print('%-22s %6d %6d %6d %7d %7d %6d %s' % (lbl, k.get('md_vgpr_count',-1), k.get('md_sgpr_count',-1),
              k.get('private_segment_fixed_size',-1), k.get('md_vgpr_spill_count',-1),
              o.get('waves_per_simd',-1), o.get('vgpr_alloc',-1), o.get('limiter')))
"@

    Write-Host ""
    Write-Host "== instructions per k-block body (8 granules), hot loop only"
    foreach ($k in @(
            @('2D  GEMV  M=1      ', 'q4kt_kernelILi4E'),
            @('2D  MMV   T=8 R=1  ', 'multi_kernelILi8ELi1ELi4ELi16ELi1E'),
            @('MoE GEMV            ', 'moe_kernelILi4E'),
            @('MoE MMV             ', 'moe_mmv_kernelILi4E'))) {
        Write-Host ("-- " + $k[0])
        py -3.11 $ISA moe_gfx1010.s --groups 8 --func $k[1]
    }
}

if (-not $Static) {
    Write-Host ""
    Write-Host "== CPU proof (numpy layout + ids selection, no GPU)"
    py -3.11 cpu_model.py
    if ($LASTEXITCODE -ne 0) { Write-Host "CPU PROOF FAILED" }
}
