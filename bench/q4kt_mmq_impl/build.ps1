# build.ps1 -- static (device-only) build + analysis of the Q4_K_T MMQ kernel.
# No GPU, no GPU lock, nothing written outside bench/q4kt_mmq_impl.
#   pwsh -File build.ps1            # compile, analyse, then run the CPU proof
#   pwsh -File build.ps1 -Static    # compile + analyse only
#   pwsh -File build.ps1 -Cpu       # CPU proof only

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
$Clang  = "$Llvm\clang++.exe"
$KD     = 'D:\Ai_Progs\Zluda\bench\rga_study\kd_parse.py'
$ISA    = 'D:\Ai_Progs\Zluda\bench\isa_qb66\isa_count2.py'
$LOOPS  = 'D:\Ai_Progs\Zluda\bench\q4kt_mmq\loops.py'
$env:PATH = "$Llvm;$env:PATH"

# instantiations: "<label>|<mangled suffix>|<groups per k-block body>"
$Insts = @(
    @('main    <128,16,128,R1,SPLIT=0,W16>', 'Li16ELi128ELi1ELi0ELi16E', '128'),
    @('alt     <128,16,256,R1,SPLIT=0,W16>', 'Li16ELi256ELi1ELi0ELi16E', '128'),
    @('safe    <128, 8,128,R1,SPLIT=0,W20>', 'Li8ELi128ELi1ELi0ELi20E',  '64'),
    @('split-K <128,16,128,R1,SPLIT=1,W16>', 'Li16ELi128ELi1ELi1ELi16E', '128')
)

if (-not $Cpu) {
    Write-Host "== device asm"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" --offload-arch=gfx1010 -O3 --cuda-device-only -DMMQ_DEVICE_BUILD -S mmq_q4kt.cu -o mmq_gfx1010.s"
    Write-Host "== device obj"
    cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" --offload-arch=gfx1010 -O3 --cuda-device-only -DMMQ_DEVICE_BUILD -c mmq_q4kt.cu -o mmq_dev.o"
    & clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input=mmq_dev.o --output=mmq.hsaco

    Write-Host ""
    Write-Host "== resources / occupancy  (LDS is dynamic: extern __shared__, so the"
    Write-Host "   descriptor shows 0 -- real LDS is in the table below)"
    py -3.11 $KD mmq.hsaco --block 128 --json | Out-File -Encoding utf8 mmq_res.json

    py -3.11 -c @"
import json, re
d = json.load(open('mmq_res.json', encoding='utf-8-sig'))
print('%-22s %5s %5s %7s %7s %5s %-6s %6s' % ('kernel', 'VGPR', 'SGPR', 'priv', 'vspill', 'waves', 'lim', 'LDS_B'))
lds = {'Li16ELi128E': 16*128*2+16*4, 'Li16ELi256E': 16*256*2+16*8, 'Li8ELi128E': 8*128*2+8*4, 'Li8ELi256E': 8*256*2+8*8}
for k in d['kernels']:
    n = k['name']
    if 'reduce' in n:
        lbl = 'reduce'
    else:
        a = re.findall(r'Li(\d+)E', n)
        lbl = '<' + ','.join(a) + '>'
    L = 0
    for pre, v in lds.items():
        if pre in n: L = v
    o = k['occupancy']['128']
    print('%-22s %5d %5d %7d %7d %5d %-6s %6d' % (lbl, k.get('md_vgpr_count', -1), k.get('md_sgpr_count', -1),
          k.get('private_segment_fixed_size', -1), k.get('md_vgpr_spill_count', -1),
          o['waves_per_simd'], o['limiter'], L))
"@

    Write-Host ""
    Write-Host "== instructions per (32 weights x 1 token); divisor = 8 groups * M_TILE"
    foreach ($i in $Insts) {
        py -3.11 $ISA mmq_gfx1010.s --groups $i[2] --func $i[1]
    }

    Write-Host ""
    Write-Host "== loop structure (which loops survived unrolling)"
    py -3.11 $LOOPS mmq_gfx1010.s $Insts[0][1]
}

if (-not $Static) {
    Write-Host ""
    Write-Host "== CPU proof (same block body, no GPU)"
    cmd /c "`"$Vcvars`" >nul && `"$Clang`" -O2 -std=c++17 -DMMQ_HOST_MODEL cpu_check.cpp -o cpu_check.exe"
    if ($LASTEXITCODE -eq 0) { & .\cpu_check.exe }
}
