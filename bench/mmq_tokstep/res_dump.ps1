# res_dump.ps1 -- VGPR / SGPR / spill / LDS of every mmq_q4kt_kernel instance,
# from the live tree source.  Same hipcc flags as dump_asm.ps1 (the tree's own),
# but -c so the hsaco carries the kernel descriptor, then kd_parse.py.
# No GPU, no GPU lock.
param(
    [string]$Src = 'D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmq-q4kt.cu',
    [string]$Tag = 'tree'
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Hipcc  = 'D:\Ai_Progs\rocm-sdk\bin\hipcc.exe'
$Llvm   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$KD     = 'D:\Ai_Progs\Zluda\bench\rga_study\kd_parse.py'
$env:PATH = "$Llvm;$env:PATH"

$obj = Join-Path $here "asm\$Tag.o"
$hsaco = Join-Path $here "asm\$Tag.hsaco"
$src = ((Resolve-Path $Src).Path) -replace '\\', '/'
$argl = @(
    '-DGGML_BACKEND_BUILD', '-DGGML_BACKEND_SHARED', '-DGGML_HIP_GRAPHS', '-DGGML_HIP_NO_VMM',
    '-DGGML_SCHED_MAX_COPIES=4', '-DGGML_SHARED', '-DGGML_USE_HIP', '-DUSE_PROF_API=1',
    '-D_CRT_SECURE_NO_WARNINGS', '-D_XOPEN_SOURCE=600', '-D__HIP_PLATFORM_AMD__=1',
    '-ID:/Ai_Progs/llama.cpp/ggml/src/ggml-hip/..',
    '-ID:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda',
    '-ID:/Ai_Progs/llama.cpp/ggml/src/../include',
    '-isystem', 'D:/Ai_Progs/rocm-sdk/include',
    '-x', 'hip', '-O3', '-DNDEBUG', '-std=gnu++17', '-D_DLL', '-D_MT',
    '-include', 'D:/Ai_Progs/llama.cpp/ggml/src/ggml-hip/../ggml-cuda/ggml-cuda-fa-quants.h',
    '--offload-arch=gfx1010', '--cuda-device-only',
    '-o', ($obj -replace '\\', '/'), '-c', $src
)
cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" $($argl -join ' ') 2> `"$here\asm\$Tag.res.log`""
if ($LASTEXITCODE -ne 0) { Write-Host "hipcc failed ($LASTEXITCODE)"; exit 1 }
cmd /c "`"$Llvm\clang-offload-bundler.exe`" --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input=`"$obj`" --output=`"$hsaco`"" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Host "unbundle failed ($LASTEXITCODE)"; exit 1 }
py -3.11 $KD $hsaco --block 128 --json | Out-File -Encoding utf8 (Join-Path $here "asm\$Tag.res.json")
py -3.11 -c @"
import json, re
d = json.load(open(r'$here/asm/$Tag.res.json', encoding='utf-8-sig'))
print('%-34s %5s %5s %6s %7s %5s %-8s %6s' % ('kernel','VGPR','SGPR','priv','vspill','waves','lim','LDS_B'))
lds = {('Li16ELi256E'):16*256*2+16*8, ('Li16ELi128E'):16*128*2+16*4, ('Li8ELi128E'):8*128*2+8*4}
for k in d['kernels']:
    n = k['name']
    if 'reduce' in n:
        continue
    a = re.findall(r'Li(\d+)E', n)
    lbl = '<' + ','.join(a) + '>'
    L = 0
    for pre, v in lds.items():
        if pre in n: L = v
    o = k['occupancy']['128']
    print('%-34s %5d %5d %6d %7d %5d %-8s %6d' % (lbl, k.get('md_vgpr_count',-1), k.get('md_sgpr_count',-1),
          k.get('private_segment_fixed_size',-1), k.get('md_vgpr_spill_count',-1),
          o['waves_per_simd'], o['limiter'], L))
"@
