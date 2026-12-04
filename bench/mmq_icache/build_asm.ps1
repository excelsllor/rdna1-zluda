# build_asm.ps1 -- compile mmq-q4kt.cu (device only) to gfx1010 assembly, with a
# chosen variant of mmq-q4kt-common.h, using the include paths of the tree's own
# hipcc rule (from bench/mmq_hookup/static/hipcc.cmd.txt).
#
#   powershell -NoProfile -File build_asm.ps1 -Variant baseline
#   powershell -NoProfile -File build_asm.ps1 -Variant variants/roll-hh -Out roll-hh.s
#
# Nothing is built inside llama.cpp; the GPU is never touched.
param(
    [string]$Variant = "baseline",
    [string]$Source  = "mmq-q4kt.cu",
    [string]$OutName = "",
    [switch]$KeepHeader
)
$ErrorActionPreference = 'Stop'
$here   = Split-Path -Parent $MyInvocation.MyCommand.Path
$outDir = Join-Path $here 'static'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$Vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$Hipcc  = 'D:\Ai_Progs\rocm-sdk\bin\hipcc.exe'
$LLVM   = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
$env:PATH = "$LLVM;$env:PATH"

# variant header -> the name the .cu includes (same directory, so #include "..." wins)
if ($Variant -eq 'baseline') {
    $hdr = Join-Path $here 'baseline-common.h'
} elseif (Test-Path $Variant) {
    $hdr = (Resolve-Path $Variant).Path
} else {
    $hdr = Join-Path $here "variants\$Variant.h"
}
if (-not (Test-Path $hdr)) { throw "no header for variant '$Variant' ($hdr)" }
if (-not $KeepHeader) { Copy-Item -Force $hdr (Join-Path $here 'mmq-q4kt-common.h') }

$tag = [IO.Path]::GetFileNameWithoutExtension((Split-Path -Leaf $Variant))
if (-not $OutName) { $OutName = "$tag.s" }
$asm = Join-Path $outDir $OutName
$src = (Join-Path $here $Source) -replace '\\', '/'
$defs = @(
    '-DGGML_BACKEND_BUILD', '-DGGML_BACKEND_SHARED', '-DGGML_HIP_GRAPHS', '-DGGML_HIP_NO_VMM',
    '-DGGML_SCHED_MAX_COPIES=4', '-DGGML_SHARED', '-DGGML_USE_HIP', '-DUSE_PROF_API=1',
    '-D_CRT_SECURE_NO_WARNINGS', '-D_XOPEN_SOURCE=600', '-D__HIP_PLATFORM_AMD__=1',
    '-ID:/Ai_Progs/llama.cpp/ggml/src/ggml-hip/..',
    '-ID:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda',
    '-ID:/Ai_Progs/llama.cpp/ggml/src/../include',
    '-isystem', 'D:/Ai_Progs/rocm-sdk/include'
)
$argl = @($defs) + @(
    '-x', 'hip', '-O3', '-DNDEBUG', '-std=gnu++17', '-D_DLL', '-D_MT',
    '-include', 'D:/Ai_Progs/llama.cpp/ggml/src/ggml-hip/../ggml-cuda/ggml-cuda-fa-quants.h',
    '--offload-arch=gfx1010', '--cuda-device-only', '-S',
    '-o', $asm, '-c', $src
)
$sw = [Diagnostics.Stopwatch]::StartNew()
$log = Join-Path $outDir "build_$tag.log"
cmd /c "`"$Vcvars`" >nul && `"$Hipcc`" $($argl -join ' ') 2> `"$log`""
$rc = $LASTEXITCODE
$sw.Stop()
"$tag : hipcc exit=$rc  $([math]::Round($sw.Elapsed.TotalSeconds,1)) s  -> $asm"
if ($rc -ne 0) {
    Select-String -Path $log -Pattern 'error|fatal' | Select-Object -First 15 |
        ForEach-Object { Write-Host $_.Line }
}
exit $rc
