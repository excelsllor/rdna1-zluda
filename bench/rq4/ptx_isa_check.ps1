# Does PTX have the instruction RQ4's hot loop depends on?
#
# RQ4 needs: half2 x half2 -> float32 accumulate in ONE instruction
# (that is AMD's v_fma_mix_f32, which our HIP GEMV kernel emits 8x per dword).
# This script asks NVIDIA's own assembler whether PTX can express it.
#
# Result on CUDA 11.8 (ptxas 7.8, sm_86):
#   add.rn.f16x2                     ACCEPTED
#   fma.rn.f16x2                     ACCEPTED   (fp16 accumulator)
#   fma.rn.f32                       ACCEPTED   (fp32 operands only)
#   fma.rn.f32.f16x2                 REJECTED   <- "Unexpected instruction types specified for 'fma'"
#
# Consequence: a CUDA/PTX implementation of the RQ4 dot product must convert
# half2 to float first (2 cvt + 2 fma per pair) instead of 1 mixed FMA, which
# breaks the 1.75 ISA/weight budget. RQ4 therefore belongs on the native HIP path.

$ptxas = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\ptxas.exe'
if (-not (Test-Path $ptxas)) { throw "ptxas not found: $ptxas" }

$cases = @(
    @{ n = 'add.rn.f16x2';               a = 'add.rn.f16x2 %r1, %r2, %r3;' },
    @{ n = 'fma.rn.f16x2';               a = 'fma.rn.f16x2 %r1, %r2, %r3, %r4;' },
    @{ n = 'fma.rn.f32';                 a = 'fma.rn.f32 %f1, %f2, %f3, %f4;' },
    @{ n = 'fma.rn.f32.f16x2 (RQ4 mixed)'; a = 'fma.rn.f32.f16x2 %f1, %r2, %r3, %f4;' }
)

$ptx = Join-Path $env:TEMP 'rq4_ptx_probe.ptx'
foreach ($c in $cases) {
    @"
.version 7.8
.target sm_86
.address_size 64

.visible .entry k()
{
    .reg .b32 %r<5>;
    .reg .f32 %f<5>;
    $($c.a)
    ret;
}
"@ | Set-Content -Path $ptx -Encoding ascii
    $out = & $ptxas -arch=sm_86 -o NUL $ptx 2>&1
    $status = if ($LASTEXITCODE -eq 0) { 'ACCEPTED' } else { 'REJECTED: ' + (($out | Select-Object -First 1) -replace '.*error\s*:\s*', '') }
    '{0,-36} {1}' -f $c.n, $status
}
Remove-Item $ptx -Force -ErrorAction SilentlyContinue
