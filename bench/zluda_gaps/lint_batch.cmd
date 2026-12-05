@echo off
rem Compile a batch of ggml-cuda TUs to PTX and lint each with ptx_lint.
rem Prints one line per TU: how many kernels would be dropped by ZLUDA's
rem release-mode PTX parser (see ptx_parser/examples/ptx_lint.rs).
setlocal enabledelayedexpansion
set "ROOT=D:\Ai_Progs\Zluda"
set "OUT=%ROOT%\bench\zluda_gaps\probe\ptx"
if not exist "%OUT%" mkdir "%OUT%"

for %%T in (
  template-instances\mmq-instance-q4_k.cu
  template-instances\mmq-instance-q5_k.cu
  template-instances\mmq-instance-q6_k.cu
  template-instances\mmq-instance-iq4_xs.cu
  template-instances\mmq-instance-q8_0.cu
  template-instances\mmq-instance-iq2_xs.cu
  template-instances\mmq-instance-q2_k.cu
  template-instances\mmq-instance-q3_k.cu
  mmid.cu
  mmvf.cu
  mmf.cu
  gated-delta-net-mma.cu
  lightning-indexer.cu
  top-k.cu
  ssm-conv.cu
  dsv4-hc.cu
  set-rows.cu
  cumsum.cu
  fwht.cu
  conv-transpose-1d.cu
) do (
  set "NAME=%%~nT"
  echo === !NAME!
  call "%ROOT%\bench\zluda_gaps\ptx_of_tu.cmd" "%%T" "%OUT%\!NAME!.ptx" || echo [batch] nvcc failed for %%T
  "%ROOT%\target\release\examples\ptx_lint.exe" "%OUT%\!NAME!.ptx" 2>&1
)
echo [batch] done
