@echo off
rem Second lint batch: the matvec/matmul dispatch TUs (kernels are instantiated
rem inside these .cu files, not in template-instances).
setlocal enabledelayedexpansion
set "ROOT=D:\Ai_Progs\Zluda"
set "OUT=%ROOT%\bench\zluda_gaps\probe\ptx"
if not exist "%OUT%" mkdir "%OUT%"

for %%T in (
  mmvq.cu
  mmq.cu
  mmvq-q4kt.cu
  mmq-q4kt.cu
  mmid.cu
  mmvf.cu
) do (
  set "NAME=%%~nT"
  echo === !NAME!
  call "%ROOT%\bench\zluda_gaps\ptx_of_tu.cmd" "%%T" "%OUT%\!NAME!.ptx" || echo [batch2] nvcc failed for %%T
  "%ROOT%\target\release\examples\ptx_lint.exe" "%OUT%\!NAME!.ptx" 2>&1
)
echo [batch2] done
