@echo off
rem Fast iteration build for RDNA1 work (see EXPERIMENTS_RDNA1.md).
rem Builds only the runtime DLLs needed for testing instead of the full
rem `cargo xtask zip --release` workspace (which builds ~60 packages).
rem
rem Usage:
rem   build-fast.cmd              rebuild nvcuda + ptxas + cublas/cudnn family
rem   build-fast.cmd -p zluda     rebuild one package (args passed to cargo)
rem
rem Rule: iterate with this script; run the full `zip --release` only before
rem recording a result into the journal, so numbers stay comparable.
setlocal
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
  echo [build-fast] vcvars64 failed
  exit /b 1
)
set "PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
set CARGO_TERM_COLOR=never
where mold.exe >nul 2>nul
if not errorlevel 1 (
  echo [build-fast] using mold linker
  set CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=mold.exe
)
if "%~1"=="" (
  cargo build --release -p zluda -p ptxas -p zluda_blas -p zluda_blaslt -p zluda_dnn -p zluda_dnn8 -p zluda_dnn9 -p zluda_fft -p zluda_sparse -p zluda_redirect -p zluda_inject -p cuda_check
) else (
  cargo build --release %*
)
