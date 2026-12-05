@echo off
rem Run a HIP llama.cpp binary with the environment the measurements assume.
rem
rem Why this exists: two settings decide whether a number is meaningful on this box.
rem
rem 1) ROCBLAS_TENSILE_LIBPATH. Our PATH starts with bin\rocblas.stock, whose <dll_dir>\library
rem    contains ONLY generic *_fallback_* Tensile kernels for gfx1010. Pointing the variable at
rem    the tuned pack is worth 3.2x on fp16 GEMM (633 -> 2040 tok/s on pure Q4_K pp512) and,
rem    through the shipped policy, +106% prefill end to end. It is also what makes the K-quant
rem    and IQ-quant hipBLAS routing correct: without it those types stay on MMQ, because with
rem    fallback kernels hipBLAS is 3.0-3.2x SLOWER. The routing gates on this variable at
rem    runtime, so leaving it unset is safe but slow.
rem    Regression status 2026-12-05: GO -- every op family pass count identical (MUL_MAT
rem    2724/2724, MUL_MAT_ID 1098/1098, CONV_2D 2006/2006, FLASH_ATTN_EXT 4370/4370), 0 verdict
rem    changes, PPL 8.3105 -> 8.3537 (the route change) with a bit-identical rollback.
rem
rem 2) PATH order. D:\Ai_Progs\rocm-sdk\bin\rocblas.stock must come first, otherwise the process
rem    dies with 0xC0000135 (missing DLL).
rem
rem Usage:  run-hip.cmd llama-bench.exe -m model.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2

setlocal
set "ROCM=D:\Ai_Progs\rocm-sdk"
set "BUILD=%BUILD_DIR%"
if not defined BUILD set "BUILD=D:\Ai_Progs\llama.cpp\build-scratch\bin"

set "PATH=%ROCM%\bin\rocblas.stock;%ROCM%\bin;%BUILD%;%PATH%"

if exist "F:\rocm\tensile-tuned\TensileLibrary_lazy_gfx1010.dat" (
    set "ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned"
) else (
    set "ROCBLAS_TENSILE_LIBPATH=%ROCM%\bin\rocblas\library"
)

rem Resolve the executable against the build dir if it is a bare name, then collect the rest
rem of the command line argument by argument so quoting survives.
set "EXE=%~1"
if not exist "%EXE%" if exist "%BUILD%\%EXE%" set "EXE=%BUILD%\%EXE%"
shift
if "%EXE%"=="" ( echo [run-hip] usage: run-hip.cmd ^<exe^> [args...] & exit /b 2 )

set "ARGS="
:collect
if "%~1"=="" goto :launch
set "ARGS=%ARGS% "%~1""
shift
goto :collect

:launch
"%EXE%" %ARGS%
exit /b %errorlevel%
