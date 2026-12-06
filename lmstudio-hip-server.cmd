@echo off
rem Run our HIP llama-server so LM Studio (or anything else) can talk to it as a network endpoint.
rem
rem This is the reliable way to use OUR HIP build from LM Studio: LM Studio has no HIP backend and
rem its runtimes are native addons it compiles itself for CPU/CUDA/Vulkan/Metal, so a truly native
rem HIP runtime cannot be listed. But it can consume an OpenAI-compatible server, and this script
rem starts exactly that with the environment our measurements assume.
rem
rem Usage:  lmstudio-hip-server.cmd <model.gguf> [extra llama-server args]
rem         lmstudio-hip-server.cmd F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf
rem
rem Then in LM Studio:  Developer / My Models -> "Use an external server", URL
rem         http://127.0.0.1:1234/v1   (no API key)
setlocal
set "MODEL=%~1"
if "%MODEL%"=="" ( echo usage: lmstudio-hip-server.cmd ^<model.gguf^> [args...] & exit /b 2 )
shift

set "ROCM=D:\Ai_Progs\rocm-sdk"
set "BUILD=D:\Ai_Progs\llama.cpp\build-scratch\bin"
set "PATH=%ROCM%\bin\rocblas.stock;%ROCM%\bin;%BUILD%;%PATH%"
set "HIP_PATH=%ROCM%"
if exist "F:\rocm\tensile-tuned\TensileLibrary_lazy_gfx1010.dat" (
    set "ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned"
) else (
    set "ROCBLAS_TENSILE_LIBPATH=%ROCM%\bin\rocblas\library"
)

set "ARGS="
:collect
if "%~1"=="" goto :launch
set "ARGS=%ARGS% "%~1""
shift
goto :collect

:launch
echo [hip-server] model: %MODEL%
echo [hip-server] tensile: %ROCBLAS_TENSILE_LIBPATH%
echo [hip-server] endpoint: http://127.0.0.1:1234/v1
"%BUILD%\llama-server.exe" -m "%MODEL%" -ngl 99 -fa 1 -c 4096 --host 127.0.0.1 --port 1234 %ARGS%
