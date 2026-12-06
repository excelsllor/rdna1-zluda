@echo off
rem Start our HIP llama.cpp server with its built-in chat UI, so the model runs on OUR build.
rem
rem This is the answer to "LM Studio cannot list our runtime": llama.cpp ships a full chat web UI
rem inside llama-server, so the GUI and the runtime come from the same binary -- nothing to plug in.
rem Open http://127.0.0.1:8080 after it starts (the script opens it for you).
rem
rem Usage:
rem   chat-hip.cmd <model.gguf> [extra llama-server args]
rem   chat-hip.cmd                        (prints this help)
setlocal
set "MODEL=%~1"
if "%MODEL%"=="" (
    echo.
    echo   usage: chat-hip.cmd ^<model.gguf^> [extra args]
    echo.
    echo   examples:
    echo     chat-hip.cmd D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf
    echo     chat-hip.cmd F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf -ncmoe 28 -c 32768 -ctk q4_0 -ctv q4_0
    echo.
    echo   Qwen4 has its own preset:  chat-qwen4.cmd
    exit /b 2
)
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
echo [chat] model   : %MODEL%
echo [chat] tensile : %ROCBLAS_TENSILE_LIBPATH%
echo [chat] UI      : http://127.0.0.1:8080
start "" http://127.0.0.1:8080
"D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe" -m "%MODEL%" -ngl 99 -fa 1 -c 4096 --ui --host 127.0.0.1 --port 8080 %ARGS%
