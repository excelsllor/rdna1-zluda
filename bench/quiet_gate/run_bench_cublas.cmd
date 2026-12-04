@echo off
set "SRC=D:\Ai_Progs\Zluda\.rocmlibs\dlls"
set "DST=D:\Ai_Progs\llama.cpp\build-scratch\bin"
if /I "%QUIET_GATE_SIDE%"=="base" (set "V=ggml-hip-mmq.dll") else (set "V=ggml-hip-cublas.dll")
copy /Y "%SRC%\%V%" "%DST%\ggml-hip.dll" >nul
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%DST%;%PATH%"
"%DST%\llama-bench.exe" %*
