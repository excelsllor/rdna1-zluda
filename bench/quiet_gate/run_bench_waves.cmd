@echo off
rem Paired A/B of two ggml-hip.dll builds under quiet_gate.
rem The gate sets QUIET_GATE_SIDE=base|cand for every run, so we swap the
rem backend DLL right before launching: base = 6 waves (CSTEP=4, 167 VGPR),
rem cand = 16 waves (CSTEP=1, 64 VGPR).
set "SRC=D:\Ai_Progs\Zluda\.rocmlibs\dlls"
set "DST=D:\Ai_Progs\llama.cpp\build-scratch\bin"
if /I "%QUIET_GATE_SIDE%"=="base" (set "V=ggml-hip-w6.dll") else (set "V=ggml-hip-w16.dll")
copy /Y "%SRC%\%V%" "%DST%\ggml-hip.dll" >nul
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%DST%;%PATH%"
"%DST%\llama-bench.exe" %*
