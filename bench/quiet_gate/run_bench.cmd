@echo off
rem Wrapper for quiet_gate: sets the native-HIP environment itself, because the
rem gate spawns the command without inheriting the caller's PATH.
rem   - rocblas.stock first: the tuned rocblas.dll is ABI-incompatible with the
rem     installed hipblas.dll, which makes llama-bench die with 0xC0000139
rem     before it even prints --help.
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;%PATH%"
"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe" %*
