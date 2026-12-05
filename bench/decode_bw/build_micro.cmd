@echo off
rem Build the standalone pattern microbenchmark (no llama.cpp tree needed).
setlocal
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%PATH%"
cd /d D:\Ai_Progs\Zluda\bench\decode_bw
call D:\Ai_Progs\Zluda\build-env.cmd hipcc -O3 -std=c++17 --offload-arch=gfx1010 -o micro.exe micro.cpp
exit /b %errorlevel%
