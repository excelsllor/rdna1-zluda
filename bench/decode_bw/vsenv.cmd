@echo off
setlocal
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%PATH%"
cd /d D:\Ai_Progs\Zluda\bench\decode_bw
call D:\Ai_Progs\Zluda\build-env.cmd %*
exit /b %errorlevel%
