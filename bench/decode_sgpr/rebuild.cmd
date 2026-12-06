@echo off
rem Rebuild only what this study needs (llama-cli pulls tools/server, which fails
rem on a clang/MSVC mangled-name clash that predates this work).
setlocal
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%PATH%"
cd /d D:\Ai_Progs\llama.cpp
call D:\Ai_Progs\Zluda\build-env.cmd cmake --build build-decode2 --target llama-bench test-backend-ops -j 8
exit /b %errorlevel%
