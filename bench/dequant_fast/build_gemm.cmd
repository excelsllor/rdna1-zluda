@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=D:\Ai_Progs\rocm-sdk\bin;%PATH%
cd /d D:\Ai_Progs\Zluda\bench\dequant_fast
hipcc.exe --offload-arch=gfx1010 -O3 --std=c++17 -o bench_gemm.exe bench_gemm.cpp -lhipblas
echo gemm exit=%ERRORLEVEL%
