@echo off
setlocal
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
if exist "%VS%\VC\Auxiliary\Build\vcvars64.bat" call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

set "HIP_PATH=D:\Ai_Progs\rocm-sdk"
set "HIP_VISIBLE_DEVICES=0"
set "ZLUDA_CC=8.6"
set "TRITON_PTXAS_PATH=D:\Ai_Progs\Zluda\target\release\ptxas.exe"
set "TRITON_CACHE_DIR=D:\Ai_Progs\Zluda\.triton_cache"
set "TORCHINDUCTOR_CACHE_DIR=D:\Ai_Progs\Zluda\.inductor_cache"
set "PATH=D:\Ai_Progs\Zluda\target\release;D:\Ai_Progs\rocm-sdk\bin;%PATH%"

"D:\Ai_Progs\Zluda\target\release\zluda.exe" -- %*
