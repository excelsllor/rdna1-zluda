@echo off
rem Build the standalone T=8 MMV runner in the three configurations we compare.
rem   build.cmd
rem Produces mv64_w32.exe, mv64_w64.exe, mv64_w64fix.exe in this directory.
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set HIPCC=D:\Ai_Progs\rocm-sdk\bin\hipcc.exe

%HIPCC% -O3 -std=c++17 --offload-arch=gfx1010 -DQ4KT_WAVE_FIX=0 mv64.cu -o mv64_w32.exe
if errorlevel 1 goto :fail
%HIPCC% -O3 -std=c++17 --offload-arch=gfx1010 -mwavefrontsize64 -DQ4KT_WAVE_FIX=0 mv64.cu -o mv64_w64.exe
if errorlevel 1 goto :fail
%HIPCC% -O3 -std=c++17 --offload-arch=gfx1010 -mwavefrontsize64 -DQ4KT_WAVE_FIX=1 mv64.cu -o mv64_w64fix.exe
if errorlevel 1 goto :fail
echo BUILD OK
exit /b 0
:fail
echo BUILD FAILED
exit /b 1
