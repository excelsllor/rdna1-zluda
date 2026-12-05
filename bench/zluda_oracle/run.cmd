@echo off
rem Run the differential oracle under ZLUDA.
rem   run.cmd [oracle args...]
rem The repo's own HIP runtime lives in hip\bin; when it is absent (this box has
rem ROCm in D:\Ai_Progs\rocm-sdk) point ZLUDA_HIP_PATH at it.
setlocal
set ROOT=%~dp0..\..
if not defined ZLUDA_HIP_PATH if not exist "%ROOT%\hip\bin\amdhip64_7.dll" set "ZLUDA_HIP_PATH=D:\Ai_Progs\rocm-sdk"
cd /d "%ROOT%"
call run-zluda.cmd venv\Scripts\python.exe bench\zluda_oracle\oracle.py %*
exit /b %errorlevel%
