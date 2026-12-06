@echo off
rem Run tokid with the HIP environment; BUILD_DIR selects the build's bin for the DLLs.
setlocal
set "BUILD=%BD%"
if defined BD set "BUILD=%BD%\bin"
call D:\Ai_Progs\Zluda\run-hip.cmd "%~dp0tokid.exe" %*
exit /b %errorlevel%
