@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64;%PATH%
set CMAKE=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set NINJA=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe
"%CMAKE%" -S D:\Ai_Progs\llama.cpp -B D:\Ai_Progs\llama.cpp\build-dequant > reconfig3.log 2>&1
echo cfg=%ERRORLEVEL% >> reconfig3.log
"%NINJA%" -C D:\Ai_Progs\llama.cpp\build-dequant llama-bench llama-perplexity test-backend-ops > build3.log 2>&1
echo ninja=%ERRORLEVEL% >> build3.log
