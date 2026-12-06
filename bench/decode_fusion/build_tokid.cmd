@echo off
rem Build tokid.exe against build-fusion (the fusion build) -- host-only C++, no hipcc.
setlocal
set "LL=D:\Ai_Progs\llama.cpp"
set "OUT=D:\Ai_Progs\Zluda\bench\decode_fusion"
set "BD=%1"
if "%BD%"=="" set "BD=build-fusion"
call D:\Ai_Progs\Zluda\build-env.cmd cmd /c "cd /d %OUT% && D:\Ai_Progs\rocm-sdk\lib\llvm\bin\clang++.exe -O2 -std=c++17 -Wno-deprecated-declarations -I %LL%\include -I %LL%\ggml\include tokid.cpp %LL%\%BD%\src\llama.lib %LL%\%BD%\ggml\src\ggml.lib %LL%\%BD%\ggml\src\ggml-base.lib %LL%\%BD%\ggml\src\ggml-cpu.lib -o tokid.exe"
exit /b %errorlevel%
