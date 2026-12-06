@echo off
rem Build opbench.exe against build-scratch's ggml (production HIP kernels).
rem Plain host code: clang++ from the ROCm SDK inside the VS environment (for the
rem Windows SDK headers + MSVC import libs). hipcc is NOT used because it adds
rem --hip-link, which drags in the CUDA wrapper headers and breaks host-only C++.
setlocal
set "LL=D:\Ai_Progs\llama.cpp"
set "OUT=D:\Ai_Progs\Zluda\bench\decode_overhead"
call D:\Ai_Progs\Zluda\build-env.cmd cmd /c "cd /d %OUT% && D:\Ai_Progs\rocm-sdk\lib\llvm\bin\clang++.exe -O2 -std=c++17 -I %LL%\ggml\include -I %LL%\include opbench.cpp %LL%\build-scratch\ggml\src\ggml.lib %LL%\build-scratch\ggml\src\ggml-base.lib %LL%\build-scratch\ggml\src\ggml-cpu.lib -o opbench.exe"
exit /b %errorlevel%
