@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;%PATH%
cd /d D:\Ai_Progs\Zluda\bench\dequant_fast
set INC=-I D:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda -I D:/Ai_Progs/llama.cpp/ggml/include -I D:/Ai_Progs/llama.cpp/ggml/src -I D:/Ai_Progs/llama.cpp/include
hipcc.exe --offload-arch=gfx1010 -O3 --std=c++17 -DGGML_USE_HIP %INC% -c isa_probe.cpp -o isa_probe.o
echo obj exit=%ERRORLEVEL%
llvm-objdump.exe -d --arch-name=gfx1010 isa_probe.o > isa_probe.txt
echo dis exit=%ERRORLEVEL%
