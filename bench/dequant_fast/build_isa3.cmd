@echo off
set PATH=D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;%PATH%
cd /d D:\Ai_Progs\Zluda\bench\dequant_fast
llvm-objdump.exe -d isa_probe.o > isa_probe.txt 2>&1
echo dis exit=%ERRORLEVEL%
