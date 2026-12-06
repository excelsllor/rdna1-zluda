@echo off
REM incremental build of build-fusion: bench + backend tests only
cd /d D:\Ai_Progs\llama.cpp
cmake --build build-fusion --target llama-bench test-backend-ops -j 7
