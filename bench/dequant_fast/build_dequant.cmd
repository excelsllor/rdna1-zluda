@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64;%PATH%
set CMAKE=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set NINJA=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe
set SRC=D:\Ai_Progs\llama.cpp
set BLD=D:\Ai_Progs\llama.cpp\build-dequant
if not exist "%BLD%\CMakeCache.txt" (
  "%CMAKE%" -S "%SRC%" -B "%BLD%" -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON ^
    -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON ^
    -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe ^
    -DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe ^
    -DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe ^
    -DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe ^
    -DCMAKE_PREFIX_PATH=D:/Ai_Progs/rocm-sdk ^
    -Dhip_DIR=D:/Ai_Progs/rocm-sdk/lib/cmake/hip ^
    -DCMAKE_HIP_ARCHITECTURES=gfx1010 ^
    -DLLAMA_CURL=OFF
  if errorlevel 1 exit /b 1
)
"%NINJA%" -C "%BLD%" llama-bench llama-perplexity test-backend-ops
echo ninja exit=%ERRORLEVEL%
