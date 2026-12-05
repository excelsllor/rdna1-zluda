@echo off
rem Configure + build build-decode for the decode-bandwidth study.
rem Mirrors build-scratch: hipcc as C and CXX compiler (GGML_HIP drives .cu
rem through the CXX rule with -x hip) and CMAKE_HIP_ARCHITECTURES=gfx1010,
rem which is what makes the CMakeLists forward --offload-arch to hipcc.
setlocal
set "PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%PATH%"
cd /d D:\Ai_Progs\llama.cpp
if not exist build-decode\CMakeCache.txt (
  call D:\Ai_Progs\Zluda\build-env.cmd cmake -S . -B build-decode -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe ^
    -DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe ^
    -DCMAKE_HIP_ARCHITECTURES=gfx1010 ^
    -DGPU_TARGETS=gfx1010 ^
    -DCMAKE_RC_COMPILER="C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/rc.exe" ^
    -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON ^
    -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON ^
    -DCMAKE_PREFIX_PATH=D:/Ai_Progs/rocm-sdk ^
    -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe ^
    -DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe ^
    -DGGML_HIP_MMQ_RDNA1_CFG=pascal_older
  if errorlevel 1 exit /b 1
)
call D:\Ai_Progs\Zluda\build-env.cmd cmake --build build-decode --target llama-bench test-backend-ops -j 8
exit /b %errorlevel%
