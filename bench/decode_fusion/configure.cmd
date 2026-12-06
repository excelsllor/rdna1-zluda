@echo off
REM configure build-fusion exactly like build-scratch (same flags, own dir)
cd /d D:\Ai_Progs\llama.cpp
cmake -S . -B build-fusion -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_HIP=ON ^
  -DGGML_HIP_MMQ_MFMA=ON ^
  -DGGML_HIP_NO_VMM=ON ^
  -DGGML_HIP_GRAPHS=ON ^
  -DGGML_CUDA_FA=ON ^
  -DGGML_CUDA_GRAPHS=ON ^
  -DGGML_NATIVE=ON ^
  -DGGML_HIP_MMQ_RDNA1_CFG=pascal_older ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1010 ^
  -Dhip_DIR=D:/Ai_Progs/rocm-sdk/lib/cmake/hip ^
  -Dhipblas_DIR=D:/Ai_Progs/rocm-sdk/lib/cmake/hipblas ^
  -Drocblas_DIR=D:/Ai_Progs/rocm-sdk/lib/cmake/rocblas ^
  -Dhipblas-common_DIR=D:/Ai_Progs/rocm-sdk/lib/cmake/hipblas-common ^
  -DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe ^
  -DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe ^
  -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe ^
  -DCMAKE_RC_COMPILER="C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/rc.exe" ^
  -DCMAKE_RANLIB=:
