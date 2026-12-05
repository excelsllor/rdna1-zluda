$ErrorActionPreference = "Stop"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;" + $env:PATH
cd D:\Ai_Progs\llama.cpp
cmake -S . -B build-decode -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON `
  -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON `
  -DCMAKE_PREFIX_PATH=D:/Ai_Progs/rocm-sdk `
  -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe `
  -DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe `
  -DGGML_HIP_MMQ_RDNA1_CFG=pascal_older
