$ErrorActionPreference = 'Stop'
$cmake = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja  = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$env:ROCM_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;' + $env:PATH

$src = 'D:\Ai_Progs\llama.cpp'
$bld = Join-Path $src 'build-rdnacfg'
$family = if ($args.Count -ge 1) { $args[0] } else { 'rdna2' }

& $cmake -S $src -B $bld -G Ninja `
    -DCMAKE_MAKE_PROGRAM="$ninja" `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_PREFIX_PATH=D:/Ai_Progs/rocm-sdk `
    -DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe `
    -DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe `
    -DCMAKE_ASM_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe `
    -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe `
    -DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe `
    -DCMAKE_HIP_ARCHITECTURES=gfx1010 `
    -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON `
    -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON `
    -DGGML_HIP_MMQ_RDNA1_CFG=$family
exit $LASTEXITCODE
