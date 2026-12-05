param([switch]$BuildOnly)
$ErrorActionPreference = "Stop"
$vs = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;" + $env:PATH
cd D:\Ai_Progs\llama.cpp
if (-not (Test-Path build-decode\CMakeCache.txt)) {
  cmake -S . -B build-decode -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON `
    -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON `
    -DCMAKE_PREFIX_PATH=D:/Ai_Progs/rocm-sdk `
    -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe `
    -DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe `
    -DGGML_HIP_MMQ_RDNA1_CFG=pascal_older `
    -DCMAKE_RC_COMPILER="C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/rc.exe"
  if ($LASTEXITCODE -ne 0) { throw "configure failed" }
}
$t0 = Get-Date
cmake --build build-decode --target llama-bench test-backend-ops llama-cli -j 8
$rc = $LASTEXITCODE
$dt = (Get-Date) - $t0
Write-Host ("[build-decode] exit=$rc elapsed=" + [int]$dt.TotalMinutes + "m" + $dt.Seconds + "s")
exit $rc
