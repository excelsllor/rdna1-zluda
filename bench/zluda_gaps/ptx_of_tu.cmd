@echo off
rem Compile one ggml-cuda translation unit to PTX with the exact flags the
rem build-cuda CUDA build uses, so ZLUDA's ptx_parser can be run over it
rem offline (see ptx_parser/examples/ptx_lint.rs).
rem
rem Usage: ptx_of_tu.cmd <relative .cu path under ggml/src/ggml-cuda> [out.ptx]
setlocal
set "NVCC=D:\Ai_Progs\cuda-13.2\bin\nvcc.exe"
set "LLAAMA=D:\Ai_Progs\llama.cpp"
set "SRC=%LLAAMA%\ggml\src\ggml-cuda\%~1"
if "%~2"=="" (set "OUT=%~dp0%~n1.ptx") else (set "OUT=%~2")

"%NVCC%" -ptx --allow-unsupported-compiler -std=c++17 ^
  "--generate-code=arch=compute_86,code=[compute_86]" ^
  -extended-lambda -Xcompiler /Zc:preprocessor -DNDEBUG -O2 ^
  -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED ^
  -DGGML_CUDA_FA_BF16_BF16=1 -DGGML_CUDA_FA_BF16_F16=0 -DGGML_CUDA_FA_BF16_F8_E4M3=0 ^
  -DGGML_CUDA_FA_BF16_Q4_0=0 -DGGML_CUDA_FA_BF16_Q4_1=0 -DGGML_CUDA_FA_BF16_Q5_0=0 ^
  -DGGML_CUDA_FA_BF16_Q5_1=0 -DGGML_CUDA_FA_BF16_Q8_0=0 ^
  -DGGML_CUDA_FA_F16_BF16=0 -DGGML_CUDA_FA_F16_F16=1 -DGGML_CUDA_FA_F16_F8_E4M3=0 ^
  -DGGML_CUDA_FA_F16_Q4_0=0 -DGGML_CUDA_FA_F16_Q4_1=0 -DGGML_CUDA_FA_F16_Q5_0=0 ^
  -DGGML_CUDA_FA_F16_Q5_1=0 -DGGML_CUDA_FA_F16_Q8_0=0 ^
  -DGGML_CUDA_FA_F8_E4M3_BF16=0 -DGGML_CUDA_FA_F8_E4M3_F16=0 -DGGML_CUDA_FA_F8_E4M3_F8_E4M3=1 ^
  -DGGML_CUDA_FA_F8_E4M3_Q4_0=0 -DGGML_CUDA_FA_F8_E4M3_Q4_1=0 -DGGML_CUDA_FA_F8_E4M3_Q5_0=0 ^
  -DGGML_CUDA_FA_F8_E4M3_Q5_1=0 -DGGML_CUDA_FA_F8_E4M3_Q8_0=0 ^
  -DGGML_CUDA_FA_Q4_0_BF16=0 -DGGML_CUDA_FA_Q4_0_F16=0 -DGGML_CUDA_FA_Q4_0_F8_E4M3=0 ^
  -DGGML_CUDA_FA_Q4_0_Q4_0=1 -DGGML_CUDA_FA_Q4_0_Q4_1=0 -DGGML_CUDA_FA_Q4_0_Q5_0=0 ^
  -DGGML_CUDA_FA_Q4_0_Q5_1=0 -DGGML_CUDA_FA_Q4_0_Q8_0=0 ^
  -DGGML_CUDA_FA_Q4_1_BF16=0 -DGGML_CUDA_FA_Q4_1_F16=0 -DGGML_CUDA_FA_Q4_1_F8_E4M3=0 ^
  -DGGML_CUDA_FA_Q4_1_Q4_0=0 -DGGML_CUDA_FA_Q4_1_Q4_1=0 -DGGML_CUDA_FA_Q4_1_Q5_0=0 ^
  -DGGML_CUDA_FA_Q4_1_Q5_1=0 -DGGML_CUDA_FA_Q4_1_Q8_0=0 ^
  -DGGML_CUDA_FA_Q5_0_BF16=0 -DGGML_CUDA_FA_Q5_0_F16=0 -DGGML_CUDA_FA_Q5_0_F8_E4M3=0 ^
  -DGGML_CUDA_FA_Q5_0_Q4_0=0 -DGGML_CUDA_FA_Q5_0_Q4_1=0 -DGGML_CUDA_FA_Q5_0_Q5_0=0 ^
  -DGGML_CUDA_FA_Q5_0_Q5_1=0 -DGGML_CUDA_FA_Q5_0_Q8_0=0 ^
  -DGGML_CUDA_FA_Q5_1_BF16=0 -DGGML_CUDA_FA_Q5_1_F16=0 -DGGML_CUDA_FA_Q5_1_F8_E4M3=0 ^
  -DGGML_CUDA_FA_Q5_1_Q4_0=0 -DGGML_CUDA_FA_Q5_1_Q4_1=0 -DGGML_CUDA_FA_Q5_1_Q5_0=0 ^
  -DGGML_CUDA_FA_Q5_1_Q5_1=0 -DGGML_CUDA_FA_Q5_1_Q8_0=0 ^
  -DGGML_CUDA_FA_Q8_0_BF16=0 -DGGML_CUDA_FA_Q8_0_F16=0 -DGGML_CUDA_FA_Q8_0_F8_E4M3=0 ^
  -DGGML_CUDA_FA_Q8_0_Q4_0=0 -DGGML_CUDA_FA_Q8_0_Q4_1=0 -DGGML_CUDA_FA_Q8_0_Q5_0=0 ^
  -DGGML_CUDA_FA_Q8_0_Q5_1=0 -DGGML_CUDA_FA_Q8_0_Q8_0=1 ^
  -DGGML_CUDA_FA_QUANTS=\"q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,f8_e4m3-f8_e4m3\" ^
  -DGGML_CUDA_FORCE_CUBLAS -DGGML_CUDA_USE_GRAPHS -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED ^
  -D_CRT_SECURE_NO_WARNINGS -D_XOPEN_SOURCE=600 -Dggml_cuda_EXPORTS ^
  -ID:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\.. -ID:\Ai_Progs\llama.cpp\ggml\src\..\include ^
  -isystem D:\Ai_Progs\cuda-13.2\include -isystem D:\Ai_Progs\cuda-13.2\include\cccl ^
  -o "%OUT%" "%SRC%"
if errorlevel 1 (
  echo [ptx_of_tu] nvcc failed
  exit /b 1
)
echo [ptx_of_tu] wrote %OUT%
