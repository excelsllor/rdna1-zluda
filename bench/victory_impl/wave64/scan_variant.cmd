@echo off
rem Compile q4kt/kernel/mmvq-q4kt.cu for gfx1010 in a chosen wavefront mode and
rem keep the device object + assembly for kd_parse.py / isa_count2.py.
rem   scan_variant.cmd <w32|w64> [extra hipcc flags]
rem Same defines/flags as bench/q4kt/regscan.cmd (the ninja ggml-hip build),
rem plus -mwavefrontsize64 for w64.  Nothing here touches llama.cpp.
setlocal
set MODE=%~1
set EXTRA=%~2
if "%MODE%"=="w64" ( set WAVE=-mwavefrontsize64 ) else ( set WAVE= )
set OUT=D:\Ai_Progs\Zluda\bench\victory_impl\wave64\%MODE%
if not exist "%OUT%" mkdir "%OUT%"
set LLVM=D:\Ai_Progs\rocm-sdk\lib\llvm\bin
set SRC=D:\Ai_Progs\Zluda\q4kt\kernel\mmvq-q4kt.cu
cd /d "%OUT%"
del /q *.o *.hsaco *.s >nul 2>&1

call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
D:\Ai_Progs\rocm-sdk\bin\hipcc.exe -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED ^
 -DGGML_CUDA_FA_BF16_BF16=1 -DGGML_CUDA_FA_BF16_F16=0 -DGGML_CUDA_FA_BF16_F8_E4M3=0 -DGGML_CUDA_FA_BF16_Q4_0=0 -DGGML_CUDA_FA_BF16_Q4_1=0 -DGGML_CUDA_FA_BF16_Q5_0=0 -DGGML_CUDA_FA_BF16_Q5_1=0 -DGGML_CUDA_FA_BF16_Q8_0=0 -DGGML_CUDA_FA_F16_BF16=0 -DGGML_CUDA_FA_F16_F16=1 -DGGML_CUDA_FA_F16_F8_E4M3=0 -DGGML_CUDA_FA_F16_Q4_0=0 -DGGML_CUDA_FA_F16_Q4_1=0 -DGGML_CUDA_FA_F16_Q5_0=0 -DGGML_CUDA_FA_F16_Q5_1=0 -DGGML_CUDA_FA_F16_Q8_0=0 -DGGML_CUDA_FA_F8_E4M3_BF16=0 -DGGML_CUDA_FA_F8_E4M3_F16=0 -DGGML_CUDA_FA_F8_E4M3_F8_E4M3=1 -DGGML_CUDA_FA_F8_E4M3_Q4_0=0 -DGGML_CUDA_FA_F8_E4M3_Q4_1=0 -DGGML_CUDA_FA_F8_E4M3_Q5_0=0 -DGGML_CUDA_FA_F8_E4M3_Q5_1=0 -DGGML_CUDA_FA_F8_E4M3_Q8_0=0 -DGGML_CUDA_FA_Q4_0_BF16=0 -DGGML_CUDA_FA_Q4_0_F16=0 -DGGML_CUDA_FA_Q4_0_F8_E4M3=0 -DGGML_CUDA_FA_Q4_0_Q4_0=1 -DGGML_CUDA_FA_Q4_0_Q4_1=0 -DGGML_CUDA_FA_Q4_0_Q5_0=0 -DGGML_CUDA_FA_Q4_0_Q5_1=0 -DGGML_CUDA_FA_Q4_0_Q8_0=0 -DGGML_CUDA_FA_Q4_1_BF16=0 -DGGML_CUDA_FA_Q4_1_F16=0 -DGGML_CUDA_FA_Q4_1_F8_E4M3=0 -DGGML_CUDA_FA_Q4_1_Q4_0=0 -DGGML_CUDA_FA_Q4_1_Q4_1=0 -DGGML_CUDA_FA_Q4_1_Q5_0=0 -DGGML_CUDA_FA_Q4_1_Q5_1=0 -DGGML_CUDA_FA_Q4_1_Q8_0=0 -DGGML_CUDA_FA_Q5_0_BF16=0 -DGGML_CUDA_FA_Q5_0_F16=0 -DGGML_CUDA_FA_Q5_0_F8_E4M3=0 -DGGML_CUDA_FA_Q5_0_Q4_0=0 -DGGML_CUDA_FA_Q5_0_Q4_1=0 -DGGML_CUDA_FA_Q5_0_Q5_0=0 -DGGML_CUDA_FA_Q5_0_Q5_1=0 -DGGML_CUDA_FA_Q5_0_Q8_0=0 -DGGML_CUDA_FA_Q5_1_BF16=0 -DGGML_CUDA_FA_Q5_1_F16=0 -DGGML_CUDA_FA_Q5_1_F8_E4M3=0 -DGGML_CUDA_FA_Q5_1_Q4_0=0 -DGGML_CUDA_FA_Q5_1_Q4_1=0 -DGGML_CUDA_FA_Q5_1_Q5_0=0 -DGGML_CUDA_FA_Q5_1_Q5_1=0 -DGGML_CUDA_FA_Q5_1_Q8_0=0 -DGGML_CUDA_FA_Q8_0_BF16=0 -DGGML_CUDA_FA_Q8_0_F16=0 -DGGML_CUDA_FA_Q8_0_F8_E4M3=0 -DGGML_CUDA_FA_Q8_0_Q4_0=0 -DGGML_CUDA_FA_Q8_0_Q4_1=0 -DGGML_CUDA_FA_Q8_0_Q5_0=0 -DGGML_CUDA_FA_Q8_0_Q5_1=0 -DGGML_CUDA_FA_Q8_0_Q8_0=1 ^
 -DGGML_HIP_GRAPHS -DGGML_HIP_NO_VMM -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -DGGML_USE_HIP -DUSE_PROF_API=1 -D_CRT_SECURE_NO_WARNINGS -D_XOPEN_SOURCE=600 -D__HIP_PLATFORM_AMD__=1 ^
 -ID:/Ai_Progs/llama.cpp/ggml/src -ID:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda -ID:/Ai_Progs/llama.cpp/ggml/include ^
 -isystem D:/Ai_Progs/rocm-sdk/include -x c++ -O3 -DNDEBUG -std=gnu++17 -D_DLL -D_MT ^
 -Wno-unused-function -Wno-unused-parameter -Wno-missing-declarations -Wno-missing-prototypes ^
 -include D:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda/ggml-cuda-fa-quants.h ^
 --offload-arch=gfx1010 %WAVE% %EXTRA% -x hip --save-temps -c "%SRC%" -o scan.obj
if errorlevel 1 goto :fail

set DEVOBJ=
for %%f in (*amdgcn-amd-amdhsa-gfx1010.o) do set DEVOBJ=%%f
if "%DEVOBJ%"=="" ( echo NO DEVICE OBJECT & goto :fail )
echo device object: %DEVOBJ%
"%LLVM%\ld.lld.exe" -m elf64_amdgpu --shared -o scan.hsaco "%DEVOBJ%"
if errorlevel 1 goto :fail
exit /b 0
:fail
echo SCAN VARIANT FAILED (%MODE%)
exit /b 1
