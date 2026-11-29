@echo off
rem Rebuild zluda_blas/hsaco/gemv_m1_<arch>.hsaco (mirrors rebuild-shims.cmd).
rem Usage: tools\build-gemv-hsaco.cmd [gfx1010|gfx1030]   (default gfx1010)
setlocal
set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=gfx1010"

set "VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
if not exist "%VS%\VC\Auxiliary\Build\vcvars64.bat" ( echo [gemv] vcvars64 not found & exit /b 1 )
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo [gemv] vcvars64 failed & exit /b 1 )

set "ROCM=D:\Ai_Progs\rocm-sdk"
set "CLANG=%ROCM%\lib\llvm\bin\clang.exe"
set "BUNDLER=%ROCM%\lib\llvm\bin\clang-offload-bundler.exe"
set "OBJDUMP=%ROCM%\lib\llvm\bin\llvm-objdump.exe"
set "ROOT=%~dp0.."
set "SRC=%ROOT%\zluda_blas\hsaco\gemv_m1.hip"
set "OUT=%ROOT%\zluda_blas\hsaco\gemv_m1_%ARCH%.hsaco"
set "FAT=%TEMP%\gemv_m1_%ARCH%.fatbin"

echo [gemv] arch=%ARCH%
"%CLANG%" --offload-arch=%ARCH% --cuda-device-only -x hip "%SRC%" -O3 -nogpulib -o "%FAT%"
if errorlevel 1 ( echo [gemv] compile failed & exit /b 1 )

"%BUNDLER%" --unbundle --type=o --input="%FAT%" --targets=hipv4-amdgcn-amd-amdhsa--%ARCH% --output="%OUT%"
if errorlevel 1 ( echo [gemv] unbundle failed & exit /b 1 )

del /q "%FAT%" 2>nul
"%OBJDUMP%" -t "%OUT%" | findstr /C:"gemv_m1_f16" /C:"gemv_m1_bf16" /C:"gemv_m1_f32" >nul
if errorlevel 1 ( echo [gemv] symbols missing in %OUT% & exit /b 1 )
echo [gemv] done: %OUT%
