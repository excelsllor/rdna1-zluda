@echo off
rem Rebuild zluda_ptx_impl.bc / _constrained.bc from source.
rem Mirrors the recipe documented at the top of zluda_ptx_impl.cpp, adapted to
rem the local ROCm SDK (clang 23 + amdgcn bitcode).
rem
rem Usage: rebuild-shims.cmd [gfx1010|gfx1030]   (default gfx1030, as upstream)
setlocal
set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=gfx1030"

rem Need MSVC's C++ standard library headers (cmath, cstdlib, ...) on the
rem include path; vcvars64 is the only reliable way to get them.
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
if not exist "%VS%\VC\Auxiliary\Build\vcvars64.bat" ( echo [shims] vcvars64 not found & exit /b 1 )
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo [shims] vcvars64 failed & exit /b 1 )

set "ROCM=D:\Ai_Progs\rocm-sdk"
set "CLANG=%ROCM%\lib\llvm\bin\clang.exe"
set "LLVMDIS=%ROCM%\lib\llvm\bin\llvm-dis.exe"
set "LLVMAS=%ROCM%\lib\llvm\bin\llvm-as.exe"
set "OCML=%ROCM%\lib\llvm\amdgcn\bitcode\ocml.bc"
set "OUT=%~dp0ptx\lib\"
set "SRC=%~dp0ptx\lib\zluda_ptx_impl.cpp"

if not exist "%CLANG%" ( echo [shims] clang not found & exit /b 1 )
if not exist "%OCML%"  ( echo [shims] ocml.bc not found & exit /b 1 )

echo [shims] arch=%ARCH%
echo [shims] step 1/2: zluda_ptx_impl.bc
"%CLANG%" -DHIP_ENABLE_WARP_SYNC_BUILTINS -std=c++20 -Xclang -fdenormal-fp-math=dynamic ^
  -x hip "%SRC%" -nogpulib -O3 -mno-wavefrontsize64 -emit-llvm -c ^
  --offload-device-only --offload-arch=%ARCH% ^
  -Xclang -mlink-bitcode-file -Xclang "%OCML%" -o "%OUT%zluda_ptx_impl_raw.bc"
if errorlevel 1 ( echo [shims] compile failed & exit /b 1 )

"%LLVMDIS%" "%OUT%zluda_ptx_impl_raw.bc" -o "%OUT%zluda_ptx_impl_raw.ll"
if errorlevel 1 ( echo [shims] llvm-dis failed & exit /b 1 )

rem strip module flags / target attrs / optnone exactly like upstream
findstr /V /C:"@llvm.used" /C:"wchar_size" /C:"llvm.module.flags" /C:"__hip_cuid" /C:"optnone" "%OUT%zluda_ptx_impl_raw.ll" > "%OUT%zluda_ptx_impl_clean.ll"
powershell -NoProfile -Command "(Get-Content '%OUT%zluda_ptx_impl_clean.ll') -replace 'define hidden','define linkonce_odr' -replace '\"target-cpu\"=\"[^\"]+\"','' -replace '\"target-features\"=\"[^\"]+\"','' | Set-Content '%OUT%zluda_ptx_impl_clean.ll'"

"%LLVMAS%" "%OUT%zluda_ptx_impl_clean.ll" -o "%OUT%zluda_ptx_impl.bc"
if errorlevel 1 ( echo [shims] llvm-as failed & exit /b 1 )

echo [shims] step 2/2: zluda_ptx_impl_constrained.bc
"%CLANG%" -ffp-model=strict -ffp-exception-behavior=ignore -DHIP_ENABLE_WARP_SYNC_BUILTINS -std=c++20 ^
  -Xclang -fdenormal-fp-math=dynamic -x hip "%SRC%" -nogpulib -O3 -mno-wavefrontsize64 -emit-llvm -c ^
  --offload-device-only --offload-arch=%ARCH% ^
  -Xclang -mlink-bitcode-file -Xclang "%OCML%" -o "%OUT%zluda_ptx_impl_constrained_raw.bc"
if errorlevel 1 ( echo [shims] constrained compile failed & exit /b 1 )

"%LLVMDIS%" "%OUT%zluda_ptx_impl_constrained_raw.bc" -o "%OUT%zluda_ptx_impl_constrained_raw.ll"
findstr /V /C:"@llvm.used" /C:"wchar_size" /C:"llvm.module.flags" /C:"__hip_cuid" /C:"optnone" "%OUT%zluda_ptx_impl_constrained_raw.ll" > "%OUT%zluda_ptx_impl_constrained_clean.ll"
powershell -NoProfile -Command "(Get-Content '%OUT%zluda_ptx_impl_constrained_clean.ll') -replace 'define hidden','define linkonce_odr' -replace '\"target-cpu\"=\"[^\"]+\"','' -replace '\"target-features\"=\"[^\"]+\"','' | Set-Content '%OUT%zluda_ptx_impl_constrained_clean.ll'"
"%LLVMAS%" "%OUT%zluda_ptx_impl_constrained_clean.ll" -o "%OUT%zluda_ptx_impl_constrained.bc"
if errorlevel 1 ( echo [shims] constrained llvm-as failed & exit /b 1 )

del /q "%OUT%zluda_ptx_impl_raw.bc" "%OUT%zluda_ptx_impl_raw.ll" "%OUT%zluda_ptx_impl_clean.ll" 2>nul
del /q "%OUT%zluda_ptx_impl_constrained_raw.bc" "%OUT%zluda_ptx_impl_constrained_raw.ll" "%OUT%zluda_ptx_impl_constrained_clean.ll" 2>nul
echo [shims] done
dir /b "%OUT%zluda_ptx_impl.bc" "%OUT%zluda_ptx_impl_constrained.bc"
