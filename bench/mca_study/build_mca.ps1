# Build llvm-mca.exe from ROCm SDK's LLVM 23 static libs (no LLVM source tree needed).
# Sources: llvm/tools/llvm-mca/* @ ROCm/llvm-project commit 0bace190 (same as SDK build).
param([switch]$Clean)
$ErrorActionPreference = 'Stop'

$Dir    = 'D:\Ai_Progs\Zluda\bench\mca_study'
$LLVM   = 'D:\Ai_Progs\rocm-sdk\lib\llvm'
$Clang  = Join-Path $LLVM 'bin\clang-cl.exe'
$Lld    = Join-Path $LLVM 'bin\lld-link.exe'
$Cfg    = Join-Path $LLVM 'bin\llvm-config.exe'
$OutDir = Join-Path $Dir 'out'
$ObjDir = Join-Path $Dir 'obj'
$BinDir = Join-Path $Dir 'bin'
$VcVars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'

if ($Clean) { Remove-Item $ObjDir, $BinDir -Recurse -Force -ErrorAction SilentlyContinue }
New-Item -ItemType Directory -Force -Path $ObjDir, $BinDir | Out-Null

# Import MSVC/WindowsSDK environment (INCLUDE/LIB) from vcvars64.bat
$envLines = cmd /c "`"$VcVars`" >nul 2>&1 && set"
if (-not $envLines) { throw "vcvars64 failed" }
foreach ($line in $envLines) {
    if ($line -match '^([^=]+)=(.*)$') {
        $name = $Matches[1]; $val = $Matches[2]
        if ($name -match '^(INCLUDE|LIB|LIBPATH|PATH|VCToolsInstallDir|WindowsSdkDir|UCRTVersion)$') {
            Set-Item -Path "env:$name" -Value $val
        }
    }
}

$srcs = Get-ChildItem (Join-Path $Dir 'src') -Recurse -Filter *.cpp
Write-Host "Compiling $($srcs.Count) sources..."
$objs = @()
foreach ($s in $srcs) {
    $obj = Join-Path $ObjDir ($s.BaseName + '.obj')
    $objs += $obj
    if ((Test-Path $obj) -and ((Get-Item $obj).LastWriteTime -gt $s.LastWriteTime)) { continue }
    Write-Host "  $($s.Name)"
    & $Clang /nologo /std:c++17 /O2 /GR- /DNDEBUG /MD `
        /I"$LLVM\include" /I"$Dir\src" `
        /c $s.FullName "/Fo:$obj" 2>&1 | ForEach-Object { Write-Host "    $_" }
    if ($LASTEXITCODE -ne 0) { throw "compile failed: $($s.Name)" }
}

$libs = (& $Cfg --link-static --libs all) -split '\s+' | Where-Object { $_ }
$sys  = (& $Cfg --link-static --system-libs) -split '\s+' | Where-Object { $_ }
$exe  = Join-Path $BinDir 'llvm-mca.exe'
Write-Host "Linking -> $exe"
& $Lld /nologo /OUT:$exe /SUBSYSTEM:CONSOLE /MACHINE:X64 /INCREMENTAL:NO `
    $objs $libs "D:\Ai_Progs\rocm-sdk\lib\rocm_sysdeps\lib\zstd_static.lib" $sys "/LIBPATH:$LLVM\lib" "/LIBPATH:D:\Ai_Progs\rocm-sdk\lib\rocm_sysdeps\lib" 2>&1 | ForEach-Object { Write-Host "  $_" }
if ($LASTEXITCODE -ne 0) { throw "link failed" }
Write-Host "OK: $exe  ($((Get-Item $exe).Length) bytes)"
& $exe --version 2>&1 | Select-Object -First 8
