@echo off
rem Build llama-server.exe for the HIP tree using MSVC (cl.exe) instead of hipcc.
rem
rem Why this exists: on Windows llama.cpp forces CXX_IS_HIPCC, so every C++ file in the tree is
rem compiled by clang. One server translation unit (tools/server/server-decision.cpp) then hits
rem
rem   ...\VC\Tools\MSVC\14.51.36231\include\utility:101:6: error:
rem   definition with same mangled name '??$min@_J@std@@YAAEB_JAEB_J0@Z'
rem
rem i.e. clang's view of MSVC's <utility> emits std::min<long long> twice. cl.exe compiles the
rem exact same file with the exact same defines without complaint (verified), and the server is
rem pure host code that only calls into llama.dll / ggml.dll / llama-common.dll — those are
rem already built by hipcc and export C APIs, so MSVC can link them.
rem
rem So: compile all of tools/server plus the generated UI asset blob with cl, link one static
rem llama-server.exe against the existing import libraries. No impl DLL is produced; LM Studio
rem launches llama-server.exe and does not need it.
setlocal
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || (echo [srv] vcvars64 failed & exit /b 1)

set "SRC=D:\Ai_Progs\llama.cpp"
set "B=%SRC%\build-scratch"
set "OUT=%B%\srv-msvc"
if not exist "%OUT%" mkdir "%OUT%"

set "INC=/I%SRC%\tools\server /I%B%\tools\server /I%SRC%\tools\mtmd /I%SRC% /I%SRC%\common /I%SRC%\vendor /I%SRC%\vendor\nlohmann /I%SRC%\vendor\sheredom /I%SRC%\src\..\include /I%SRC%\ggml\src\..\include /I%B%\ui\apps\chat"
set "DEF=/DGGML_BACKEND_SHARED /DGGML_SHARED /DGGML_USE_CPU /DGGML_USE_CUDA /DGGML_USE_HIP /DLLAMA_SHARED /DLLAMA_SUBPROCESS /D_CRT_SECURE_NO_WARNINGS /DNDEBUG"
set "FLAGS=/nologo /c /O2 /std:c++17 /EHsc /MD /W0"

echo [srv] compiling UI assets
cl %FLAGS% %DEF% %INC% /Fo"%OUT%\ui.obj" "%B%\ui\apps\chat\ui.cpp" || (echo [srv] ui.cpp failed & exit /b 1)

echo [srv] compiling server sources
set FAILED=0
for %%f in ("%SRC%\tools\server\*.cpp") do (
    cl %FLAGS% %DEF% %INC% /Fo"%OUT%\%%~nf.obj" "%%f" || set FAILED=1
)
if %FAILED%==1 (echo [srv] a server source failed & exit /b 1)

echo [srv] linking
link /nologo /OUT:"%OUT%\llama-server.exe" /SUBSYSTEM:CONSOLE /MACHINE:X64 ^
    "%OUT%\*.obj" ^
    "%B%\common\llama-common.lib" "%B%\common\llama-common-base.lib" "%B%\src\llama.lib" "%B%\ggml\src\ggml.lib" "%B%\ggml\src\ggml-base.lib" ^
    "%B%\ggml\src\ggml-cpu.lib" "%B%\ggml\src\ggml-hip\ggml-hip.lib" "%B%\tools\mtmd\mtmd.lib" ^
    "%B%\vendor\cpp-httplib\cpp-httplib.lib" "%B%\vendor\hash\vendor-hash.lib" ^
    ws2_32.lib version.lib dbghelp.lib ole32.lib shell32.lib advapi32.lib user32.lib gdi32.lib || (echo [srv] link failed & exit /b 1)

echo [srv] built %OUT%\llama-server.exe
dir /b "%OUT%\llama-server.exe"
