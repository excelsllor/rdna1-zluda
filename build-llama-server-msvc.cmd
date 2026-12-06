@echo off
rem Build llama-server (exe + impl DLL) for the HIP tree using MSVC cl.exe instead of hipcc.
rem
rem Why this exists: on Windows llama.cpp forces CXX_IS_HIPCC, so every C++ file in the tree is
rem compiled by clang. One server translation unit (tools/server/server-decision.cpp) then hits
rem
rem   ...\VC\Tools\MSVC\14.51.36231\include\utility:101:6: error:
rem   definition with same mangled name '??$min@_J@std@@YAAEB_JAEB_J0@Z'
rem
rem i.e. clang's view of MSVC's <utility> emits std::min<long long> twice. cl.exe compiles the same
rem file with the same defines cleanly, and the server is pure host code that only calls into
rem llama.dll / ggml.dll, which export C APIs.
rem
rem The split matters: tools/server/main.cpp is just
rem     int llama_server(int argc, char ** argv);
rem     int main(int argc, char ** argv) { return llama_server(argc, argv); }
rem and CMake builds llama-server-impl as a SHARED library, so the exe imports the DLL. Building
rem only the exe therefore silently picks up whatever llama-server-impl.dll happens to sit next to
rem it -- which is how an earlier attempt ended up running LM Studio's server code. So both are
rem built here, from this tree, and nothing from LM Studio is needed.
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
set "LIBS=%B%\common\llama-common.lib %B%\common\llama-common-base.lib %B%\src\llama.lib %B%\ggml\src\ggml.lib %B%\ggml\src\ggml-base.lib %B%\ggml\src\ggml-cpu.lib %B%\ggml\src\ggml-hip\ggml-hip.lib %B%\tools\mtmd\mtmd.lib %B%\vendor\cpp-httplib\cpp-httplib.lib %B%\vendor\hash\vendor-hash.lib ws2_32.lib version.lib dbghelp.lib ole32.lib shell32.lib advapi32.lib user32.lib gdi32.lib"

echo [srv] compiling UI assets
cl %FLAGS% %DEF% %INC% /Fo"%OUT%\ui.obj" "%B%\ui\apps\chat\ui.cpp" || (echo [srv] ui.cpp failed & exit /b 1)

echo [srv] compiling server sources
set FAILED=0
for %%f in ("%SRC%\tools\server\*.cpp") do (
    if /i not "%%~nf"=="main" (
        cl %FLAGS% %DEF% %INC% /Fo"%OUT%\%%~nf.obj" "%%f" || set FAILED=1
    )
)
if %FAILED%==1 (echo [srv] a server source failed & exit /b 1)

echo [srv] linking llama-server-impl.dll
link /nologo /DLL /OUT:"%OUT%\llama-server-impl.dll" /IMPLIB:"%OUT%\llama-server-impl.lib" /MACHINE:X64 ^
    /EXPORT:?llama_server@@YAHHPEAPEAD@Z ^
    "%OUT%\*.obj" %LIBS% || (echo [srv] impl link failed & exit /b 1)

echo [srv] linking llama-server.exe
cl %FLAGS% %DEF% %INC% /Fo"%OUT%\main.obj" "%SRC%\tools\server\main.cpp" || (echo [srv] main.cpp failed & exit /b 1)
link /nologo /OUT:"%OUT%\llama-server.exe" /SUBSYSTEM:CONSOLE /MACHINE:X64 ^
    "%OUT%\main.obj" "%OUT%\llama-server-impl.lib" || (echo [srv] exe link failed & exit /b 1)

echo [srv] built:
dir /b "%OUT%\llama-server*.exe" "%OUT%\llama-server-impl.dll"
