"""Compile one lookahead variant against the PRODUCTION build's DLL import libs.

We never touch D:\\Ai_Progs\\llama.cpp\\build-scratch: this only compiles
bench/decode_lookahead/sweep/lookahead_wng.cpp (a copy of upstream) and links it
against build-scratch's .lib stubs, so the resulting exe uses the same
llama.dll/ggml-*.dll as the production binaries.

  py -3.11 build_sweep.py 15 5 15
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path(r"D:\Ai_Progs\llama.cpp\build-scratch")
LLVM = Path(r"D:\Ai_Progs\rocm-sdk\lib\llvm\bin")
HIPCC = Path(r"D:\Ai_Progs\rocm-sdk\bin\hipcc.exe")

DEFINES = ["-DGGML_BACKEND_SHARED", "-DGGML_SHARED", "-DGGML_USE_CPU", "-DGGML_USE_CUDA",
           "-DGGML_USE_HIP", "-DLLAMA_SHARED", "-DLLAMA_SUBPROCESS", "-D_CRT_SECURE_NO_WARNINGS"]
FLAGS = ["-O3", "-DNDEBUG", "-std=gnu++17", "-D_DLL", "-D_MT",
         "-Xclang", "--dependent-lib=msvcrt", "-Xclang", "-fno-pch-timestamp"]
INCLUDES = ["-ID:/Ai_Progs/llama.cpp/common",
            "-ID:/Ai_Progs/llama.cpp/vendor/nlohmann/..",
            "-ID:/Ai_Progs/llama.cpp/vendor/sheredom/..",
            "-ID:/Ai_Progs/llama.cpp/src/../include",
            "-ID:/Ai_Progs/llama.cpp/ggml/src/../include"]
# clang under hipcc does not pick up the MSVC STL on this box (no vcvars env),
# so the headers the production build got from its shell are added explicitly.
# 8.3 short names because hipcc re-joins argv unquoted and these paths contain spaces.
MSVC_INCLUDE = Path(r"C:\PROGRA~2\MICROS~3\18\BUILDT~1\VC\Tools\MSVC\1451~1.362\include")
SDK_INCLUDE = Path(r"C:\PROGRA~2\WI3CF2~1\10\Include\100261~1.0")
for p in (MSVC_INCLUDE, SDK_INCLUDE / "ucrt", SDK_INCLUDE / "um", SDK_INCLUDE / "shared",
          SDK_INCLUDE / "winrt", SDK_INCLUDE / "cppwinrt"):
    if p.exists():
        INCLUDES.append(f"-isystem{p}")

# same reason as above: the MSVC/SDK import libs (msvcrt, oldnames, kernel32, ...)
LIBPATH = [Path(r"C:\PROGRA~2\MICROS~3\18\BUILDT~1\VC\Tools\MSVC\1451~1.362\lib\x64"),
           Path(r"C:\PROGRA~2\WI3CF2~1\10\Lib\100261~1.0\ucrt\x64"),
           Path(r"C:\PROGRA~2\WI3CF2~1\10\Lib\100261~1.0\um\x64")]
LIBS = ["common/llama-common.lib", "src/llama.lib", "ggml/src/ggml.lib", "ggml/src/ggml-cpu.lib",
        "ggml/src/ggml-hip/ggml-hip.lib", "ggml/src/ggml-base.lib", "common/llama-common-base.lib",
        "-lkernel32", "-luser32", "-lgdi32", "-lwinspool", "-lshell32", "-lole32", "-loleaut32",
        "-luuid", "-lcomdlg32", "-ladvapi32", "-loldnames"]


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    w, n, g = (int(x) for x in sys.argv[1:4])
    src = HERE / "sweep" / "lookahead_wng.cpp"
    if not src.exists():
        print(f"missing {src}; run mksweep.py first", file=sys.stderr)
        return 1
    objdir = HERE / "sweep" / "obj"
    objdir.mkdir(parents=True, exist_ok=True)
    exedir = HERE / "bin"
    exedir.mkdir(parents=True, exist_ok=True)
    obj = objdir / f"lookahead_w{w}_n{n}_g{g}.obj"
    exe = exedir / f"lookahead_w{w}_n{n}_g{g}.exe"

    cc = [str(HIPCC), "-x", "c++", "-c", str(src), "-o", str(obj),
          f"-DLA_W={w}", f"-DLA_N={n}", f"-DLA_G={g}"]
    cc += DEFINES + FLAGS + INCLUDES
    print(" ".join(cc))
    r = subprocess.run(cc)
    if r.returncode != 0:
        print("compile failed", file=sys.stderr)
        return r.returncode

    ld = [str(HIPCC), "-nostartfiles", "-nostdlib",
          "-O3", "-DNDEBUG", "-D_DLL", "-D_MT", "-Xclang", "--dependent-lib=msvcrt",
          str(obj), "-o", str(exe),
          "-Xlinker", "/subsystem:console", "-fuse-ld=lld-link",
          "-Xlinker", "/MANIFEST:EMBED",
          "-Xlinker", f"/implib:{HERE / 'sweep' / (exe.stem + '.lib')}",
          "-Xlinker", f"/pdb:{HERE / 'sweep' / (exe.stem + '.pdb')}",
          "-Xlinker", "/version:0.0"]
    for p in LIBPATH:
        ld += ["-Xlinker", f"/LIBPATH:{p}"]
    ld += [str(BUILD / lib) if not lib.startswith("-l") else lib for lib in LIBS]
    print(" ".join(ld))
    r = subprocess.run(ld)
    if r.returncode != 0:
        print("link failed", file=sys.stderr)
        return r.returncode
    print(f"built {exe} ({exe.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
