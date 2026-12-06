# HIP runtime pack for LM Studio — RX 5700 XT (gfx1010)

Our llama.cpp HIP build, shaped like an LM Studio runtime extension pack. It is **verified working
as a server**: it loads a GGUF, answers `/health`, and completes `"The capital of France is"` with
`Paris.` (CPU-only test, `-ngl 0`, since the card was not to be touched).

## What is in it

| part | origin |
|---|---|
| `llama-server.exe` | built from **this tree** with **MSVC cl.exe**, not hipcc — see below |
| `llama.dll`, `llama-common.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-hip.dll`, `mtmd.dll` | `D:\Ai_Progs\llama.cpp\build-scratch\bin` (build 5a09582, our RDNA1 branch: Q4_K_T type 44, the measured RDNA1 MMQ per-type policy, `-fa 1` support) |
| `msvcp140*.dll`, `vcruntime140*.dll` | the 14.51 redistributable that matches the compiler |
| `backend-manifest.json`, `display-data.json`, `engine-protocol-server-artifacts.json` | written by hand for this pack |

**No ROCm DLLs are bundled on purpose.** Bundling them produced `0xC0000139`
(`ENTRYPOINT_NOT_FOUND`) no matter which combination was tried — the SDK's `rocblas.dll`,
`libhipblaslt.dll`, `rocsolver.dll` and `amdhip64_7.dll` only behave when they resolve from their
own directory. So the ROCm SDK is reached through `PATH`, and
`D:\Ai_Progs\rocm-sdk\bin\rocblas.stock` plus `D:\Ai_Progs\rocm-sdk\bin` were appended to the user
`PATH` (registry `HKCU\Environment\Path`, backup in `%USERPROFILE%\.path-backup-2026-12-06.txt`,
rollback = restore that value).

## Why the server is built with MSVC

On Windows llama.cpp forces `CXX_IS_HIPCC`, so every C++ file is compiled by clang, and one
translation unit refuses to compile:

```
...\VC\Tools\MSVC\14.51.36231\include\utility:101:6: error:
definition with same mangled name '??$min@_J@std@@YAAEB_JAEB_J0@Z'
```

clang's view of MSVC's `<utility>` emits `std::min<long long>` twice. `cl.exe` compiles the same
file with the same defines without complaint, and the server is pure host code that only calls
into `llama.dll` / `ggml.dll`, which export C APIs. So `D:\Ai_Progs\Zluda\build-llama-server-msvc.cmd`
compiles all of `tools/server` plus the generated UI blob with cl and links one static
`llama-server.exe` against the existing import libraries. Re-run that script to rebuild.

## What still has to be checked in the UI

1. **Does LM Studio list it?** The manifest says `"gpu": {"make": "AMD", "framework": "HIP"}`. LM
   Studio's known frameworks are CPU/CUDA/Vulkan/Metal, so it may hide the pack or treat it as
   CPU-only. If it hides it, the honest fallback is to run the server yourself:
   `llama-server.exe -m model.gguf -ngl 99 -fa 1 -c 4096 --port 1234` under
   `run-hip.cmd`'s environment, and point LM Studio at that endpoint.
2. **GPU offload.** LM Studio decides `-ngl` from its own GPU survey. If it offers no layer
   slider for this runtime, the server will run on CPU. The pack is not at fault; the survey is.
3. **Tensile.** Without `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` rocBLAS loads the
   fallback kernels and the shipped policy keeps K-/IQ-quants on MMQ — correct but ~3x slower on
   the hipBLAS route. LM Studio will not set it, so set it as a user environment variable if you
   want the tuned pack there.

## Measured elsewhere, for orientation

On this card, native HIP gives gemma-2b Q4_K **pp512 2049 / tg128 143 tok/s** (with the tuned
Tensile pack) against LM Studio's Vulkan runtime at roughly a third of the prefill. For Qwen4 the
numbers are **pp512 235 / tg128 19.4** against Vulkan's 76 / 8.9.

## Why the pack declares "Vulkan" but runs HIP

LM Studio filters runtimes by `gpu.framework` against its own GPU survey. Its known frameworks are
CPU/CUDA/Vulkan/Metal, so a pack declaring `HIP` is not listed at all — that is exactly what
happened on the first attempt. Declaring `Vulkan` (a framework this card does support) makes the
pack selectable; the binary behind it is still our HIP build, and nothing in the Vulkan path is
loaded. The `llm_engine_vulkan.node` / `liblmstudio_bindings_vulkan.node` modules are copied from
the Vulkan pack only so the package shape matches what LM Studio already registers (the ZLUDA pack
was accepted with those present, and was recorded in
`~/.lmstudio/.internal/backend-preferences-v2.json`); with `engine_protocol_server` the runtime is
launched as a separate `llama-server.exe` process, so those modules are not used.

If LM Studio refuses the pack or fails to start the server, the honest fallback is to run it
directly and point LM Studio at the endpoint:

```
D:\Ai_Progs\Zluda\run-hip.cmd "C:\Users\doman\.lmstudio\extensions\backends\llama.cpp-win-x86_64-hip-avx2-2.86.0\llama-server.exe" ^
    -m <model.gguf> -ngl 99 -fa 1 -c 4096 --port 1234 --host 127.0.0.1
```

## Final verdict after trying everything

**A native HIP runtime cannot be listed in this LM Studio.** The evidence, gathered from its own
state: `internal-engine-index.json` is the authoritative runtime list and every one of its 12
entries has `launchInfo.kind = "nativeAddon"` — an in-process module LM Studio compiles itself per
backend. Its known backends are CPU, CUDA, Vulkan and Metal; there is no HIP addon. Making the pack
byte-identical to the working Vulkan one (manifest, display data, artifacts, `.node` modules,
`ggml-vulkan.dll`) was not enough, and injecting a cloned entry directly into
`internal-engine-index.json` was discarded on the next start because the app rebuilds that file from
its own scan.

**What does work** is to let it talk to our HIP server as an endpoint:

```
D:\Ai_Progs\Zluda\lmstudio-hip-server.cmd F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf
```

then in LM Studio: Developer -> use an external server -> `http://127.0.0.1:1234/v1` (no key). The
model then runs on our HIP build with our numbers. The other option is Developer settings ->
"Use engine protocol runtimes", which makes LM Studio spawn `llama-server.exe` in a runtime
directory instead of loading the addon — untested here, and it would need the pack to be listed
first.

Both packs were moved out of `extensions\backends` to `D:\Ai_Progs\Zluda\lmstudio-packs\` so they
stop appearing in the UI, and the GGUF default was put back to the Vulkan runtime (it had been left
pointing at the ZLUDA pack, which cannot initialise CUDA on this card).

## 2026-12-06, later: the listing gate is not in the pack

Decisive test: a byte-identical copy of the *working* Vulkan pack, with only the directory name and
the manifest `name` changed, is also **not listed** by LM Studio. So the gate is not the manifest
shape, not the `.node` modules, not `gpu.framework`, and not the half-deleted directory that was
found and removed earlier (that was real but not the cause).

`lms runtime ls` reports the same 11 engines before and after `lms runtime survey --refresh`, and the
survey only ever touches the selected Vulkan engine, so enumeration happens somewhere the CLI cannot
force and only admits packs the application installed itself. Making a hand-built pack appear would
mean patching LM Studio, which is out of scope here.

What does work, with no patching: `D:\Ai_Progs\Zluda\lmstudio-hip-server.cmd <model.gguf>` starts
our HIP `llama-server` on 127.0.0.1:1234, and LM Studio consumes it as an external OpenAI-compatible
server. That path is verified: health 200, a completion returns "Paris.", prompt 210 tok/s and
decode 86 tok/s on a cold 8-token run.
