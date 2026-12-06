# ZLUDA runtime pack for LM Studio — status: **does not initialise**

This pack was an attempt to run llama.cpp on the RX 5700 XT through ZLUDA inside LM Studio.
It is kept because it documents exactly how far it got and what is missing.

## What is in here

| part | origin |
|---|---|
| `llama-server.exe`, `llama-server-impl.dll`, `llama.dll`, `llama-common.dll`, `ggml*.dll`, `cudart64_13.dll` | our `D:\Ai_Progs\llama.cpp\build-cuda\bin` (build 5a09582, our RDNA1 branch: Q4_K_T type 44, RDNA1 MMQ per-type policy, `-fa 1` support) |
| `nvcuda.dll`, `nvml.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` (and the 2.17.0 variant: the CUDA-11 names) | our ZLUDA build, `D:\Ai_Progs\Zluda\target\release` |
| `amdhip64_7.dll`, `rocm_kpack.dll`, `amd_comgr.dll` | `D:\Ai_Progs\rocm-sdk\bin` — required because ZLUDA's `nvcuda.dll` imports `amdhip64_7.dll` statically |
| `ggml_llamacpp.dll`, `llm_engine*.node`, `liblmstudio_bindings*.node`, `lmstudiocore.dll` | LM Studio's own pack (kept so the extension registry can load it) |

## What works and what does not

* `llama-server.exe --help` runs (exit 0) once the three ROCm DLLs are present — before that it
  died with `0xC0000135` because `nvcuda.dll` imports `amdhip64_7.dll`.
* `cuda_check.exe` (ZLUDA's own probe, copied in) reports **`nvcuda : OK
  (D:\Ai_Progs\rocm-sdk\bin\amdhip64_7.dll)`** — the driver shim loads and finds HIP.
* **`ggml_cuda_init: failed to initialize CUDA: (null)`** — with the CUDA-13 build the model never
  loads. The likely cause is that `cudart64_13.dll` calls driver entry points ZLUDA does not
  implement; our ZLUDA has been proven against CUDA 11/12 callers (`llama-bench` through
  `run-zluda.cmd` reaches 1996 tok/s on gemma-2b).
* The CUDA-11 variant (2.17.0, LM Studio's own binaries + ZLUDA's `cublas64_11`/`cublasLt64_11`)
  gets no further: `cuda_check.exe` reports `cublas11: ERROR 126` even though the file is present,
  so one of that shim's dependencies is still missing.

## How to finish it (next step, not done)

1. Make ZLUDA's `cublas64_11.dll` load in the pack directory: `dumpbin /dependents` it and copy the
   missing closure (most likely `zluda_redirect.dll` and/or `nvcudart_hybrid64.dll` from
   `target\release`), then re-run `cuda_check.exe` until it prints `cublas11: OK`.
2. Only then start `llama-server.exe` and check `/health`. A successful run must print
   `ggml_cuda_init: found 1 CUDA devices` and name the RX 5700 XT through ZLUDA.
3. If CUDA-13 callers cannot be made to work at all, build llama.cpp against CUDA **12** (ZLUDA's
   best-supported version) and use the 12-family shims, which are all present.

Do not expect LM Studio's GPU survey to accept this pack while it reports
"GPU survey unsuccessful" for the CUDA runtime: the survey runs before the pack and looks for an
NVIDIA adapter. ZLUDA ships an `nvml.dll` shim (`target\release\nvml.dll`, copied in) which may be
what makes the survey pass — untested.
