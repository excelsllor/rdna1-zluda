# B6 / Q4_K MMVQ tuning — RX 5700 XT (gfx1010, RDNA1)

Track B6, follow-up re-scoped by the lead: instead of writing a new Q4_K matvec
kernel, measure what llama.cpp already ships for gfx1010, dump the parameter
table that the RDNA1 path selects, tune it, and prove the delta end-to-end.

Everything here lives in `bench/q4k_kernel/`. The only file outside this
directory that gets touched is
`D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu` (backed up as `mmvq.cu.orig`
next to it before editing).

## Why two builds matter (read this first)

| build | backend | device cc seen by ggml | mmvq table |
|---|---|---|---|
| `llama.cpp\build-scratch\bin` | `GGML_HIP=ON`, hipcc, native HIP | gfx1010 → `10010` | `MMVQ_PARAMETERS_RDNA1` |
| `llama.cpp\build-cuda\bin` | `GGML_CUDA` nvcc `sm_86-virtual`, run through **ZLUDA** (`ZLUDA_CC=8.6`) | `8.6` (fake NVIDIA) | `MMVQ_PARAMETERS_GENERIC` |

The 133 tok/s / 198 GB/s figure in the task description was produced by
`.rocmlibs/gemma_bench.ps1`, i.e. by the **ZLUDA** build, which takes the
GENERIC table. The HIP build takes the RDNA1 table. Both are measured here.

## Files

| file | what |
|---|---|
| `q4k_mmvq.cpp` | standalone replica of `mul_mat_vec_q` (Q4_K, ncols_dst=1) with `NWARPS`/`ROWS` as template parameters + minimal GGUF reader (real gemma-2b Q4_K tensors) + double-precision CPU reference |
| `q4k_mmvq.exe` | built replica |
| `bench_baseline.ps1` | llama-bench on both builds, takes/releases `gpu.lock` |
| `run_sweep.ps1` | replica sweep under `gpu.lock` |
| `logs/` | raw output |
| `results.md` | the numbers |

## Build / run

```
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe --offload-arch=gfx1010 -O3 q4k_mmvq.cpp -o q4k_mmvq.exe'
set PATH=D:\Ai_Progs\rocm-sdk\bin;%PATH%
q4k_mmvq.exe --gguf D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf --list
q4k_mmvq.exe --gguf ... --tensor blk.0.attn_q.weight --sweep --iters 60 --rounds 3
```
