# HIP GEMV for RX 5700 XT (gfx1010, RDNA1, wave32)

`y[m,n] = sum_k x[m,k] * w[n,k]` — row-major, i.e. C = A·Bᵀ. Types fp16 / bf16 / fp32.

Self-contained: one .cpp, no rocBLAS, no patches to anything outside this directory.

## Build

```bat
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul ^
 && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe --offload-arch=gfx1010 -O3 gemv_hip.cpp -o gemv_hip.exe'
```

`vcvars64` is needed for the MSVC STL headers. ~50 s, because the sweep instantiates
~330 kernel variants.

## Run

`D:\Ai_Progs\rocm-sdk\bin` must be on `PATH` (`amdhip64_7.dll`), else the exe dies with
`0xC0000135`.

```bat
set PATH=D:\Ai_Progs\rocm-sdk\bin;%PATH%

gemv_hip.exe --mode bwprobe                                  :: raw read ceiling
gemv_hip.exe --mode sweep --dtype fp16 --m 1 --n 4096  --k 4096 --iters 40
gemv_hip.exe --mode best  --dtype fp16 --m 1 --n 11008 --k 4096 --iters 100 --rounds 3 --pause 5000
gemv_hip.exe --mode only  --dtype fp16 --m 8 --n 4096 --k 4096 --only 128,2,1,8,1
```

`--only th,rows,split,mm,kern` pins one exact config; repeatable.

## Config space

| field | meaning |
|---|---|
| `kern=0` | row-group kernel: block = `ROWS` thread groups of `THREADS/ROWS`, one weight row each. `SPLIT` slices K, fp32 `atomicAdd` + finalize pass. |
| `kern=1` | multi-row register-blocked: all threads cooperate on `ROWS` rows; `x` is loaded once per k-chunk and reused across rows and across `MM` activation rows held in registers. |
| `th` | 128 / 256 / 512 |
| `rows` | 1 / 2 / 4 / 8 (16 for kern=0) |
| `split` | 1 / 2 / 4 / 8 |
| `mm` | 1 / 2 / 4 / 8 (only kern=1, M=8) |

## Frozen winners (`kFrozen[]` in the source)

Median of 100 iterations, 3 rounds 5 s apart. Peak = 448 GB/s spec;
**421 GB/s = measured streaming-read ceiling** (`--mode bwprobe`, 95 % of spec),
which is the real 100 % column for this workload.

| dtype | M | N | K | th | rows | split | mm | kern | ms | GB/s | %448 | %ceiling | rel_fro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 1 | 4096 | 4096 | 256 | 2 | 1 | – | 0 | 0.0880 | 381.3 | 85.1 | 90.5 | 2.05e-04 |
| fp16 | 1 | 11008 | 4096 | 512 | 4 | 1 | – | 0 | 0.2290 | 393.9 | 87.9 | 93.5 | 2.08e-04 |
| fp16 | 8 | 4096 | 4096 | 128 | 2 | 1 | 8 | 1 | 0.1034 | 325.8 | 72.7 | 77.4 | 2.08e-04 |
| bf16 | 1 | 4096 | 4096 | 512 | 4 | 1 | – | 0 | 0.0912 | 367.9 | 82.1 | 87.4 | 1.65e-03 |
| bf16 | 1 | 11008 | 4096 | 512 | 4 | 1 | – | 0 | 0.2362 | 381.9 | 85.2 | 90.7 | 1.65e-03 |
| bf16 | 8 | 4096 | 4096 | 256 | 2 | 1 | 1 | 1 | 0.0991 | 340.0 | 75.9 | 80.7 | 1.66e-03 |
| fp32 | 1 | 4096 | 4096 | 256 | 1 | 1 | – | 0 | 0.1738 | 386.2 | 86.2 | 91.7 | 1.01e-07 |
| fp32 | 1 | 11008 | 4096 | 512 | 2 | 1 | – | 0 | 0.4623 | 390.2 | 87.1 | 92.7 | 1.01e-07 |
| fp32 | 8 | 4096 | 4096 | 256 | 2 | 1 | 1 | 1 | 0.1900 | 354.7 | 79.2 | 84.2 | 1.03e-07 |

Round-to-round spread: 0.20 – 0.68 %.

## Correctness

CPU reference in `double`, compared against the GPU output:
`rel_fro` above, `max_abs` = 6.2e-2 (fp16) / 5.0e-1 (bf16) / 3.1e-5 (fp32).
Those maxima are exactly **one ulp of the output dtype** at |y|≈64–256, i.e. the
kernels are correct up to the final narrowing store.

## Timing methodology

Per-iteration `hipEvent` pairs, p50 over N iterations, best round of 3 (5 s pause
between rounds). `p10/p50/p90` in the log show the kernel time is stable to ±3 %.
Note: the machine-wide wall clock per call is ~22 µs higher than p50 because of
host-side launch cost (measured: `--burst 4` cuts the per-kernel figure to
0.0936 ms for fp16 M=1, vs 0.1098 ms at `--burst 1`).
