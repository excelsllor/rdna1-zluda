# Наши 61 коммит на ветке RDNA1_Doman (для ручного переноса)

База отсчёта: `origin/main` = 50203b0 (48 чужих коммитов, НЕ влиты).
Ветка: `RDNA1_Doman`, HEAD = 565b051 Journal: GEMV acceptance formally PASS (event 260-327 GB/s, gate 4/4); track B2 GEMV closed, next lever is CPU dispatch

Порядок — от старых к новым (удобно для cherry-pick).

| # | hash | subject |
|---|---|---|
| 1 | `f18418f` | Local RDNA1 lab journal: stock baseline, tuned rocBLAS 7.1.1 uplift (7.81/6.68/4.21 TF) |
| 2 | `28a611e` | Local launcher: D-paths (rocm-sdk, target, caches) for this machine |
| 3 | `7ae5498` | RDNA1 A1: version module cache key on compiler inputs (shims+ockl+ptx_impl); add build-fast.cmd |
| 4 | `517c5f0` | RDNA1 A2: ZLUDA_DUMP_DIR hook + ldmatrix x1/x1_trans shims, named TODOs |
| 5 | `98317ea` | RDNA1 A3: ZLUDA_WAVE64 WGP/CU switch + wave64 in cache key (WGP runs but wrong math, CU stays default) |
| 6 | `5bbd811` | RDNA1 A4: FMF contract+reassoc on fadd/fmul/fsub/fma (Normal); pre-A4 check proves K-loop anomaly is pre-existing |
| 7 | `2a19ac3` | RDNA1 A5.1: cp.async 16B as 2xi64 + nontemporal on L2-only loads |
| 8 | `343cd65` | Remove Vulkan section and report |
| 9 | `757b8b3` | RDNA1 A5.2: map cp.async wait_group/wait_all to s.waitcnt(0) |
| 10 | `bc86b46` | Fix bytes literal in waitcnt intrinsic name |
| 11 | `29971e7` | RDNA1 A5: cp.async split+nontemporal kept, waitcnt reverted (measured -1-2%); add E/F/G tracks and tool list |
| 12 | `f455df9` | Journal: A-backlog consolidated from research sections 3-12 |
| 13 | `5920e2a` | Merge friend updates (P0/P1 tracks, zluda_ops, portable launcher) |
| 14 | `4dc77e3` | Journal: friend merge 1211bc2, PCIe 4.0 re-run, GEMV/decode numbers |
| 15 | `ae29d0f` | Journal: HH accumulation with override (14.42 TF), 2048 anomaly noted |
| 16 | `4a523c7` | Journal: 2048 HH anomaly solved (thermal throttling), cold 16.41 TF |
| 17 | `633fec0` | Journal: full measurement table 2026-11-25 (PCIe 4.0, GEMV, decode, HH) |
| 18 | `3d3e721` | Journal: llama.cpp battle table (Vulkan 311/45.8, HIP/CUDA pending) |
| 19 | `7b5486a` | Journal: prism-llama cross-check (379/39.5 vs ours 311/45.8) |
| 20 | `74fdd09` | Journal: §18 B1 Tensile-generation plan (rdna1-tensileplan report: 4115 MAC solutions, seed-parser + narrowed space + risks) |
| 21 | `4cabb35` | B1 step 1: parse_mac.py + logic_seed (4115 MAC solutions, 6/6 spot-checks OK, library untouched) |
| 22 | `8da741e` | Journal: B1 step 3 - Tensile pinned to 4.44.0 (0c8314d4), CLI verified on Windows |
| 23 | `c5c1cde` | Journal: §10 note - clean re-run of all 3 backends planned (parallel builds skewed HIP run2) |
| 24 | `a844401` | Journal: §10 HIP results pp232/tg48.9 on stock + hip-llama root causes (rocblas age gap, offload-arch gap) |
| 25 | `ba8272d` | Journal: §10 CUDA/ZLUDA results pp161.8/tg47.4 (PTX-only 86-virtual, 3 clean cold runs) |
| 26 | `e98082a` | Journal: B1 step 4a smoke PASS - full Tensile 4.44.0 cycle on Windows (R5 closed) |
| 27 | `aa574f3` | Journal: smoke kernels validated PASSED + override mechanism reverse-engineered |
| 28 | `18290ef` | B1 transfer: MAC configs from RDNA3/RDNA2 donors (8455 parsed, transfer_seeds.csv priorities, journal §19) |
| 29 | `e751adc` | B1 transfer test series: regen seeds with trans + t1 configs, launched HH-first |
| 30 | `f4fec03` | Journal: work queue agreed (kernels t1 -> track A polish -> track B) |
| 31 | `64cbca4` | Journal: conditional priority - full Two-Stage first if t1 is GO |
| 32 | `b9c9575` | Transfer end-to-end proven: delivery mechanism via dat+co basename match, k1/k2 correct at 4.1-4.5 TF vs tuned 5.5 |
| 33 | `8451f8f` | Transfer verdict: NO-GO vs tuned (end-to-end proof); override stride key finding; mechanism documented |
| 34 | `dbc9f3c` | Transfer verdict FINAL: NO-GO vs tuned (end-to-end proof); mechanism documented; moving to track A |
| 35 | `2139293` | A3 wave64: correct shim semantics (shfl/ldmatrix lane wrap + base, sreg_laneid mask); rebuild-shims.cmd for local bitcode builds |
| 36 | `d04a15d` | Journal: A3 verdict - wave64 not fixable at shim level (guest warp-structure assumption); local shim rebuild unlocked |
| 37 | `1a65265` | Fix correctness.py K-loop test (wrote only 32-column strip): '68.36 known issue' was uninitialised memory, real fp16 err 0.028 |
| 38 | `ace4780` | Journal §20: A-track closure table (A1 accepted, A2 accepted, A3 won't-fix at shim level, A4 correctness-only, A5.1 kept, A5.2 reverted, K-loop closed as test bug) |
| 39 | `6f7b17b` | B2 baseline: GEMV/skinny at 11-46% of memory ceiling (bf16 worst at 11%); skinny tuning series launched |
| 40 | `448b633` | B2: skinny Tensile tuning is a dead end (-13..-29%); fp16-acc gives 1.21x on GEMV; cublasSetMathMode API gap found |
| 41 | `42da716` | docs: executable plan for tracks G (runtime) and C (attention/autotune) - measurement methodology, PDH/WPR-based profiling on Windows, priorities |
| 42 | `b9817a4` | B2 root cause: bf16 (BB_HPA) never tuned on gfx1010 (28-30 sols/92-148 keys vs HH_HPA 551/4395); GEMV orientation is N=1 not M=1 |
| 43 | `882f44e` | docs: executable plan for tracks E (RDNA1 low-level ISA) and F (compiler) - gfx1010 instruction matrix from llvm-mc, ceiling arithmetic, live/dead verdicts |
| 44 | `cfa6717` | Journal: plans E/F+G/C committed; gfx1010 ISA matrix and 9.75/19.5 TF ceilings; correction - E0 claim was false (cache key does hash shim .bc) |
| 45 | `b39563f` | docs: empirical CUDA-stack compatibility map on ZLUDA (~105 checks across 9 areas, 56 OK / 36 FAIL / 3 WRONG / 6 CRASH) |
| 46 | `67d363b` | B2: bf16 hypothesis disproved - bf16 routes to HB (Half) kernels; lazy map has no BB_HPA placeholder at all (tuning BB is a no-op) |
| 47 | `8c66150` | B2 WIN: bf16 GEMM 1.59x (4.14->6.59 TF) by adding missing BF16 branch to lazy map; verified rel 1.66e-3 |
| 48 | `c33f195` | Journal: bf16 cross-check vs repo - our 6.59 TF beats native 4.42 but friend's fp32-emulation is 7.92; paths are complementary |
| 49 | `4ecbc0c` | B2: dense BB coverage all 4 transposes (1.61x bf16 GEMM, 6.64 TF) - native plateau reached; N=1 gemv needs own kernel |
| 50 | `b3d0860` | B2 SHIPPED: bf16 lazy-map patch installed to production with backup; +56% bf16 GEMM (4.21->6.60 TF) at 1024/2048/4096, full regression green |
| 51 | `b25f7a0` | B2: implement cublasSgemv_v2 (was NOT_SUPPORTED) via rocblas_sgemv - fixes broken BLAS level-2, fp32 mv now 215 GB/s |
| 52 | `e0f1db2` | Journal: cublasSgemv_v2 implemented (was absent); fp16/bf16 mv uses gemm_ex M=1 with no tuned keys - next target |
| 53 | `2eeacd3` | B2: M=1 Tensile kernels are a dead end (ProblemSizeEqual unregistered, placeholder not selected, kernels not faster); prod restored and healthy |
| 54 | `b035264` | bench: GEMV acceptance suite (correctness/perf/compare gate >=250 GB/s) + regression harness + acceptance doc |
| 55 | `c2e36ed` | docs: GEMV shim integration plan (intercept point, hsaco load from Rust, verified prototype 336-382 GB/s vs 25 baseline) |
| 56 | `caba171` | Journal: gemma-2b Q4 baseline (133 tok/s) - FORCE_CUBLAS changes nothing, llama.cpp never reaches cuBLAS so M=1 kernel cannot help Q4 path |
| 57 | `a9a293e` | Journal: FORCE_CUBLAS is compile-time (env test was void); forcing llama.cpp through fp16 GEMV on Q4 = 8x traffic, 4x slower; right form is own Q4_K matvec |
| 58 | `0a27d58` | B2: own GEMV M=1 kernel integrated into cublas shim (lm_head 26.9->314.5 GB/s, 11.7x); strided-batched batch=1 intercept; fallback 36/36 |
| 59 | `c84b243` | Journal: GEMV kernel 11.7x on lm_head but decode unchanged (36.6 tok/s) - decode is CPU-dispatch bound at 91us/op, GPU gains hidden |
| 60 | `feb99ad` | bench: fix acceptance gate - 4-tuple shapes (DEFAULT_SHAPES crashed) + gate on kernel time (sync includes ~70us/call overhead); ACCEPT PASS 4/4 |
| 61 | `565b051` | Journal: GEMV acceptance formally PASS (event 260-327 GB/s, gate 4/4); track B2 GEMV closed, next lever is CPU dispatch |
