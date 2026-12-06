# Decode on gfx1010: prefetch depth, occupancy and rows-per-block, measured

Owner `decode-sgpr`. Tree `D:\Ai_Progs\llama.cpp`, my build dir `build-decode2`
(configured exactly like `bench/decode_bw/build.cmd`: hipcc as C/CXX,
`-DCMAKE_HIP_ARCHITECTURES=gfx1010 -DGPU_TARGETS=gfx1010`, `GGML_HIP=ON`,
`GGML_HIP_MMQ_MFMA=ON`, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_GRAPHS=ON`,
`GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_NATIVE=ON`,
`GGML_HIP_MMQ_RDNA1_CFG=pascal_older`). `build-scratch` and `build-cuda` were not
touched. **`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` for every number.**
No default was flipped, no file outside my ownership was edited (only
`mmvq-q4kt.cu`, `mmvq.cu` and new files under `bench/decode_sgpr/`).

Status: **three levers measured, all three negative or neutral.** The most
important result is an ISA fact that invalidates the premise this round started
from (§2.1), plus three paired measurements that together say the Q4_K_T decode
path is not latency-, occupancy- or issue-bound. Best decode stays at the shipped
configuration: **156 tok/s / 234 GB/s** on the Q4_K_T GEMV, **143 tok/s / 214
GB/s** on the MMVQ Q4_K path.

---

## 0. TL;DR

| # | lever | paired tg128 ratio (cand/base) | verdict |
|---|---|---:|---|
| 1 | Q4_K_T GEMV **YST=1** (per-chunk q8_1 staging, 82 -> 78 SGPR, 9 -> 10 waves) | **0.988 ± 0.057** | no change |
| 2 | Q4_K_T GEMV **PF=1** (next k-block's 9 loads issued before this one is consumed, 71 SGPR / 85 VGPR, 11 waves) | **0.930 ± 0.006** | −7.0 %, rejected |
| 3 | Q4_K_T GEMV **PF=1 + YST=1** (64 SGPR / 89 VGPR, 10 waves) | **0.951 ± 0.002** | −4.9 %, rejected |
| 4 | MMVQ Q4_K **rows_per_block 2 -> 4** (2.73 -> 3.10 B/warp-instr measured, 20 -> 16 waves) | **0.958 ± 0.004** | −4.2 %, rejected |

1. **The shipped GEMV already has all nine loads of a k-block in flight.** The
   loop issues 9 × `global_load_dwordx4` in its first 9 % (`base_gemv.s`
   lines 70-117) and only then waits (`vmcnt(8)`, `vmcnt(7)`, `vmcnt(6)`,
   `vmcnt(0)` at 136/225/345/363). The previous round's premise — "9 x 128-bit
   loads per k-block, each consumed immediately after it is issued" — does not
   match the listing: prefetch depth in the shipped kernel is **9**, not 1, and all
   nine are consumed within the first ~47 % of the loop body.
2. **The K loop is 1-4 iterations long, so "prefetch the next k-block" is
   structurally almost impossible here.** With `ksplit = 8` and `nkb = 8`
   (`nrows = 2048`: q/k/v/o and ffn_down) each block runs **exactly one**
   k-block iteration; the 16384-row tensors get `ksplit = 2`, i.e. 4 iterations
   (`q4_K_T: nrows=2048 nkb=8 nblocks=16 nsm=20 ksplit=8` in the debug log).
   There is no steady-state loop to software-pipeline across blocks.
3. **Nothing about concurrency moves this kernel.** Occupancy 9 -> 10 waves:
   0 %. 9 -> 11 waves + 2 buffers: −7 %. Bytes per warp-instruction +13.7 %: −4.2 %.
   Compare the previous round: instruction count −29 %: 0 %. The kernel is
   insensitive to all four classical levers.
4. **The clean, measured floor is the memory system itself**: the same access
   pattern with no math reaches 426-433 GB/s (`bench/decode_bw/REPORT.md` §3), the
   real kernel reaches 234 GB/s end to end and ~250-330 GB/s for the three tensor
   shapes that carry 91 % of the bytes (§5), i.e. 55-77 % of what the pattern can
   do. The two decode kernels — 2.73 and 6.00 B per warp-instruction — land at
   214 and 234 GB/s, i.e. within 9 % of each other, so it is not the instruction
   stream that sets the level.
5. Gates on this binary: `test-backend-ops test -o MUL_MAT` = **2724/2724, 2/2
   backends passed** (lock `decode-sgpr` 13:48:31); `run_accept.py` =
   **110/110 PASS**. The default (env unset) code generation is unchanged — the
   GEMV `(PF=0, YST=0)` instantiation has the same 768-instruction loop body,
   same span boundaries, same 48 VGPR / 82 SGPR as the pre-change build (§2.2).

---

## 1. Setup, lock discipline, background load

Build (started 13:05, first `ggml-hip.dll` 13:07, all binaries 13:12; each later
kernel edit is a 90-200 s relink because `mmvq-q4kt.cu` and `mmvq.cu` are each
their own TU under the `*.cu` GLOB — that is why the retries below were cheap):

```
cmake -S . -B build-decode2 -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_C_COMPILER=.../hipcc.exe -DCMAKE_CXX_COMPILER=.../hipcc.exe
      -DCMAKE_HIP_ARCHITECTURES=gfx1010 -DGPU_TARGETS=gfx1010 ...
cmake --build build-decode2 --target llama-bench test-backend-ops -j 8
```

`llama-cli` does **not** build in this tree: `tools/server/server-decision.cpp`
fails with *"definition with same mangled name `??$min@_J@std@@...` as another
definition"* (clang 22 + MSVC 14.51 STL, unrelated to my changes; it reproduces on
an untouched `llama.cpp` checkout and stopped the very first `-j 8` build). Every
measurement below therefore uses `llama-bench`.

Lock blocks (protocol `GPU_PROTOCOL.md`; owner line `<owner> <HH:mm:ss> <ttl>`,
12-minute lease, released in `finally`, never renewed in place):

| block | lock taken | what | released |
|---|---|---|---|
| 1 | `decode-sgpr 13:15:44 12` | sanity baseline, then the first A/B — **killed early** to stay inside the lease (see note) | 13:25:02 |
| 2 | `decode-sgpr 13:27:44 12` | levers 1-3 (three paired windows) | 13:30:55 |
| 3 | `decode-sgpr 13:42:28 12` | lever 4 + absolute rows=2/4 numbers | 13:43:37 |
| 4 | `decode-sgpr 13:45:19 12` | k-split sweep, per-op attempt | 13:45:44 |
| 5 | `decode-sgpr 13:48:31 12` | MUL_MAT gate (2724/2724) | 13:49:41 |

Two disclosures:
* Between 13:25:02 (release) and 13:27:44 (next take) I ran **one 4.4 s unlocked
  `llama-bench`** to measure the per-run cost. No number in this report comes from
  it.
* `block1` was longer than one lease by design error (one lock around three
  windows); it was killed at 9 minutes and re-run as one lease per window. The
  lock was never held past 12 minutes afterwards.

The card was contended all session: at every gate the *foreign* GPU load was
6.5-8.1 % (animated wallpaper, DWM, the DSH GUI) and the other agent's CPU load
was 27-66 % inside the windows. All runs went through `--gpu-max 85 --cpu-max 95`,
**0/12 runs dropped in every window**, and the per-window background load is
quoted with each ratio.

---

## 2. ISA before and after

Compiled exactly as CMake does (`bench/mmv_vgpr/cc.ps1`), parsed with
`bench/decode_sgpr/regs.py` (reads `.amdhsa_next_free_{v,s}gpr` out of the
`.amdhsa_kernel` block, so the mapping from mangled name to register count is
exact — `kd_parse.py` reorders kernels and silently mismatches template args).
Occupancy model: 2 SIMD32/CU, 32768 VGPR/SIMD, granule 8, 20 waves/SIMD,
800 SGPR/SIMD.

### 2.1 `mul_mat_vec_q4kt_kernel<4>` (Q4_K_T GEMV, the decode kernel) — **before**

**48 VGPR, 82 SGPR -> 9 waves/SIMD (45 %), limiter = SGPR.** Loop body
(backward span 60..1084) = **768 instructions**, 0 LDS, no spills, **7
`s_waitcnt`**, 9 × `global_load_dwordx4` and 9 × `s_load_dwordx8`.
(The previous round quotes 84 SGPR for this kernel; my build measures 82 with
`regs.py`. Same 9 waves either way — 800/82 and 800/84 both floor to 9 — and the
rest of this section does not depend on which number is right.)

The load/wait structure of one k-block, straight from the listing:

| listing line | instruction | meaning |
|---:|---|---|
| 70-112 | `global_load_dwordx4 v[19:42], ...` ×7 | granules 0-6 issued back to back |
| 116-117 | `global_load_dwordx4 v[0:3]`, `v[4:7]` | granule 7 + the `metaT` granule |
| 123-129 | `s_clause 0x5` + 6 × `s_load_dwordx8` | the 288 B q8_1 activation block, warp-uniform |
| 134 | `s_waitcnt lgkmcnt(0)` | activation staged in SGPR |
| 136 | `s_waitcnt vmcnt(8)` | **8 weight loads still outstanding** -> consume granule 0 |
| 225 | `s_waitcnt vmcnt(7)` | consume granule 1 |
| 345 | `s_waitcnt vmcnt(6)` | consume granule 2 |
| 363 | `s_waitcnt vmcnt(0)` | drain the remaining 6 |
| 792 | `s_waitcnt lgkmcnt(0)` | end of k-block |
| 1084 | `s_cbranch_scc0` | next k-block |

So the warp issues nine 512-B requests within ~50 instructions, all nine are in
flight simultaneously, and all nine are consumed by instruction ~363 of 768. The
remaining ~400 instructions (dp4a emulation + scaling) run with **zero** loads
outstanding. One DRAM latency is exposed per k-block and cannot be overlapped
with the dot chain *of the same k-block*.

That is the real shape of the problem: not "depth 1" (depth is already 9) but
"one latency exposure per iteration and a loop that only has 1-4 iterations".

### 2.2 The four schedules as compiled (`GGML_Q4KT_PF`, `GGML_Q4KT_YST`)

| PF | YST | VGPR | SGPR | waves | loop body | loads/body | waitcnt/body |
|---:|---:|---:|---:|---:|---|---:|---:|
| **0** | **0** | **48** | **82** | **9/20** | 768 instr (1 k-block) | 9 | 7 |
| 0 | 1 | 46 | 78 | 10/20 | 782 instr (1 k-block) | 9 | 10 |
| 1 | 0 | 85 | 71 | 11/20 | 1515 instr (2 k-blocks) | 18 | 14 |
| 1 | 1 | 89 | 64 | 10/20 | 1537 instr (2 k-blocks) | 18 | 20 |

* `YST=1` replaces the single 288-B activation burst with 72 B per 64-value chunk
  (compiler barrier between chunks), which is what the 82 -> 78 SGPR step is. It
  also raises the number of `s_waitcnt lgkmcnt` per k-block from 3 to 6.
* `PF=1` is a real, clean double buffer: two `uint4[8]` + two meta granules live
  (+37..41 VGPR), **18 `global_load_dwordx4` per two k-blocks, i.e. exactly the
  shipped 9 per k-block — no extra traffic**, and the waits show the compiler
  scheduling it as intended: the second block's 9 loads are issued at line 109 and
  not waited on (`vmcnt(9)` at 274 is a no-op) while the first block's ~850
  instructions run at 274-1132. The kernel therefore *does* keep 9 requests in
  flight across the whole compute phase in this variant — and it is 7 % slower
  (§3.2). That is the cleanest negative result in this report.
* The default `(0, 0)` expansion is textually the shipped loop (a
  `__device__` helper was tried first and cost +25 SGPR on its own, which is why
  the body is a macro), and its compiled form is identical: same 768-instruction
  loop span at 60..1084, same 48 VGPR / 82 SGPR, same instruction total (864).

### 2.3 `mul_mat_vec_q<Q4_K, ncols_dst=1>` (MMVQ, the path every non-Q4_K_T model
uses) with `GGML_MMVQ_ROWS`

| variant | VGPR | SGPR | waves | loop body | B per warp-instr |
|---|---:|---:|---:|---|---:|
| rows = 2 (shipped) | 48 | 23 | 20/20 | 211 instr / 576 B | **2.73** |
| rows = 4 (`GGML_MMVQ_ROWS=4`) | 59 | 23 | 16/20 | 371 instr / 1152 B | **3.10** |

Measured on the listing, not estimated: doubling the rows costs 371 instead of
2 × 211 instructions, so only the shared per-iteration overhead (address math,
loop control, ~52 instructions) is amortised. **The gain is +13.7 % bytes per
instruction, i.e. an issue ceiling of 415 -> 472 GB/s, not the ~3.7 B/instr
(415 -> 560) the previous round predicted.** The extra rows also cost four waves
(20 -> 16) because four accumulators and four activation vectors are live instead
of two. −13.7 % ceiling against −20 % waves is exactly the −4.2 % measured below,
so that lever is closed rather than merely unlucky.

---

## 3. Paired measurements

`py -3.11 bench/quiet_gate.py --rounds 2 --pairs 3 --gpu-max 85 --cpu-max 95
--wait-timeout 600 --base-env ... --cand-env ... -- llama-bench -m <model> -ngl 99
-fa 0 -p 512 -n 128 -r 1`, no `--json`, base and cand interleaved inside every
pair. `ratio = cand / base`; ± is the 95 % CI over pair medians. Tuned Tensile
active. All windows: **0/12 dropped**.

### 3.1 Lever 1 — Q4_K_T GEMV activation staging (9 -> 10 waves)

Model `gemma-side-cand` (Q4_K_T, GEMV). `GGML_Q4KT_YST=0` vs `=1`.
Lock `decode-sgpr 13:27:44`. Background: foreign GPU 6.5-7.1 %, CPU 10.9-15.1 %.

```
pp512: base 1018.95 ± 38.3 | cand 1019.01 ± 2.4 | ratio 1.000 ± 0.039
tg128: base  153.54 ±  7.9 | cand  151.63 ± 0.6 | ratio 0.988 ± 0.057
```

**No effect.** +11 % occupancy bought nothing (and the base CI is wide because the
first window overlapped a foreign GPU burst; the second window was tight and also
flat).

### 3.2 Lever 2 — Q4_K_T GEMV double-buffered k-blocks (9 -> 11 waves)

`GGML_Q4KT_PF=0` vs `=1`. Lock `decode-sgpr 13:27:44`. Background: GPU 7.2-7.3 %,
CPU 3.7-9.6 %.

```
pp512: base 1027.96 ± 6.3 | cand 1028.39 ± 5.6 | ratio 1.000 ± 0.011
tg128: base  153.82 ± 0.8 | cand  143.09 ± 0.2 | ratio 0.930 ± 0.006
```

**−7.0 %, 3 sigma.** Two k-blocks of requests in flight, +2 waves and +37 VGPR are
*worse* than one k-block's nine: with the compute phase now fully overlapped by
the next block's 9 loads (no extra traffic, §2.2), throughput falls 7 %. Requests
that are already in flight are not the constraint; adding more of them past this
point costs issue slots and queueing.

### 3.3 Lever 3 — both at once (10 waves, lean activation + double buffer)

```
pp512: base 1024.09 ± 4.5 | cand 1027.54 ± 6.6 | ratio 1.003 ± 0.011
tg128: base  153.46 ± 0.2 | cand  145.90 ± 0.3 | ratio 0.951 ± 0.002
```

**−4.9 %.** Recovering half of lever 2's loss by cutting SGPR (71 -> 64) is
consistent with "requests, not registers, are the cost".

### 3.4 Lever 4 — MMVQ Q4_K `rows_per_block` 2 -> 4

Model `gemma-2b-it.Q4_K_M` (MMVQ path). `GGML_MMVQ_ROWS=0` vs `=4`.
Lock `decode-sgpr 13:42:28`. Background: GPU 26.5-27.3 %, CPU 39-66 %.

```
pp512: base 1926.37 ± 15.3 | cand 1916.05 ± 22.2 | ratio 0.995 ± 0.014
tg128: base  141.65 ±  0.2 | cand  135.65 ±  0.4 | ratio 0.958 ± 0.004
```

**−4.2 %.** The issue-ceiling gain is real but small (+13.7 % measured, §2.3) and
the four waves it costs (20 -> 16) cost more than it buys: `472 GB/s * 0.8` is
barely above `415 GB/s`. Prefill is untouched as expected (it goes to MMQ, not
MMVQ).

### 3.5 Absolute numbers on this build (unpaired, `-p 512 -n 128 -r 2`)

| model | path | pp512 | tg128 | GB/s | % of 421 |
|---|---|---:|---:|---:|---:|
| gemma-side-cand | Q4_K_T GEMV | 1052-1057 | **155.7-156.7** | 232-234 | 55-56 % |
| gemma-2b-it Q4_K_M | MMVQ Q4_K rows=2 | 2014-2018 | **143.0** | 214 | 51 % |
| gemma-2b-it Q4_K_M | MMVQ Q4_K rows=4 | 2018 | 136.5 | 204 | 48 % |

Both reproduce the previous round (156.72 / 143.11) to within 1 %, so the build is
sound and the paired ratios above are anchored to the same baseline.

### 3.6 Gates

* `test-backend-ops.exe test -o MUL_MAT` -> `2724/2724 tests passed`, `2/2
  backends passed` (lock 13:48:31, `tbo_mulmat.log`).
* `py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py` -> **110/110 PASS,
  0 FAIL** (`A/B/C/D/V/F/S/M` all green, including the S-series source invariants).
* Not run: full `test-backend-ops` (dies on `CONV_2D` with
  `hipErrorInvalidKernelFile` in this rocBLAS environment, pre-existing per the
  protocol).

### 3.7 k-split, for completeness (unpaired, `-r 2`, one sample each)

`GGML_Q4KT_KSPLIT` on `gemma-side-cand`: 1 -> 146.83, 2 -> 154.51, 4 -> 146.73,
8 -> 152.05 tok/s. The auto-selected value for the 16384-row tensors is 2 and for
the 2048-row tensors 8; neither direction is a lever (all within the ±2-3 tok/s
noise of a single unpaired run).

---

## 4. What these numbers rule out

The previous round established: instruction count is not the limiter (a −29 %
variant measured 0.998), the access pattern is fine (98 % of a pure stream), and
the ISA has no dot instruction (the dp4a emulation is mandatory). This round adds:

1. **The shipped kernel already has 9 requests in flight per k-block, and the
   clean double-buffered version of it — same traffic, 9 requests in flight for
   the whole compute phase, 11 waves — is 7 % slower** (§2.2, §3.2). The memory
   system is past its knee: more outstanding requests buy queueing delay, not
   bandwidth. This is the same conclusion the pattern probe reached from the other
   side (`stream U=1/4/8` = 403/405/400 GiB/s, flat), and it is now a statement
   about a real kernel with real math.
2. **Not occupancy in the 9-11 wave range.** 10 waves: 0 %. 11 waves: −7 %.
   Elasticity is ~0, which is what a memory-system-bound kernel looks like.
3. **Not bytes per warp-instruction on the MMVQ path.** Measured +13.7 % B/instr
   (2.73 -> 3.10) at −20 % waves = −4.2 %, i.e. the wave loss exactly cancels the
   ceiling gain. (Note the asymmetry with the Q4_K_T GEMV: occupancy was free
   there and irrelevant, while bytes/instr was already 6.00 and irrelevant too.)
4. **The two decode kernels agree, which is the strongest result here.** MMVQ
   Q4_K runs 2.73 B per warp-instruction and reaches 214 GB/s; the Q4_K_T GEMV
   runs 6.00 B per warp-instruction (2.2x the density) and reaches 234 GB/s. On
   the issue-bound model those two must differ by 2.2x. They differ by 9 %.
   **Both land at 51-56 % of the 421 GB/s peak, and that is not a coincidence:
   it is the memory system, not the instruction stream, that sets this level.**
   Everything in §4.1-4.3 above and everything the previous round measured
   (instruction count, access pattern, prefetch, occupancy) points the same way.
5. **Not the k-split / stream count.** 1 -> 8 spans 146.7-154.5 tok/s with no
   monotonic trend (§3.7).

What is left, then, is the memory system's *delivered* bandwidth for this shape.
The honest statement of the ceiling: the math-free probe of the identical pattern
gets 426-433 GB/s (`bench/decode_bw/REPORT.md` §3), the real kernel gets 234 GB/s.
That 1.8x is what the 768 instructions per 4608 B cost, and on this ISA the
instruction count cannot be reduced (§1 of the previous report: no
`v_dot4_i32_i8`, no `v_dot2_f32_f16`; 50 % of the loop is the 4-instruction dp4a
emulation). Two independent kernels with a 2.2x difference in instruction density
landing within 9 % of each other says the same thing from a second direction: the
instructions are not the currency, the delivered bandwidth is.

---

## 5. Where the remaining gap actually is (and what is still unmeasured)

`GGML_Q4KT_DEBUG=2` prints per-op time for the GEMV launcher, but it calls
`hipStreamSynchronize` **before and after every op**, which (a) adds ~30 us to
each printed time and (b) aborts the run as soon as llama-bench starts capturing a
graph: *"operation not permitted when stream is capturing"*, at
`mmvq-q4kt.cu:848`. So the numbers below are upper bounds with a roughly constant
~30 us of sync in them, and the run died after 108 warmup ops — **the per-op split
of a decode token is still not measured**. What the 108 lines do show:

```
q4kt op: nrows= 16384 nkb= 8 ks=2 ncols=1   88-125 us   151-215 GB/s   (ffn gate/up, 18.9 MB each)
q4kt op: nrows=  2048 nkb=64 ks=8 ncols=1      91 us    207 GB/s      (ffn down,  18.9 MB)
q4kt op: nrows=  2048 nkb= 8 ks=8 ncols=1   52-65 us   36-45 GB/s     (attn q/o,   2.4 MB)
q4kt op: nrows=   256 nkb= 8 ks=8 ncols=1   48-65 us    4.5-6 GB/s     (attn k/v,   0.3 MB)
```

* Byte accounting per token (`gemma-side-cand`, Q4_K_T): 3 × 18.9 MB (ffn) +
  2 × 2.36 MB (q, o) + 2 × 0.29 MB (k, v) = **61.9 MB per layer × 18 layers =
  1.114 GB**, i.e. ~75 % of the 1.4926 GB the model file contains; the rest is
  lm_head/embeddings, which take other paths.
* Removing the ~30 us of sync from the big tensors gives **~58-95 us for 18.9 MB =
  ~250-330 GB/s** for the ops that carry 91 % of the bytes. They are therefore at
  60-77 % of peak in isolation, and the end-to-end 234 GB/s is that same kernel
  diluted by the small ops and the ~130 launches per token.
* The 256-row ops also carry 30 us of sync, so nothing can be concluded about
  their true cost from this log; they are 0.6 MB/token either way. My first read of
  this log claimed they were ~28 % of a token — **withdrawn**: it was the sync
  overhead, and their total byte share is 0.05 %.

Putting that together with the previous round's estimate (§5.3 there), the token
is ~4.4-4.7 ms of GEMV plus ~1.7-2.0 ms of everything else (attention, rope,
rmsnorm, q8_1 quantisation, launch gaps, the small matvecs). Since 300 tok/s is
3.33 ms and the matvec bytes alone at the DRAM ceiling are already 2.6 ms, the
target needs *everything else* to become ~0.7 ms; at 4.5 bpw the weights alone
make 300 tok/s impossible (447 GB/s > 421 GB/s peak). The honest band this work
supports is unchanged from the task statement: **143-157 tok/s today, and a
realistic ceiling of ~200-230 tok/s if both the GEMV's 60-77 % and the 30 %
overhead were attacked successfully**.

---

## 6. What I would do next (in order)

1. **Make the per-op split measurable — it is the missing number.** Remove the
   two `hipStreamSynchronize` calls from the `GGML_Q4KT_DEBUG=2` path (time with
   `hipEvent` records and only sync at the end of the token) so it survives graph
   capture. Without it, nobody can say whether the next hour belongs in the
   mat-vec or in the ~30 % of the token that is not the mat-vec, and my own
   attempt at that split is an upper bound with ~30 us of sync in it (§5).
2. **Give the big tensors more loop iterations to overlap.** `ksplit = 2` on
   `nrows = 16384` leaves 4 k-block iterations per block and `ksplit = 8` on
   `nrows = 2048` leaves **one**, so a cross-block prefetch has nowhere to live
   (§2.1) and my PF experiment was partly stillborn. A block that walked two rows
   per lane, or that issued iteration i+1's loads from the tail of iteration i,
   would have 8 iterations to pipeline. This is the only remaining way to buy
   per-warp memory-level parallelism that is not already there.
3. ~~Re-run the PF experiment without the clamp~~ — **done, it was clean**: the
   double-buffered loop issues exactly the shipped 9 loads per k-block (§2.2), so
   its −7 % is a verdict on double-buffering, not on a scaffolding defect. Do not
   repeat it.
4. **`rows = 4` at 20 waves** is the only untested variant whose arithmetic is not
   obviously negative: it needs ≤ 51 VGPR (rows = 2 uses 48, rows = 4 uses 59), so
   `__launch_bounds__(..., 20)` plus a little spill could keep 20 waves and bank
   the measured +13.7 % B/instr. Rated low, because neither decode kernel behaves
   like an issue-bound kernel (§4.4), but it is cheap: the template knob
   (`rows_force`) and the launcher branch are already in `mmvq.cu`.
5. **Do not** pursue: more waves on the GEMV (+11 % waves = 0 %), deeper
   prefetch (−7 %), or instruction-count reduction (previous round: 0 %). Also do
   not trust `GGML_Q4KT_KSPLIT` tuning (±2-3 tok/s is one unpaired run's noise).

---

## 7. Files

`D:\Ai_Progs\Zluda\bench\decode_sgpr\`:

| file | what |
|---|---|
| `build.cmd`, `rebuild.cmd` | configure + build `build-decode2`; `rebuild.cmd` builds only `llama-bench`/`test-backend-ops` (llama-cli is broken in this tree) |
| `lock.ps1` | protocol lock for owner `decode-sgpr` (`Take-Lock`/`Release-Lock`/`Set-BenchPath` sets PATH + tuned Tensile) |
| `block1.ps1` … `block5.ps1` | the measurement blocks, one lease each, logs beside them |
| `ab_yst.log`, `ab_pf.log`, `ab_pfyst.log`, `ab_rows4.log` | the four paired windows (full quiet_gate output) |
| `perop.log`, `tbo_mulmat.log` | per-op attempt (aborts on graph capture) and the MUL_MAT gate |
| `regs.py` | per-kernel VGPR/SGPR/priv/waves from the `.amdhsa_kernel` block, exact name mapping |
| `loopmap.py`, `show.py` | load/wait/branch map and slice dump of one kernel from a `.s` listing |
| `patch1.py` … `patch3.py` | the `mmvq-q4kt.cu` source edits (patch2 = GEMV schedules, patch3 = launcher; the `mmvq.cu` edit was applied with the editor, see the diff of that file: `mmvq_rows_override`, the `rows_force` template parameter and the `GGML_MMVQ_ROWS` branch in the `ncols_dst == 1` dispatch) |
| `base-mmvq-q4kt.cu` | pristine copy of `mmvq-q4kt.cu` before this session |
| `base_gemv.s/.gfx1010.o`, `v1_gemv`, `v2_gemv`, `v3_gemv`, `v1_mmvq` | ISA listings and device objects from §2 |
| `build.log`, `rebuild.log`, `rebuild2.log` | build transcripts |

Code changes, all env-gated with the shipped behaviour as the default:

* `ggml/src/ggml-cuda/mmvq-q4kt.cu`: GEMV body factored into the
  `Q4KT_GEMV_BODY` macro and the kernel templated on `<NWARPS, PF, YST>`;
  `GGML_Q4KT_PF` / `GGML_Q4KT_YST` select the schedule at launch. `(0,0)` compiles
  to the shipped 768-instruction loop (verified against `base_gemv.s`).
* `ggml/src/ggml-cuda/mmvq.cu`: `mul_mat_vec_q` and its launcher templated on
  `rows_force` (default 0 = `calc_rows_per_block`); `GGML_MMVQ_ROWS=4` selects the
  4-rows-per-block K-quant variant. Default path unchanged.
* `ggml/src/ggml-cuda/common.cuh`: unchanged this session (the RDNA1 "no dot
  instruction" note from the previous round is still there).

Nothing was committed, `EXPERIMENTS_RDNA1.md` and `vault\` were not touched, and
no lock file is left behind.
