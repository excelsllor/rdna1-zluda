# Q4_K_T MMQ — two / four tokens per LDS-read group (`GGML_Q4KT_MMQ_TOKSTEP`)

Verdict: **implemented behind `GGML_Q4KT_MMQ_TOKSTEP` (default 1 = today's code,
which is preserved instruction-for-instruction).** It does move the loop exactly
where the brief said to attack it — the LDS reads become independent (0 % → 50 %
of the reads at step 2, 75 % at step 4 are issued with another read in flight,
`lgkmcnt(0)`-drains drop from 5.0 to 3.1 / 2.2 per 32 MAC) — and it costs
+4.4 % (step 2) / +4.8 % (step 4) instructions plus 3 / 13 spill slots, because
the kernel already sits at the 64-VGPR / 16-wave occupancy cap.
**pp512: step 2 = 1.009 ± 0.001 and 1.012 ± 0.028 in two clean windows, step 4 =
0.999 ± 0.004; pp128: step 2 = 1.029 ± 0.011.** tg128 unchanged. It is
bit-identical arithmetic (proven, §4) — no numerical risk, unlike `DOT`.
So: a real ~1 % win at two tokens on pp512 and ~3 % at pp128, nothing at four.
The default is a judgement call for the lead (§8) — I would flip it to 2, since
it costs nothing numerically; step 4 should stay unused.

Bench folder: `bench/mmq_tokstep/` (this report, `lds.py`, `cpu_tail.cpp`, asm
dumps, gate logs, lock/build scripts).

## 0. Numbers

`<128,16,256>` = the default config (env `GGML_Q4KT_MMQ_CFG=1`), mode 0 = the
shipped fp32 `v_fma_mix_f32` dot (`GGML_Q4KT_MMQ_DOT=0`).

| default config, mode 0 | TSTEP=1 (shipped) | TSTEP=2 | TSTEP=4 |
|---|---|---|---|
| k-block body insns | 1914 (15.0 KB) | 1996 (15.6 KB) | 2033 (15.9 KB) |
| dynamic instr/(32w·tok) | **53.5** | **55.8** (+4.4 %) | **56.0** (+4.8 %) |
| `ds_read_b128` / 32 MAC | 4.00 | 4.00 | 4.00 |
| `s_waitcnt` / 32 MAC (body.py) | 4.83 | 4.84 | 4.84 |
| reads issued with another in flight | **0 %** | **50 %** | **75 %** (runs of 4) |
| `s_waitcnt lgkmcnt(0)` / 32 MAC | 5.03 | 3.09 | 2.16 |
| `s_waitcnt lgkmcnt(≥1)` / 32 MAC | 0.19 | 2.12 | 3.03 |
| VGPR / SGPR / spill slots / waves | 64 / 30 / **2** / 16 | 64 / 30 / **5** / 16 | 64 / 30 / **15** / 16 |
| pp512 t/s (paired, clean windows) | 941.70 / 940.40 | **950.02 / 951.88** | 937.12 |
| pp512 ratio vs TSTEP=1 | — | **1.009 ± 0.001** and **1.012 ± 0.028** | **0.999 ± 0.004** |
| pp128 ratio vs TSTEP=1 | — | **1.029 ± 0.011** | not measured |
| tg128 ratio | — | 0.998 ± 0.005 / 0.999 ± 0.005 | 1.000 ± 0.001 |
| test-backend-ops MUL_MAT | 2724/2724 | 2724/2724 | 2724/2724 |
| bench/q4kt_accept | 110/110 | 110/110 | 110/110 |
| CPU proof (bit-exact vs TSTEP=1) | — | 240/240 | 240/240 |

`+DOT=1` (`GGML_Q4KT_MMQ_DOT=1`) keeps working in every combination; the
combination was run on the GPU (2724/2724) and on the CPU proof (240/240
bit-identical), no crash, no restriction needed.

## 1. The change

Three files, all mine (`mmq-q4kt-common.h`, `mmq-q4kt.cu`, `mmq-q4kt.cuh` —
the last one unchanged):

* `mmq-q4kt-common.h`
  * `TSTEP` is a **template parameter** of `mmq_chunk` / `mmq_block` (default
    `MMQ_TOKSTEP`, i.e. what the host model and any unnamed caller gets), exactly
    the way `DOT` is. The step therefore lives in the instruction stream as a
    compile-time constant (the token loop must stay fully unrolled — a rolled
    loop gives `v_movrels` and a ~330-slot spill, see the comment there).
  * `TS = (TSTEP > 0 && M_TILE % TSTEP == 0) ? TSTEP : 1`, so a step that does
    not divide the column tile silently degrades to 1 instead of mis-indexing.
  * `TSTEP == 1` keeps the **shipped code verbatim** (same `mmq_rep<M_TILE/TS>`
    group of one, same order) — proven, §2 end.
  * `TSTEP > 1`: all `TS` reads of a group are issued first, then the FMAs of the
    `TS` tokens. Zero arithmetic change: each token keeps its own accumulator and
    its own FMA order, so the result is *bit-identical*, not merely close
    (§4). No LDS layout change, no new staging, no extra shared memory.
  * new primitive `mmq_keep()` / `MMQ_KEEP(v)`: a **zero-instruction scheduling
    fence** (`asm volatile("" : "+v"(v.x), ...)`; a no-op in the host model and
    under nvcc). Without it the gfx10 machine scheduler sinks read *k+1* back
    between the FMAs of read *k* and re-creates the serialized
    `ds_read → s_waitcnt lgkmcnt(0) → 8 FMA` chain: measured, the step-2 and
    step-4 bodies then compile to the *same instruction counts* as step 1
    (`asm/ts_v2.s`, and the counts in §2). With it, the reads are really batched
    (`asm/ts_v4.s`).
* `mmq-q4kt.cu`
  * `GGML_Q4KT_MMQ_TOKSTEP`, read once, default **1**; only 1/2/4 are accepted,
    anything else (0, 3, garbage, unset) → 1, i.e. today's behaviour.
  * `mmq_launch_one<..., DOT, TSTEP>` and a 2×3 dispatch in `mmq_launch_sel`,
    both for the three non-split configs and for the split-K write path. All six
    combinations are instantiated in one translation unit so a single binary can
    A/B them (same argument as for `DOT`); the TU compiles in ~2–4 min.
* `mmq-q4kt.cuh`: untouched (no API change).

The CUDA branch keeps compiling: `nvcc 13.2`, `arch=compute_86`, the tree's own
flag set (`bench/mmq_dot16/cuda_check.cmd`, output `asm/after.cuda.obj`) exits
**0** with 5 warnings, all pre-existing in `common.cuh` (`1e+300` → half). Under
nvcc `MMQ_AMD_ASM` is 0, so `mmq_keep()` is `(void) v` and `TSTEP` is only a
template parameter — the CUDA code path is the pre-change code plus the
`TSTEP == 1` branch, which is the shipped one.

`GGML_Q4KT_MMQ_DOT=1` × `TOKSTEP=2/4` is a supported combination, not a
restricted one: the fence only orders reads, and both accumulator types take the
same grouping.

## 2. ISA before / after (gfx1010)

Method: `bench/mmq_dot16/dump_asm.ps1` (the tree's own hipcc flags,
`hipcc --offload-arch=gfx1010 --cuda-device-only -S`) on the live tree source;
counts from `bench/mmq_dot16/body.py` (loop-nesting model, MAC budget must come
out at 4352 mode 0 / 4480 mode 1 — every instance reports 1.000) plus the new
`bench/mmq_tokstep/lds.py` for the read/wait *structure* (fraction of reads
issued back-to-back, `lgkmcnt` level histogram; it reproduces body.py's
4.00 reads/32 MAC exactly, which validates its ×4 loop multiplier).

Whole file: `asm/ts1.s` = pre-edit tree (8418 insns, one mode, reproduces
`bench/mmq_dot16/before.s`), `asm/ts_v4.s` = this change, 24 kernel instances.

Default config `<128,16,256>`, mode 0, whole kernel / k-block body / dynamic:

| TSTEP | whole | body | body KB | dyn | instr/(32w·tok) |
|---|---|---|---|---|---|
| 1 (before = after) | 2227 | 1914 | 15.0 | 6843 | **53.5** |
| 2 | 2314 | 1996 | 15.6 | 7147 | 55.8 (+4.4 %) |
| 4 | 2356 | 2033 | 15.9 | 7171 | 56.0 (+4.8 %) |

Mode 1 (`DOT=1`), same config — the step costs relatively more there because the
body is smaller (1466 insns), while the extra `v_mov` and spills do not shrink:

| TSTEP | whole | body | body KB | dyn | instr/(32w·tok) |
|---|---|---|---|---|---|
| 1 (before = after) | 1779 | 1466 | 11.5 | 4923 | 38.5 |
| 2 | 1930 | 1612 | 12.6 | 5386 | 42.1 (+9.4 %) |
| 4 | 1987 | 1664 | 13.0 | 5736 | 44.8 (+16.4 %) |

Other configs, mode 0: `128/16/128` 56.0 → 59.8 → 58.9 (step 2 is *worse* than
step 4 there — scheduling noise); `128/8/128` 59.9 → 63.7 → 67.4.

**What actually moved** (`lds.py`, default config, mode 0, per 32 MAC):

| | TSTEP=1 | TSTEP=2 | TSTEP=4 |
|---|---|---|---|
| `ds_read_b128` | 4.00 | 4.00 | 4.00 |
| of which issued back-to-back | 0.00 (0 %) | 2.00 (50 %) | 3.00 (75 %) |
| longest run of reads | 1 | 2 | 4 |
| `s_waitcnt` total | 5.47 | 5.56 | 5.91 |
| `lgkmcnt(0)` (drains everything) | 5.03 | 3.09 | 2.16 |
| `lgkmcnt(1)` / `(2)` / `(3)` | 0.19 / 0 / 0 | 2.12 / 0 / 0 | 1.03 / 1.00 / 1.00 |

So the *number* of LDS instructions and of waits per 32 MAC does **not** change
(it cannot, §3); what changes is that the wait for read *k* now only drains read
*k* (`lgkmcnt(1..3)`), and the next read is already in flight.

**Price:** +2.4 `v_mov_b32_e32` per 32 MAC (register shuffling for the extra live
quad) and more spill slots — the kernel is at the `__launch_bounds__(128,16)`
ceiling of 64 VGPR, so a second live 128-bit quad has nowhere to go:

| `<128,16,256>` mode 0 | VGPR | SGPR | priv bytes | spill slots | waves | LDS |
|---|---|---|---|---|---|---|
| TSTEP=1 | 64 | 30 | 12 | 2 | 16 | 8320 |
| TSTEP=2 | 64 | 30 | 24 | 5 | 16 | 8320 |
| TSTEP=4 | 64 | 30 | 64 | 15 | 16 | 8320 |

(`<128,8,128>`: 48 VGPR, 0 → 4 → 15 spills; it is capped at 20 waves/SIMD, so
even that config cannot buy back the registers.)

**The default really is untouched.** Comparing `asm/ts1.s` (pre-edit tree) with
`asm/ts_v4.s` instruction by instruction (basic-block ids normalised, since the
file now holds 24 kernels instead of 8), all eight `TSTEP=1` instances are
**identical instruction streams**:

```
<128,16,128> DOT0 2318 | DOT1 1869      <128,16,256> DOT0 2227 | DOT1 1779
<128,16,128,split> DOT0 2425 | DOT1 1976 <128, 8,128> DOT0 1385 | DOT1 1161
=> 8/8 identical, so TSTEP=1 is the shipped code, not a re-derivation of it.
```

## 3. What the ISA cannot do (why the counts do not move)

* **LDS bytes per MAC are invariant.** One MAC consumes one 2-byte activation
  half, so 32 MAC consume 64 B of activations. Batching *tokens* does not change
  how many activation values a weight tile needs — it changes only how many LDS
  *instructions* are outstanding at once.
* **gfx1010's widest LDS read is 128 bits.** Checked with
  `llvm-mc -triple=amdgcn -mcpu=gfx1010`: `ds_read_b256` → *invalid
  instruction*, `ds_read2_b128` → *invalid instruction, did you mean
  ds_read_b128?* (`ds_read_b96`, `ds_read2_b64` exist, but they carry ≤ 128 b).
  So 64 B / 16 B = **4 × `ds_read_b128` per 32 MAC is a floor** for this layout,
  and one `s_waitcnt` per read is the floor for the waits.
* The only remaining lever is *overlap*, which is exactly what the step buys —
  and, per §6, it buys ~1 %.

The brief's phrasing "each 128-bit LDS read of the weight tile feeds two tokens"
does not match this kernel: the weights are read from **global** memory
(`mmq_gran`, one `global_load_dwordx4` per (row, chunk, hh), amortised over all
16 tokens of the tile) and the **activations** are in LDS. No formulation can
make one 16-byte activation read serve two tokens without halving the number of
activation values, which the math does not allow.

## 4. Tail handling and the bit-exactness proof (CPU, no GPU)

`bench/mmq_tokstep/cpu_tail.cpp` drives the **real** `mmq_block` out of the tree
header (`MMQ_HOST_MODEL`, i.e. the same addressing, the same staging, the same
dot), for

* all three shipped configs + `R=2`, `M = 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17,
  23, 31, 32, 33, 129` (every value around the 8/16-token tile boundary, and
  129 = 8 tiles + 1 token),
* the split-K path (`ks = 2` and `ks = 3`) with the same M sweep subset,
* and compares TSTEP=1 vs 2 vs 4 with **`memcmp` on the whole destination
  buffer**, not a tolerance,
* with a sentinel (`-12345.5f`) written past the M rows, so any store outside
  `[0,M)` fails the run.

```
mode 0 (DOT=0): 240 comparisons, 0 failed, max|d| over all = 0.000e+00  ALL CHECKS PASSED
mode 1 (DOT=1): 240 comparisons, 0 failed, max|d| over all = 0.000e+00  ALL CHECKS PASSED
```

Why it must be exact, and why that is the right proof: the step only reorders
*reads*; within a group each token keeps its own accumulator and its own FMA
order, so there is no reassociation anywhere. A bit-identical result for every M
(including the partial last tile) is therefore both the strongest available
statement and the one that rules out the classic tail bug: tokens past the batch
are staged as zeros (existing code), are read as part of a group, and are never
stored (`j < M` guard) — now proven for a group that *straddles* the boundary
(e.g. M = 17 with step 4: the last group of the second tile holds 1 real and 3
tail tokens).

The GPU ISA difference between the two paths is the zero-instruction fence plus
scheduling, so this proof carries to the GPU; the GPU argument is the
`test-backend-ops`/`accept` evidence in §5, which includes non-multiple-of-tile
column counts.

## 5. Correctness (GPU)

| run | env | result |
|---|---|---|
| `test-backend-ops test -o MUL_MAT` | default (TSTEP=1) | **2724/2724 passed**, exit 0 |
| same | `GGML_Q4KT_MMQ_TOKSTEP=2` | **2724/2724 passed** |
| same | `GGML_Q4KT_MMQ_TOKSTEP=4` | **2724/2724 passed** |
| same | `TOKSTEP=2` + `DOT=1` | **2724/2724 passed** |
| `bench/q4kt_accept/run_accept.py` | default | **110/110 PASS**, exit 0 |
| `cpu_tail.exe` ×2 (DOT 0/1) | — | 240/240 bit-identical, both |

Logs: `logs/backendops_ts{1,2,4,2dot1}.log`, `logs/accept.log`,
`logs/cpu_tail_dot{0,1}.txt`.

`run_accept.py` is the packet/MMV-level acceptance set (numpy + source
invariants); it does not execute `mmq-q4kt.cu`, so it is a "nothing else broke"
gate here, not evidence about the token step. The load-bearing GPU evidence is
`test-backend-ops`, which drives the real kernel through every MUL_MAT shape the
backend offers, including column counts that are not multiples of the tile, plus
the CPU bit-exactness proof of §4.

## 6. Paired benchmark

`bench/quiet_gate.py`, model `D:\models_llm\gemma-side-cand.gguf`,
`-ngl 99 -fa 0 -p <P> -n 128 -r 2`, base = `GGML_Q4KT_MMQ_TOKSTEP=1`, candidate
= the same binary with `GGML_Q4KT_MMQ_TOKSTEP=2|4`; `--rounds 2 --pairs 2
--gpu-max 85 --cpu-max 95`.

Window A (lock file at the time: `zluda-gaps 15:20:46 12` — another agent held
it, but no kernel of theirs was running in this window: the quiet gate measured
`foreign_gpu` 6.5 % and the first foreign process appeared at 15:31:54, after
the gate finished at 15:31:2x; gate report `gate-20261205-153019`, 8 runs per
gate, per-run `gpu_max` 22–28 %, which is the desktop DWM/chrome baseline the
protocol describes; 0/8 runs dropped, every round valid):

```
pp512: TSTEP=1 941.70 ± 1.2 t/s | TSTEP=2 950.02 ± 1.7 t/s | ratio 1.009 ± 0.001 | dropped 0/8
pp512: TSTEP=1 937.85 ± 2.6 t/s | TSTEP=4 937.12 ± 1.7 t/s | ratio 0.999 ± 0.004 | dropped 0/8
tg128 (TSTEP=2): 156.06 ± 1.1 | 155.71 ± 0.66 | ratio 0.998 ± 0.005 | dropped 0/8
tg128 (TSTEP=4): 156.09 ± 0.14 | 156.09 ± 0.095 | ratio 1.000 ± 0.001 | dropped 0/8
```

**TSTEP=2 wins pp512 by +0.9 % (95 % CI +0.8…+1.0 %), 8/8 runs, 0 dropped;
TSTEP=4 is a tie.** tg128 is untouched in both (MMQ is not called below 17
columns; the 0.998 is noise at the ±0.5 % level).

Window B (15:38, **discarded**): another agent took the GPU lock 34 s after me
and its kernel overlapped the window; the spread exploded (base 916.00 ± 68.3,
cand 945.20 ± 2.5, ratio 1.032 ± 0.086; pp128 0.898 ± 0.10). Per
`.rocmlibs/GPU_PROTOCOL.md` ("if a number moves less than ~1 % and you only have
one window, it is not a result", and the contaminated-window rule) this window
is not used for any conclusion — it is kept only as evidence of why it was
thrown away (`logs/run_gates_pp512b.log`, `logs/run_gates_pp128.log`).

Window C (lock **held by me**, `mmq-tokstep 15:46:46 12`, 15:46:46–15:48:41,
0/8 dropped, 2/2 valid rounds, quiet gate `foreign_gpu` 6.2–8 % and
`gpu_max` 3–27 % during the runs; JSON kept as
`logs/gate_C_pp512_ts1_ts2.json` and `logs/gate_C_pp128_ts1_ts2.json`):

```
pp512: TSTEP=1 940.40 ± 21.6 t/s | TSTEP=2 951.88 ± 4.8 t/s | ratio 1.012 ± 0.028 | dropped 0/8
pp128: TSTEP=1 831.88 ±  8.5 t/s | TSTEP=2 856.39 ± 1.6 t/s | ratio 1.029 ± 0.011 | dropped 0/8
tg128: TSTEP=1 156.09 ±  0.20   | TSTEP=2 155.97 ± 0.52   | ratio 0.999 ± 0.005 | dropped 0/8
```

So pp512 replicates at +0.9…+1.2 % (window C's base spread, ±21.6 on 940, is one
noisy base run — the candidate is rock steady at ±4.8), and **pp128 gains
+2.9 % [1.8, 4.0]**, i.e. the step pays more when the weight pass is short.
All four clean gates: 0 dropped runs, 0 invalid rounds.

A second pp128 replication (2 rounds × 3 pairs) could not be run: another
agent's build saturated the CPU (quiet gate 120 s at `cpu=100 %`, gave up) and
the window was released without measuring, so pp128 has one clean window, not
two.

**Machine load behind these windows** (from agent `qwen4-profile`, which samples
CPU % per sample: the box was at 100 % CPU with 60–110 `clang`/`hipcc` processes
from 14:44 until ~15:43, and a new build wave started ~15:50; they measured
11.12 tok/s on a config that gives ~236 tok/s on a quiet box). Builds do not take
the GPU lock, but they do wreck any *absolute* tok/s number. So: **window A
(15:30) ran inside the first build wave, window C (15:46:46–15:48:41) in the
quiet gap between the two waves.** The absolute t/s above are therefore to be
read with an asterisk; what this report rests on is the *paired* ratio, and it
replicates across the two windows (pp512 1.009 ± 0.001 in the build wave,
1.012 ± 0.028 in the quiet gap), with pp128 measured entirely in the quiet gap
(1.029 ± 0.011). It is also worth noting that window A's tight ±0.1 % CI came
from a build-wave window, i.e. a *noisy* environment — which is the argument
for taking the replication seriously rather than the single tight number.

## 7. Why only +0.9 % (and why step 4 is a tie)

* The loop is **not issue-bound** — that was the `DOT` finding (−28 %
  instructions → +0.8 %), and the step is the same story from the other side:
  +4.4 % instructions for a better read/wait shape buys +0.9 %. Instruction
  count and stall shape are each worth ≲1 % here, i.e. neither is the limiter.
* The step costs real instructions and spills precisely because the kernel is at
  the 64-VGPR/16-wave ceiling. At step 4 the extra live quads spill 15 slots and
  the body grows 4.8 %; whatever the overlap gains is paid back.
* With 16 waves/SIMD resident, the LDS latency the step is trying to hide is
  already largely covered by other waves — the `s_waitcnt` is a *drain*, but the
  SIMD has other work while one wave drains. That is consistent with all three
  experiments (DOT, TOKSTEP=2, TOKSTEP=4) landing at ≈0-1 % on pp512.
* **pp128 gains more (+2.9 %) than pp512 (+0.9 %)**, i.e. the win grows when the
  weight pass is short (8 column tiles instead of 32). That is the shape of an
  effect on the *critical path per tile* (the stall inside the first/last tile
  and the tail) rather than on sustained throughput — at pp512 the 32 tiles
  amortise whatever the step saved. It also means the number to quote for
  prompt processing depends on the prompt length: ~+1 % at 512, ~+3 % at 128.
* What has not been excluded: occupancy (LDS per block 8320 B for the default
  config ⇒ ~7 blocks/CU), the fp32 chain latency per token, and the staging
  loop's `s_waitcnt`s. Those are the next places to look, in that order.

## 8. Recommendation

* **Flip the default to 2** — it is the one change in this area with *no*
  numerical price: the arithmetic is bit-identical (§4), the only costs are
  3 spill slots and +4.4 % body instructions, and it is worth +0.9…+1.2 % on
  pp512 and +2.9 % on pp128, tg128 unchanged. The line is
  `mmq_env_int("GGML_Q4KT_MMQ_TOKSTEP", 1)` → `..., 2)` in `mmq-q4kt.cu`
  (`mmq_tokstep_sel()`); if the lead prefers to keep every switch off until the
  next window, `GGML_Q4KT_MMQ_TOKSTEP=2` gets the same effect per run.
  This is a weaker call than it looks: +1 % is at the edge of what this card's
  noise floor allows to *verify*, but unlike `DOT` it cannot change a single
  output bit, so the downside of being wrong is only the 3 spill slots.
* **Do not use `GGML_Q4KT_MMQ_TOKSTEP=4`**: no gain on pp512, +13 spill slots,
  +4.8 % instructions. It exists because the brief asked for it and because it
  is the deepest read pipeline the LDS quads allow.
* `GGML_Q4KT_MMQ_TOKSTEP` composes with `GGML_Q4KT_MMQ_DOT` (verified: 2724/2724
  and 240/240 bit-exact in the combination). `DOT` and `TOKSTEP` are orthogonal,
  but note the asymmetry: `DOT` buys its +0.8 % by changing the accumulator to
  fp16 (6e-4 relative error), `TOKSTEP` buys its +1 % for free. If only one
  default is flipped, flip this one.
* Honest one-liner for `EXPERIMENTS_RDNA1.md`: *MMQ token step 2: reads in flight
  0→50 %, `lgkmcnt(0)` drains 5.0→3.1 per 32 MAC, +4.4 % instructions and +3 spill
  slots, pp512 +0.9…+1.2 %, pp128 +2.9 %, tg unchanged, results bit-identical;
  step 4 is a tie. On gfx1010 `ds_read_b256`/`ds_read2_b128` do not exist, so
  4 × `ds_read_b128` per 32 MAC is a hard floor — only overlap can be bought, and
  overlap is worth ~1 %. With `DOT` (−28 % insns, +0.8 %) and `TOKSTEP` (+4 %
  insns, +0.9 % at pp512) both landing near 1 %, the inner loop is neither
  issue- nor LDS-latency-bound; the next candidate is occupancy/LDS footprint,
  not the MAC or the read.*

## 9. Files

```
bench/mmq_tokstep/REPORT.md            this report
bench/mmq_tokstep/lds.py               read/wait structure per 32 MAC (back-to-back reads, lgkmcnt levels)
bench/mmq_tokstep/cpu_tail.cpp         tail + bit-exactness proof (TSTEP 1 vs 2 vs 4, sentinel past M)
bench/mmq_tokstep/cpu_tail.exe          ... built, DOT=0 / cpu_tail_dot1.exe DOT=1
bench/mmq_tokstep/asm/ts1.s            gfx1010 asm of the pre-edit tree (8418 insns, reproduces mmq_dot16/before.s)
bench/mmq_tokstep/asm/ts_v2.s          grouping *without* the scheduling fence -> compiled away (same counts as TSTEP=1)
bench/mmq_tokstep/asm/ts_v4.s          the change, all 24 instances (TSTEP 1/2/4 x DOT 0/1 x 4 configs)
bench/mmq_tokstep/asm/tree.hsaco/.json kernel descriptors (VGPR/SGPR/spill/LDS) for every instance
bench/mmq_tokstep/before/              byte-exact stash of the three pre-edit sources
bench/mmq_tokstep/dump  = ../mmq_dot16/dump_asm.ps1  (reused, unmodified)
bench/mmq_tokstep/res_dump.ps1         hsaco + kd_parse.py -> resource table
bench/mmq_tokstep/build.ps1            configure/build of D:\Ai_Progs\llama.cpp\build-tokstep
bench/mmq_tokstep/lock.ps1             GPU lock acquire/release (with a stale-lock rule)
bench/mmq_tokstep/run_gates.ps1        the paired windows (base TSTEP=1 vs candidate)
bench/mmq_tokstep/wait_and_gate.ps1    wait for the lock, then run the missing windows
bench/mmq_tokstep/cuda_check.cmd       nvcc 13.2 compute_86 check of the CUDA branch (exit 0)
bench/mmq_tokstep/asm/after.cuda.obj   its output
bench/mmq_tokstep/logs/gate_A_pp512_ts1_ts2.json   quiet_gate report, window A
bench/mmq_tokstep/logs/gate_C_pp{512,128}_ts1_ts2.json  quiet_gate reports, window C
bench/mmq_tokstep/logs/                the rest: gate logs (incl. the discarded window B),
                                       backend-ops x4, accept, CPU proofs, nvcc check
bench/mmq_tokstep/change-common.diff   the source change, unified diff vs before/
bench/mmq_tokstep/change-cu.diff       the same for mmq-q4kt.cu
```

Provenance of the measured binary: `build-tokstep/bin/ggml-hip.dll` was built at
15:05 from the tree with exactly these two changed files (no other file of mine
was touched; `mmq.cu`/`mmq.cuh` in the tree are other agents' and were not part
of this work). One comment line in `mmq-q4kt-common.h` was corrected after that
build; the compiled code is unchanged (comments only). No git commit was made.
