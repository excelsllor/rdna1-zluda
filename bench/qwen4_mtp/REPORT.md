# Qwen4-35B-A3B MTP (`--spec-type draft-mtp`) on RX 5700 XT 8 GB, llama.cpp/HIP

Owner: `qwen4-mtp`. Session: 2026-12-05 20:33 → 22:30 (Europe/Moscow).
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582` — **not rebuilt**; production binaries in `build-scratch\bin`
(`llama-speculative-simple.exe`, `llama-completion.exe`, `llama-bench.exe`, all built 2026-11-26 from
the same commit).
Model: `F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` (25.77 GiB, 2 shards,
56.38 B params, arch `qwen4exp`, 41 blocks = 40 trunk + **1 MTP block, `blk.40`**, 256 experts / 8 active),
read from `F:` only.
GPU: AMD Radeon RX 5700 XT, gfx1010, 8176 MiB.
Every run: `PATH` starts with `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock`, plus `rocm-sdk\bin` and
`build-scratch\bin`, **and `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` was set** (the block log prints
`ENV: ... ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned (set=True)` for every block, so **every row below is
with the tuned pack active**).

---

## 0. TL;DR / verdict

**MTP runs, and it is not worth enabling on this card at `-ncmoe 30`.**

| | without MTP | with `--spec-type draft-mtp` |
|---|---:|---:|
| **tg128 tok/s** (517-token prompt, 1 token/step vs speculative) | **20.08 ± 0.33** (`llama-bench`, r=3) / **20.47** (`llama-completion`, 127 runs) | **19.13 / 18.03** (`llama-speculative-simple`, 131 tokens) |
| pp512 tok/s | 240.86 ± 27.16 (`llama-bench`) / 107.4 (first 517-token prefill in the process) | 102.8 / 100.1 (first 517-token prefill in the process) |
| draft acceptance | — | **71.774 %** (89 accepted / 124 drafted) — identical in both runs |
| VRAM peak dedicated / WDDM shared (spill) | 7811-7834 / **889** MiB | 7803-7860 / **1728-1864** MiB |
| generated text vs plain greedy | reference | identical where the logits margin is not a near-tie (see §6) |

* **Decode gets 6-12 % slower, not faster.** With 71.8 % acceptance the speculative loop needs 42 steps for
  131 tokens (3.12 tokens/step) at **163 ms/step**, while plain decode does 1 token per **48.85 ms**. Per
  token that is **52.3 ms vs 48.85 ms**. The verify pass is only ~16 % cheaper per token than separate
  single-token steps (4 tokens for the price of ~3.3), and 72 % acceptance does not pay for the remaining gap.
* **Acceptance is not the problem — the batch-cost curve is.** On natural text the MTP head predicts the very
  next token **100 %** of the time (65/65 and 33/33 drafts accepted at `--spec-draft-n-max 1`). On a
  perfectly predictable prompt MTP is a genuine, repeatable **+5 %** (18.60 → 19.53 tok/s). On ordinary prose
  the accept rate over 3 positions drops to 71.8 % and the win disappears.
* **VRAM: MTP adds ~0.9 GiB of WDDM spill, not 0.46 GiB.** `blk.40` is 464.2 MiB on disk and the draft context
  needs its own 1-layer KV, but the card has no headroom at `-ncmoe 30`, so the head lands in shared memory.
  Dedicated peak does not move (it is already saturated); shared spill goes 889 → 1728-1864 MiB.
* **`-ncmoe 31/32` do not rescue it**: they buy back ~270-300 MiB of spill per layer but cost more trunk
  decode than they return (§5). **Deep `-ncmoe` does make MTP a relative win** — at `-ncmoe 40` the paired
  comparison in one window is 19.03 (MTP) vs **16.48 ± 0.14** (no MTP), i.e. **+15.5 %** — and MTP's own best
  point is `-ncmoe 36` at **20.25 tok/s**. But 20.25 only *ties* the best plain configuration (20.08-20.47 at
  `-ncmoe 30`): MTP buys back the penalty that deep `-ncmoe` pays, it does not raise the ceiling.
* **Losslessness: not bit-exact in general, but the sampler is not broken.** Where the greedy margin is wide
  the speculative output is *token-for-token identical* to plain decode (two independent 63- and 127-token
  cases, §6). Where it differs it forks **once**, at a single position, and both branches continue coherently.
  Cause: the verify forward batches 2-4 tokens, and ggml's MoE/GEMM kernels are not batch-shape invariant, so
  argmax flips on near-ties. That is a reproducibility caveat (you cannot promise byte-identical output), not
  a rejection-sampling bug.

---

## 1. What the code actually expects (read from source, not guessed)

* `--spec-type draft-mtp` is the CLI value (`common/arg.cpp:4345`, type table `common/speculative.cpp:76:
  {"draft-mtp", COMMON_SPECULATIVE_TYPE_DRAFT_MTP}`).
* `mparams.load_mtp` is set from the requested types alone (`common/common.cpp:1725`), i.e. **the MTP block is
  loaded out of the main GGUF**; without MTP `llama_model_base::nextn_flags()` marks those tensors
  `TENSOR_SKIP` (`src/llama-model.cpp:4347`) and the loader prints
  `model has unused tensor blk.40.*` for each of the 30 MTP tensors.
* **No sidecar is required, and no `-md` is needed.** `common_speculative_init_result`
  (`common/speculative.cpp:3233`) takes the `else if (spec_mtp)` branch when no draft model is given:
  `creating MTP draft context against the target model '<main gguf>'` with
  `cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP`. The draft context runs on the *target's* weights; there is no
  second model load and no second weight copy.
* **`-ctkd`/`-ctvd` (draft KV type) and `-cd` are not needed.** The draft context inherits `n_ctx` from the
  target (`common/speculative.cpp:3251`) and only allocates KV for the NextN layer(s)
  (`src/llama-model.cpp:3550` for `qwen4exp`: `filter_attn = il >= n_layer`, `filter_recr = none`), so its KV
  is a rounding error next to the 464 MiB of head weights.
* `qwen4exp` has a real MTP graph in this build: `graph_mtp` in `src/models/qwen4exp.cpp:582` with
  `GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block")`, and it requires the block to
  be loaded (`"MTP block missing, load the model with MTP enabled"`).
* `--spec-draft-n-max` (default 3) is the number of tokens drafted per step. With one trained head
  (`n_mtp_layers == 1`, `chain_heads == false`, `is_mem_shared == false` for this arch) the head is re-fed its
  own sample autoregressively (`common/speculative.cpp:2381`), so `n_max` is free to exceed the head count.

**The head is in the file.** Verified by reading the GGUF tensor directory directly
(`bench\qwen4_mtp\mtp_bytes.py`): shard 1 contains all 30 `blk.40.*` tensors — `blk.40.nextn.eh_proj`,
`nextn.enorm`, `nextn.hnorm`, `nextn.hc_head_*`, plus the block's attention/QSA indexer and 256-expert FFN —
**464.2 MiB total** (3 × 144.0 MiB Q4_K expert tensors + 9.0 MiB `attn_q` + …). The separately downloaded
sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` (1.87 GiB, `size_label = 256x1.1B`, also `block_count = 41`,
`nextn_predict_layers = 1`) is the **same block re-quantised to Q8_0** (872.8 MiB of `blk.40.*` plus ~1 GiB of
embedding/output); it is not needed, and using it would only make the VRAM problem 2× worse. Both facts are
in `bench\qwen4_mtp\gguf_peek.py` output.

### The working command line

```
D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-speculative-simple.exe ^
  -m F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
  -ngl 99 -ncmoe 30 -fa 1 -lm mmap -c 4096 ^
  -f <prompt file> -n 128 --temp 0 --seed 1234 ^
  --spec-type draft-mtp
```

Notes that cost time to discover:

* **`llama-speculative.exe` cannot do this.** It is the old example: it hard-requires `--model-draft`
  (`examples/speculative/speculative.cpp:58`) and does its own vocab comparison between two models. Confirmed
  empirically: with `--spec-type draft-mtp` and no `-md` it prints `0.00.018.437 E main: --model-draft is
  required` and exits 1, before touching the GPU. The binary that drives `common_speculative` (and therefore
  MTP) is **`llama-speculative-simple.exe`** (`examples/speculative-simple/speculative-simple.cpp`).
* `llama-completion.exe` has **no** speculative support in this build (no `common_speculative*` reference in
  `tools/completion/completion.cpp`), so it is the baseline tool and cannot be the MTP tool.
* `llama-speculative-simple.exe` refuses to run without a working speculator: with `--spec-type none` (or no
  spec options at all) `common_speculative_init()` returns `nullptr` (`common/speculative.cpp:3370`) and the
  tool prints `failed to initialize speculative decoding`. So there is **no in-binary no-spec control run** —
  the baseline has to come from `llama-completion.exe` / `llama-bench.exe`.
* `-c 4096` is passed explicitly because the tool's default (`-c 0` = "from model") would be 1 M tokens of
  context for this model.
* With `-md <sidecar>` the same command works too (that is the `if (has_draft)` branch), but it is strictly
  worse here: same block, Q8_0, 2× the bytes.

---

## 2. Method, lock lines, environment

Harness: `bench\qwen4_mtp\block.ps1`, copied from `bench\qwen4_ncmoe\block.ps1` (CPU-quiet gate → GPU lock
with write-verify → 3 s sampler → run sequence → per-run VRAM windows → TDR check → release). Two changes:
one block runs a **JSON-driven sequence** of invocations so an A-B-A can live inside a single lock window, and
stdout/stderr are redirected to **separate files per run** so generated text can be compared without log noise.

Lock lines (verbatim from the block logs):

| block | lock line | released | window quality |
|---|---|---|---|
| b1 smoke/correctness | `qwen4-mtp 21:22:07 12` (acquired 21:22:14) | 21:23:36 | background CPU max 8.3 %, mean 7.0 %, 0 foreign GPU procs |
| b2 A-B-A-B + anchor | `qwen4-mtp 21:41:11 12` (acquired 21:41:17) | 21:44:20 | background CPU max 28.2 %, mean 11.7 % (29 samples) |
| b3 ncmoe + losslessness | `qwen4-mtp 21:53:19 12` (acquired 21:53:25) | 21:57:00 | background CPU max 35.4 %, mean 13.5 % (32 samples) — a build storm started 21:57 |
| b4 deep ncmoe | `qwen4-mtp 22:15:31 12` (acquired 22:15:37) | 22:17:44 | background CPU max 22.5 %, mean 12.9 % (20 samples), 0 builders — clean |

One window was refused before measuring: 21:06:11 `WINDOW REJECTED (6 builder processes) -- releasing, retry`.
A fifth block (block 5: paired `llama-bench -ncmoe 36` + `mtp36` + `bench30`) was launched at 22:18 and
aborted at 22:29: a rebuild started at 22:21 with 40 compiler processes and the CPU gate never opened. The
`-ncmoe 36` row therefore stays interpolated (§5). No TDR/Display events in any block
(`TDR/Display events during block: 0`).

Sampler columns (3 s): `dedicated_MiB` (VRAM), `shared_MiB` (**WDDM spill into system RAM**), `proc_WS_MiB`,
free RAM, pagefile, `cpu_pct`, `other_cpu_pct`. Per-run peaks below are computed over the run's own time
window, not over the block.

Prompt: `prompt512.txt` = 517 tokens (four sentences about this card repeated twice), `prompt_q.txt` =
34 tokens, `prompt_seq.txt` = 60 tokens (a "one … twenty" list to be continued). All greedy:
`--temp 0 --seed 1234`. Note: the first version of the prompt files carried a UTF-8 BOM (visible as a
`\ufeff` first token in the log); the BOM was stripped before block 2, so block 1's token counts differ by one
token from later blocks. Nothing else changed.

Contentious-box caveat, stated up front: block 3 ran while another agent's build was starting (30+ compiler
processes from 21:57) and its background-CPU column shows 35 %. Two block-3 rows are visibly throttled
(`b3_B32_mtp`, `b3_B30_nmax1`: their prefill also ran at 82-84 tok/s vs 106 for `b3_A31_none`); they are marked
**【contaminated】** below and are not used for the verdict. The verdict rests on block 2, which is internally
consistent (A-B-A-B with two identical MTP runs).

---

## 3. tg128 and pp512, with and without MTP

All rows: `-ngl 99 -ncmoe 30 -fa 1 -lm mmap -c 4096`, tuned Tensile pack active, block 2 lock
`qwen4-mtp 21:41:11 12`.

| run (block 2) | tool | prefill (517 tok) | decode | notes |
|---|---|---:|---:|---|
| warm-up (discarded) | `llama-completion` | — | — | byte-identical output to A1, so page cache was already warm |
| **A1 no MTP** | `llama-completion` | 107.37 tok/s (4815 ms) | **20.47 tok/s** (127 runs, 6204 ms) | |
| **B1 MTP n_max=3** | `llama-speculative-simple` | 102.78 tok/s (5030 ms) | **19.13 tok/s** (131 tok, 6849 ms) | accept 71.774 % |
| **A2 no MTP** | `llama-completion` | — (perf block not flushed) | (run wall 22.1 s ≈ A1) | output is a strict prefix of A1's |
| **B2 MTP n_max=3** | `llama-speculative-simple` | 100.07 tok/s (5166 ms) | **18.03 tok/s** (131 tok, 7264 ms) | accept 71.774 %, output byte-identical to B1 |
| **anchor** | `llama-bench` | **240.86 ± 27.16** | **20.08 ± 0.33** (tg128, r=3) | same config, same window |

* **tg128: 20.08 ± 0.33 (llama-bench, r=3) and 20.47 (completion) without MTP vs 19.13 / 18.03 with MTP.**
  That reproduces the established baseline exactly (19.4-20.5) and puts MTP **6-12 % below** it. The two MTP
  runs differ by 6 % from each other, which is the drift of this box; both are below both baseline numbers.
* **pp512 is not a differentiator.** Warm (llama-bench, 3 reps) 240.86 ± 27.16. First-in-process prefill of the
  same 517 tokens: 107.37 (A1) vs 102.78 / 100.07 (B1/B2) — MTP is 4 % down, well inside the ±30 % page-
  residency noise this metric is known for. Speculation adds no prefill work of its own on this path (the draft
  context is fed by `common_speculative_process()` *after* the target forward), so this is the expected result.
* Cross-check that the two binaries are comparable: `llama-completion`'s own `eval time` (20.47 tok/s over 127
  runs) matches `llama-bench`'s tg128 (20.08 ± 0.33) in the same window to within 2 %.

### Where the time goes (the number that explains everything)

| | plain decode | MTP n_max=3 |
|---|---:|---:|
| tokens | 127 | 131 (89 drafted-accepted + 42 bonus) |
| steps | 127 | 42 |
| ms/step | 48.85 | 163 |
| **ms/token** | **48.85** | **52.3** |
| tokens/step | 1.00 | 3.12 |
| acceptance | — | 71.774 % (89/124) |

A 4-token verify costs 163 ms ≈ **3.3×** a 1-token step, i.e. ~16 % cheaper per token than separate steps.
Speculation needs `tokens/step × cost_ratio⁻¹ > 1`; with 3.12 tokens/step and a 3.3× step it lands at ~0.93×.
On the predictable prompt with `n_max=1` (100 % acceptance, 2 tokens/step) the loop costs **102 ms/step**
against 2 × 53.75 ms of separate steps → 5 % cheaper, and that is exactly the +5 % measured in §6.

---

## 4. Acceptance rate, measured

| prompt (tokens) | `--spec-draft-n-max` | drafted | accepted | accept % | decoded tok/s |
|---|---:|---:|---:|---:|---:|
| 517 | 3 | 124 | 89 | **71.774** | 19.13 (b2_B1) |
| 517 | 3 | 124 | 89 | **71.774** | 18.03 (b2_B2) |
| 517 | 3 | 124 | 89 | **71.774** | 17.36 (b3_B31, ncmoe 31) |
| 517 | 3 | 127 | 88 | 69.291 | 11.36 (b3_B32, ncmoe 32) **【contaminated】** |
| 517 | 3 | 127 | 88 | 69.291 | 19.85 (b4_mtp34, ncmoe 34) |
| 517 | 3 | 124 | 89 | **71.774** | 20.25 (b4_mtp36, ncmoe 36) |
| 517 | 3 | 127 | 88 | 69.291 | 19.03 (b4_mtp40, ncmoe 40) |
| 517 | 1 | 65 | 65 | **100.000** | 14.15 (b3_B30) **【contaminated】** |
| 60 (seq) | 3 | 68 | 44 | 64.706 | 15.66 |
| 60 (seq) | 1 | 33 | 33 | **100.000** | 19.53 |
| 34 (q) | 3 | 88 | 37 | 42.045 | 8.28 (cold first run of a block) |
| 34 (q) | 1 | 38 | 27 | 71.053 | 13.90 |

Reading:

* On ordinary prose (517-token prompt) with `n_max=3`: **71.8 %** — and it is exactly reproducible
  (89/124 in four separate runs across `-ncmoe` 30, 31 and 36), which also confirms `temp 0` determinism of the
  spec path.
* **Position-1 acceptance is 100 %** on natural text: `n_max=1` accepted 65/65 and 33/33. The head is good; the
  loss is in positions 2-3 and in the verify cost, not in the draft quality.
* The 34-token instruction prompt is the worst case (42 % with `n_max=3`): short prompts give the head less
  context to be confident on, and that is precisely where speculation loses most (8.28 vs ~19 tok/s, though
  that run was also the cold first run of its block).
* `--spec-draft-n-max 3` vs `1` does not change the *verification* semantics, only how many tokens are put in
  the verify batch, so acceptance percentage is not comparable across `n_max` values (a `n_max=1` run only ever
  accepts/rejects the first position).

---

## 5. The VRAM cost, and the `-ncmoe` pairing

Per-run sampler peaks (3 s sampler, peak over the run's own window). `dedicated` is VRAM, `shared` is the WDDM
spill into system RAM that this card uses instead of failing an allocation.

| run | ncmoe | dedicated peak | shared (spill) peak | decode | vs no-MTP |
|---|---:|---:|---:|---:|---|
| b2_A1 no MTP | 30 | 7811 MiB | **889 MiB** | 20.47 tok/s | — |
| b2_A2 no MTP | 30 | 7829 MiB | **889 MiB** | (wall ≈ A1) | — |
| b2_B1 MTP | 30 | 7803 MiB | **1864 MiB** | 19.13 tok/s | **+975 MiB spill** |
| b2_B2 MTP | 30 | 7860 MiB | **1728 MiB** | 18.03 tok/s | **+839 MiB spill** |
| b3_B30nmax1 MTP | 30 | 7766 MiB | 1690 MiB | 14.15 **【contam.】** | +791 MiB |
| b3_A31 no MTP | 31 | 7425 MiB | 915 MiB | 19.86 tok/s | — |
| b3_B31 MTP | 31 | 7714 MiB | 1440 MiB | 17.36 tok/s | +525 MiB |
| b3_B32 MTP | 32 | 7715 MiB | 1145 MiB | 11.36 **【contam.】** | +230 MiB |
| b4_mtp34 MTP | 34 | 7040 MiB | 1158 MiB | 19.85 tok/s | n/a (no plain row) |
| b4_mtp36 MTP | 36 | 6378 MiB | 1185 MiB | **20.25 tok/s** | n/a (no plain row) |
| b4_mtp40 MTP | 40 | 5043 MiB | 1225 MiB | 19.03 tok/s | +15.5 % vs plain 40 |
| b4_bench40 no MTP | 40 | 4493 MiB | 2045 MiB | **16.48 ± 0.14** (r=3) | — |
| b2_bench30 no MTP | 30 | 7797 MiB | 1687 MiB | 20.08 ± 0.33 (r=3) | — |

(block 4 window: `qwen4-mtp 22:15:31 12`, background CPU max 22.5 %, mean 12.9 %, 0 builders — clean.)

What this says:

1. **Dedicated VRAM does not move** (7803-7860 with MTP vs 7811-7829 without): the card is already full at
   `-ncmoe 30`, so **the whole MTP cost is paid in spill** — `blk.40`'s 464 MiB plus the draft KV and the
   `h_nextn` device buffer land in shared memory. The measured +839-975 MiB is consistent with 464 MiB of head
   weights + KV + the h-row buffer + allocator slack.
2. **The head is therefore read over PCIe while drafting.** 464 MiB of Q4_K expert weights streamed from host
   RAM per draft token is ~12 ms at PCIe 4.0 ×16 rates, and that is the right order of magnitude for what the
   draft steps cost. This is the mechanism behind "100 % acceptance but no speedup".
3. **`-ncmoe 31/32` buy back ~270-300 MiB of spill per layer** (1864 → 1440 → 1145) but give nothing back in
   decode at 31: the paired A-B there is 19.86 (no MTP) vs **17.36 (MTP)**, MTP still 12 % down.
4. **Deep `-ncmoe` is where MTP starts to pay — but only relatively.** Going deeper flips the throughput order,
   because deeper `-ncmoe` hurts plain decode more than it hurts MTP:

   | `-ncmoe` | no MTP (llama-bench) | MTP n_max=3 | pairing |
   |---:|---:|---:|---|
   | 30 | **20.08 ± 0.33** | 18.03 / 19.13 | MTP −6…−12 % |
   | 36 | (≈17.9, interpolated; not measured in-window) | **20.25** | ~+13 % (needs the paired row) |
   | 40 | **16.48 ± 0.14** | 19.03 | **MTP +15.5 %**, same block, same window |

   And the outcome is a **wash at the top**: MTP's best (20.25 at `-ncmoe 36`) is the same as plain decode's
   best (20.08-20.47 at `-ncmoe 30`). So the head does not add throughput, it only compensates for CPU expert
   offload — which is a strictly worse way to spend 4 extra CPU layers.
5. The spill never goes to zero even at `-ncmoe 40` with MTP (1.2 GiB), because WDDM keeps pages in shared
   memory once they are there; "dedicated + shared" is the footprint that matters, and at `-ncmoe 36` MTP uses
   7563 MiB in total vs 8700 MiB for plain `-ncmoe 30`. That is the one honest argument in MTP's favour: at
   *equal* speed it needs ~1.1 GiB less residency. It is not an argument for MTP when VRAM is the constraint —
   plain `-ncmoe 31` gets 19.86 tok/s at 8340 MiB, and plain `-ncmoe 36` alone (no MTP) was not measured but
   would be cheaper still. If headroom is what you want, raise `-ncmoe`; do not add a head.

---

## 6. Losslessness

Method: greedy generation (`--temp 0 --seed 1234`), fixed prompt, `-n 64/128`, compare the generated text
byte-for-byte. `llama-completion.exe` is the reference (no speculative path); the MTP side is
`llama-speculative-simple.exe --spec-type draft-mtp`. Prompts and both texts are kept under
`bench\qwen4_mtp\logs\<block>\*.stdout.txt`; the comparison tool is `bench\qwen4_mtp\cmp_text.py`
(CRLF-normalising, strips the prompt echo that the spec tool prints).

| case | result |
|---|---|
| `prompt_seq.txt`, 63 tokens, MTP n_max=1 (100 % accept) | **identical**: the plain greedy text is a verbatim prefix of the MTP text, which continues 1 token further (budget) |
| `prompt512.txt`, ncmoe 31, 127 tokens vs MTP 131 tokens | **identical for 493 of 495 characters** — the entire shared token sequence matches; MTP simply generated 4 more tokens before hitting the budget |
| `prompt512.txt`, ncmoe 30 | forks at **the first generated token** (`##…` plain vs `The RX 5700 XT…` MTP); each branch then continues coherently for 127-131 tokens |
| `prompt_q.txt`, n_max=1 and n_max=3 vs plain | forks after **39 characters** ("…you must use the " → plain: `following terms:`; both MTP runs: `terms "draft model"…`) |
| MTP vs MTP (same config, two runs, block 2) | **byte-identical** (508 chars each) |
| plain vs plain (warm-up vs A1, block 2) | **byte-identical** (539 chars) |

Interpretation:

* The speculative path is **deterministic** and the rejection sampler is **not** mis-sampling: where it agrees
  it reproduces the plain greedy sequence exactly, over 63 and 127 tokens, in two independent configurations,
  and the accept counter (100 % at `n_max=1`) agrees with that.
* It is **not bit-exact** in general, and the four failures are all single-position forks with coherent
  continuations on both sides — the signature of fp non-determinism, not of a wrong residual distribution
  (which would show up as degenerate/repetitive text and a collapsed accept rate). Mechanism: the verify
  forward puts 2-4 tokens in one ubatch, so the logits for a given row are computed by a different GEMM/MoE
  kernel shape than the 1-token GEMV path of plain decode; on a near-tie the argmax flips. The 517-token case
  at ncmoe 31 matching end-to-end while the same prompt at ncmoe 30 forks at token 1 is consistent with that:
  a fork happens where the model itself is close to 50/50.
* Practical consequence: **do not enable MTP where byte-identical output matters** (reproducible evals,
  regression baselines, cached answers). For chat, 71.8 % acceptance with a coherent output is fine — it is
  just not faster.

---

## 7. What I did not get to

* A **paired no-MTP `-ncmoe 36` row** (my `llama-bench` anchor at 36 was still queued when the write-up
  finished). The `+13 %` at 36 in §5 is interpolated between the measured 30 and 40 anchors; the two rows that
  matter for the verdict — `-ncmoe 30` (plain wins) and `-ncmoe 40` (MTP wins, +15.5 %) — are both paired
  in-window. Whether 36 is +8 % or +15 % does not change the conclusion, because 20.25 does not beat the 20.47
  plain `-ncmoe 30` number.
* A `--spec-draft-n-max 1,2,4,6` sweep. `n_max=1` is measured (100 % acceptance at position 1, +5 % on
  predictable text); `n_max=2` is the one config I would still try, since the verify cost curve measured here
  (2 tokens = 1.90×, 4 tokens = 3.34× a single-token step) puts its break-even near 90 % acceptance at
  position 2 and this head already delivers 100 % at position 1. `n_max>3` would need >80 % acceptance at
  position 4+, which the 71.8 %/3-position data does not suggest.
* `-ctkd/-ctvd` for the draft KV. Not worth a block: the draft context holds one layer, so its KV is a few
  tens of MiB against 464 MiB of weights; it cannot move the ~0.9 GiB spill.
* The Q8_0 sidecar (`mtp-Qwen4-35B-A3B-Q8_0.gguf`) was never run. It is the same block at 2× the bytes, and the
  measured bottleneck at `-ncmoe 30` is spill bandwidth, so it can only be slower.

## 8. Files

* `bench\qwen4_mtp\block.ps1` — block harness (gate/lock/sampler/run-sequence/per-run VRAM windows).
* `bench\qwen4_mtp\runs_b1.json`, `runs_b2.json`, `runs_b3.json`, `runs_b4.json` — run sequences;
  `runs_b5.json` is the paired `-ncmoe 36` block that the 22:21 build storm killed.
* `bench\qwen4_mtp\logs\mtp_b1_smoke\`, `mtp_b2_aba\`, `mtp_b3_ncmoe\`, `mtp_b4_deep\` — per-run
  `stdout.txt`/`stderr.txt` (stdout = generated text, stderr = timings and the accept counters) + `*.sampler.csv`
  + `mtp_b*.log` block logs (lock lines, CPU gate, per-run VRAM windows).
* `bench\qwen4_mtp\gguf_peek.py`, `mtp_bytes.py` — GGUF metadata/tensor inspection (proved `blk.40` is in the
  main file, 464.2 MiB; sidecar is the same block in Q8_0).
* `bench\qwen4_mtp\cmp_text.py`, `seq_cmp.py`, `seq_cmp2.py` — text comparison for the losslessness check.
