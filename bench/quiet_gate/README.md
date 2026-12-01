# quiet_gate — paired A/B runner that waits for a quiet machine

`bench/quiet_gate.py` wraps a benchmark command (llama-bench and friends) and
answers one question honestly: **given that the user works on this PC, is the
candidate really faster than the base?**

It does four things:

1. **Waits for a quiet window** — foreign GPU load ≤ `--gpu-max` (2%) and CPU ≤
   `--cpu-max` (10%) sustained for `--window` seconds (5).
2. **Runs an alternating series** `base / cand / base / cand …` so whatever
   noise is left hits both sides the same way.
3. **Monitors during every run** and marks the round invalid if the load went
   over the threshold; the whole round is repeated (`--max-attempts`, default 3).
4. **Writes a JSON report** with per-run time/load, medians over valid rounds,
   the candidate/base ratio with a 95% CI, and how many runs were thrown away.

No CUDA/MIG-style masking is involved — that was rejected because VRAM is not
partitioned along with the CUs and 40%-of-card numbers do not transfer to the
full card.

## Usage

```powershell
# the requested form: one command, A and B are the same shape
py -3.11 bench/quiet_gate.py --rounds 3 --pairs 2 -- `
    llama-bench -m <model> -ngl 99 -fa 0 -p 512 -n 128 -r 1

# candidate differs by one flag
py -3.11 bench/quiet_gate.py --cand-args "-fa 1" -- `
    llama-bench -m <model> -ngl 99 -p 512 -n 128 -r 1

# candidate differs by an env var (patched DLL directory, as in bench/q4kt)
py -3.11 bench/quiet_gate.py `
    --base-env "ZLUDA_DLL_DIR=D:\builds\stock" `
    --cand-env "ZLUDA_DLL_DIR=D:\builds\patched" `
    -- llama-bench -m <model> -ngl 99 -p 512 -n 128 -r 1

# candidate differs by model/build: quote the placeholder, '{side}' is eaten by
# PowerShell otherwise; %SIDE% and @side@ are shell-safe aliases
py -3.11 bench/quiet_gate.py --rounds 3 --pairs 2 -- `
    llama-bench -m "model-{side}.gguf" -ngl 99 -p 512 -n 128 -r 1

# no command at all: print the plan and the current load
py -3.11 bench/quiet_gate.py --dry-run --rounds 3 --pairs 2

# parser/aggregator/gate self-check, no GPU, no command
py -3.11 bench/quiet_gate.py --self-test --verbose

# inspect an existing log with the same parser the gate uses
py -3.11 bench/quiet_gate.py --parse-log bench/q4kt/sweep.txt
```

Output line (one per test that appears on both sides):

```
tg128: base 143.79 ± 0.48 | cand 151.84 ± 0.63 | ratio 1.056 ± 0.005 | dropped 0/12
```

* `base` / `cand` — median over the valid runs, `±` is the half-width of the
  bootstrap 95% CI of that median (not llama-bench's own σ, which is in the JSON
  per run).
* `ratio` — `median(cand) / median(base)`; `±` is the bootstrap 95% CI over the
  **pairs**, which is why pairing matters: resampling keeps each base next to
  the candidate measured beside it.
* `dropped d/a` — `d` runs discarded because their round was contaminated, out
  of `a` total command executions. A single dirty run voids the whole round, so
  `d` moves in steps of the round size (`2 × --pairs`).
* exit codes: `0` all rounds valid, `3` no quiet window was ever found (nothing
  ran), `4` finished but some rounds were thrown away, `5` nothing usable,
  `2` usage error.

## How "foreign" load is measured

The gate sums `\GPU Engine(pid_*_…_engtype_*)\Utilization Percentage` over **every
PID except our own process tree** (the wrapped benchmark is our child, so its own
GPU time is not counted as noise). The engine instances are read through
`pdh.dll` with `ctypes` (`PdhAddEnglishCounterW` + `PdhGetFormattedCounterArrayW`),
not through `Get-Counter`: one `Get-Counter` call costs ~0.5 s, which is useless
inside a 1 s run, while the PDH array call enumerates all 387 instances in ~2 ms.

Two things were learned the hard way on this box and are handled in the code:

* `lpdwBufferSize` is in **bytes including the instance-name strings**: 387
  instances need 60 958 bytes, not `387 × 24`. Allocating the latter corrupts the
  heap (`exit 0xC0000374`).
* instance names are lower case here (`pid_22116_…_engtype_Video Codec 0`), so PID
  and adapter parsing is case-insensitive.

CPU is `psutil.cpu_percent()` when psutil is present, otherwise
`\Processor(_Total)\% Processor Time` through the same PDH layer
(`--cpu-backend pdh`). During a run the *owned* CPU (our process + descendants)
is subtracted from the total, so the benchmark feeding tokens is not noise.

Per-run/per-round VRAM and the ACPI thermal-zone counter are recorded for
context only; they do not gate anything.

### Counter availability measured on this machine

`py -3.11 bench/quiet_gate/counter_inventory.py` prints the whole list; the
useful part:

| counter | instances | sample |
| --- | --- | --- |
| `\GPU Engine(*)\Utilization Percentage` | 387 | sum 6.5–56% (one Chrome instance alone was 38–47%) |
| `\GPU Engine(pid_4*)\Utilization Percentage` | 47 | wildcard instance filter works |
| `\Processor(_Total)\% Processor Time` | 1 | 7–26% |
| `\Processor Information(_Total)\% Processor Utility` | 1 | 7–46% |
| `\GPU Adapter Memory(*)\Dedicated Usage` | 2 | 1.42–1.52 GB |
| `\GPU Process Memory(*)\Dedicated Usage` | 26 | max 448 MB (one process) |
| `\Thermal Zone Information(*)\Temperature` | 2 | 290 (ACPI zone, units ambiguous — context only) |
| `\GPU Engine(*)\Running Time` | 387 | cumulative, not needed |
| `\Power Meter(*)\Power` | — | counter opens but reads fail `PDH_CSTATUS_NO_OBJECT 0x800007D5` |

`\Processor Information(_Total)\% Processor Performance` reads ~103.7, i.e. the
core clock is boosted ~4% above nominal; it is logged nowhere because it does not
help with gating.

## Semantics that matter

* **A round is the unit of validity.** `--pairs 2` means two `base,cand` pairs per
  round; if any run in the round sees contamination the *whole* round is repeated.
  Retrying only the bad run would mix timestamps and weaken the pairing.
* **Waits happen before every round attempt**, so a three-round series re-checks
  the machine rather than assuming the first window still holds.
* **Median, not mean.** One 300 t/s phantom would move a mean; the median over
  valid rounds ignores it (`aggregate/median-robust` self-test case).
* **Bootstrap seed is fixed** (`--seed`), so the same data gives the same CI.
* **No quiet window, no data.** With default thresholds and Chrome doing video
  decode, the gate exits 3 after `--wait-timeout` and never launches the command —
  which is the whole point.

## Report

`bench/quiet_gate/reports/gate-YYYYmmdd-HHMMSS.json` (override with `--report`):

```
schema, started_utc, finished_utc, dry_run, wall_s, python, platform,
config{...}, sides[{tag,argv,env_overrides}], plan[{round,slots}],
monitor{gpu_backend,cpu_backend,gpu_counter,cpu_counter,cpu_count,gpu_instances_live},
quiet_waits[{round,attempt,ok,waited_s,samples,last,reason}],
rounds[{round,valid,attempts_used,dropped_runs,runs[{side,pair,attempt,elapsed_s,
        returncode,valid,accepted,reason,records,foreign_gpu_pct{mean,max,p95},
        cpu_pct{...},foreign_cpu_pct{...},bad_frac,bad_samples,samples,
        thermal_zone_raw,stdout_tail}],load{...}}],
results{tg128:{base{n,median,sd,ci95,values},cand{...},
         ratio{value,ci95,percent_change,pair_ratios},n_pairs,unpaired}},
totals{attempts,dropped_runs,invalid_runs,valid_rounds,invalid_rounds,waited_s},
aborted, limitations[...]
```

`rounds[].runs` keeps every attempt, including the rejected ones, with
`accepted: false`, so the `dropped d/a` counter can be audited run by run.

## Self-test

`--self-test` runs 30 cases: parser against the real logs in this repo
(`bench/q4kt/sweep.txt`, `bench/q4kt/final.log` — UTF-16LE with BOM,
`bench/q4k_kernel/logs/gen_final.txt` — not a table at all, `sq_base.log`,
`agent20_llama.log`), synthetic tables, mojibake/± and decimal-comma variants, the
metadata lines that must *not* be parsed, aggregator medians/CI/robustness, the
plan shape, the quiet-window state machine (including "one dirty sample resets the
window"), run judging (single spike, sustained noise, foreign CPU, CPU-only
fallback), round retry and dropped accounting, and the output formatting.

## What is not covered

* **Thermal / clock drift between quiet windows.** The gate decides per window;
  a 3% session drift still biases base against candidate if the drift is faster
  than the alternation. `thermal_zone_raw` is recorded per run so the drift can be
  looked at afterwards, but nothing rejects on it (the ACPI zone is not the GPU
  die and reads a constant 290 here).
* **VRAM pressure as noise.** The counters show adapter/process memory, but the
  gate does not reject on it: another process holding VRAM does not necessarily
  cost throughput, and the threshold would be arbitrary.
* **Engine-type double counting.** Summing `3D` + `Copy` + `Video Codec` can exceed
  100%; that is fine for "is it idle" but not a utilisation percentage in the
  usual sense.
* **pid 4 (System) work** is attributed as foreign, because it genuinely is not
  ours; DWM/desktop compositing lands there.
* **Runs shorter than `--poll`** get only one or two load samples; use
  `--poll 0.05` for very short runs.
* **Load order / process warm-up** is not modelled — each run is a fresh process.
* **A/B sides must really differ.** The gate warns when the two command lines are
  identical, because then the ratio measures noise only.

## Files

* `bench/quiet_gate.py` — the runner (single file, stdlib + optional psutil).
* `bench/quiet_gate/counter_inventory.py` — which PDH counters work here.
* `bench/quiet_gate/fake_bench.py` — prints a llama-bench-shaped table so the
  whole pipeline can be tested without touching the GPU.
* `bench/quiet_gate/reports/` — sample reports from the dry/no-GPU tests.
