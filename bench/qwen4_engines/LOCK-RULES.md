# Shared GPU lock for the Qwen4 engine matrix — 2026-12-11

Two agents are completing the engine comparison on one card. The last attempt failed partly because
one agent overwrote another's lock mid-block and three measurement windows had to be thrown away.
This file is the single arbiter. Read it before every block.

## Rules that are not negotiable

1. **The lock is `D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock`**, one line: `<owner> <HH:mm:ss> <ttl_minutes>`.
2. **Take it atomically.** Create it only if it does not exist (`New-Item -ItemType File` fails if it
   exists, or use `[System.IO.File]::CreateNew`), then write your line. If creation fails, someone
   else owns it — do not write over it.
3. **A lock is stale only if** its timestamp is older than its own TTL. Then you may overwrite it,
   and you must say so in your report. A live lock, even from an agent you think is dead, is not
   yours to take.
4. **Check before you trust it**: `Get-Process llama-server,strata-poly,qwen38` — if the owner's
   process is gone and the timestamp is past TTL, it is stale. If the process is alive, wait.
5. **Hold at most 12 minutes.** Need more? Release, wait 60 s, re-acquire.
6. **Release when the block ends** — delete the file even if the run failed.
7. **Never leave a server running between blocks.** A `llama-server` from a crashed run answering on
   an inherited port is how a whole "variant" got measured against the wrong process last time.

## Also required, every block

* Record in your report: lock line (owner/time/ttl), background CPU max/mean, VRAM dedicated peak and
  WDDM shared peak.
* `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` for anything HIP, or `run-hip.cmd`. Without it the
  prefill numbers are on fallback Tensile kernels and are meaningless.
* Before a block: no `clang`, `hipcc`, `ninja`, or another agent's benchmark running; CPU load under
  20 % on four consecutive probes.

## Division of labour

| agent | owns | must not touch |
|---|---|---|
| `qwen4-32k` | llama.cpp Vulkan and llama.cpp HIP at 32768, plus MTP-3 at 32k | colibri, PolyStrata |
| `engines-external` | colibri (Vulkan) and PolyStrata (HIP) at 4096 and 32768 | llama.cpp servers |

Both need the same card, so they interleave by the lock, not by wishful thinking. If the lock is
held, do file work (read logs, prepare commands, write report sections) instead of starting a run.

## Long blocks: 2026-12-13

A single measurement sometimes cannot fit 12 minutes: an 110k-token prefill on Qwen4 measured
**781 s wall** (257 s of it SSD waits for 6.19 GiB of PLE reads), and two blocks overran the lease
by 70 and 95 s before this rule existed.

So there are now two kinds of block:

* **normal** — 12-minute TTL, the default, everything else unchanged.
* **long** — TTL up to **30 minutes**, allowed only when the block is *one* run whose prefill alone
  cannot fit 12 minutes. The lock line says so explicitly:

  `<owner> long <HH:mm:ss> 30`

  Rules that still apply: never extend a lease in place (release, wait 60 s, re-acquire), release
  the moment the block ends, and record in the report that the block was a long one and how long it
  actually took. A long block may not be taken while any other block is live, and it must not be
  used to chain several runs — one prefill, one decode, done.

**Exit codes are mandatory from now on.** A block that reports "clean exit" must prove it:
`$p.WaitForExit(); $p.ExitCode`. The PolyStrata harness never captured them, so its "clean exit"
rests only on the report line having been printed — that is not evidence.
