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
