"""Fake llama-bench used only to exercise quiet_gate.py end to end.

It touches no GPU: it prints a real-format llama-bench table with a scripted
candidate speedup and sleeps a little, so the gate's wait/spawn/monitor/parse/
aggregate/report path can be tested without the card.

usage: py -3.11 fake_bench.py <side-tag> [--sleep 0.6]
"""
import random
import sys
import time

TAG = sys.argv[1] if len(sys.argv) > 1 else "base"
SLEEP = 0.6
if "--sleep" in sys.argv:
    SLEEP = float(sys.argv[sys.argv.index("--sleep") + 1])

# base 143.48, candidate ~6% faster; pp512 base 819.17, candidate ~1% slower
VALUES = {
    "base": {"pp512": (819.17, 11.46), "tg128": (143.48, 1.70)},
    "cand": {"pp512": (810.55, 9.82), "tg128": (152.10, 2.85)},
}
vals = VALUES.get(TAG, VALUES["base"])
# per-run jitter so the CI/bootstrap output is non-degenerate, like a real box
rng = random.Random(f"{TAG}-{time.time_ns()}")

print("ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8176 MiB):")
print("  Device 0: AMD Radeon RX 5700 XT [ZLUDA], compute capability 8.6, VMM: no, VRAM: 8176 MiB")
print("| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |")
print("| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |")
for test in ("pp512", "tg128"):
    mean, std = vals[test]
    mean = mean * (1.0 + rng.uniform(-0.008, 0.008))
    print(f"| gemma 2B Q4_K - Medium         |   1.39 GiB |     2.51 B | ROCm       |  99 |   0 | "
          f"          {test} |  {mean:9.2f} \u00b1 {std:.2f} |")
    sys.stdout.flush()
    time.sleep(SLEEP / 2)
print("build: fake (1)")
