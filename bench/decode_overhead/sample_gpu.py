"""sample_gpu.py <seconds> -- print the GPU-engine / CPU utilisation distribution
of every process on the box, and of llama-bench/opbench specifically.

Runs independently of the measured process (no pipes, no waiting), so it cannot
deadlock the benchmark.  GPU counters come from quiet_gate's PDH wrapper.
"""
import sys
import time

sys.path.insert(0, r"D:\Ai_Progs\Zluda\bench")
from quiet_gate import LoadProbe  # noqa: E402

def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")

def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    probe = LoadProbe(gpu_backend="pdh", cpu_backend="auto",
                      exe_names=["llama-bench.exe", "opbench.exe"])
    t0 = time.time()
    ours, foreign, total, cpu = [], [], [], []
    while time.time() - t0 < secs:
        l = probe.sample()
        if l.gpu_owned_pct is not None:
            ours.append(l.gpu_owned_pct)
        if l.foreign_gpu_pct is not None:
            foreign.append(l.foreign_gpu_pct)
        if l.total_gpu_pct is not None:
            total.append(l.total_gpu_pct)
        if l.cpu_pct is not None:
            cpu.append(l.cpu_pct)
        time.sleep(0.05)
    probe.close()
    busy = [v for v in ours if v > 20.0]
    print(f"samples={len(ours)}  seconds={secs}")
    print("ours  : median(all) %.1f  median(busy>20) %.1f  mean(busy) %.1f  max %.1f  busy_n %d"
          % (med(ours), med(busy), sum(busy) / len(busy) if busy else 0, max(ours) if ours else 0, len(busy)))
    print("foreign: median %.1f max %.1f" % (med(foreign), max(foreign) if foreign else 0))
    print("allgpu : median(busy>20) %.1f" % med([v for v in total if v > 20.0]))
    print("cpu    : median %.1f max %.1f" % (med(cpu), max(cpu) if cpu else 0))
    if busy:
        m = med(busy)
        print("busy samples below %.0f%% of their own median: %.0f%%"
              % (80, 100.0 * sum(1 for v in busy if v < 0.8 * m) / len(busy)))


if __name__ == "__main__":
    main()
