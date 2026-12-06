"""mon.py -- run a command and sample GPU-engine / CPU utilisation while it runs.

Reuses quiet_gate's PDH samplers (the only reliable sub-second GPU counter on this
box).  Prints, for the *whole* run and for the middle 80 % of it:

  ours_gpu   sum of \\GPU Engine utilisation over instances that belong to the
             wrapped process.  For a single compute stream this is "how much of
             the time the GPU was busy executing our kernels" (100 % = saturated).
  foreign    same sum over everybody else (DWM, wallpaper, the DSH GUI).
  cpu        whole-machine CPU %.

Usage: py -3.11 mon.py <exe> [args...]
"""
import subprocess
import sys
import time

sys.path.insert(0, r"D:\Ai_Progs\Zluda\bench")
from quiet_gate import LoadProbe  # noqa: E402

def main():
    argv = sys.argv[1:]
    exe = argv[0]
    names = [exe.split("\\")[-1]]
    probe = LoadProbe(gpu_backend="pdh", cpu_backend="auto", exe_names=names)
    t0 = time.time()
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    samples = []
    while p.poll() is None:
        load = probe.sample()
        samples.append((time.time() - t0, load.gpu_owned_pct, load.foreign_gpu_pct,
                        load.total_gpu_pct, load.cpu_pct))
        time.sleep(0.1)
    out = p.stdout.read().decode("utf-8", "replace")
    probe.close()

    def stats(rows, idx):
        vals = [r[idx] for r in rows if r[idx] is not None]
        if not vals:
            return "n/a"
        vals.sort()
        med = vals[len(vals) // 2]
        return f"med={med:6.1f} max={vals[-1]:6.1f} n={len(vals)}"

    print(out[-4000:])
    if samples:
        a = int(len(samples) * 0.10)
        b = int(len(samples) * 0.90)
        mid = samples[a:b] or samples
        print("---- utilisation samples (%.1f s total) ----" % (samples[-1][0]))
        print("ours_gpu  all:", stats(samples, 1), "| mid80:", stats(mid, 1))
        print("foreign   all:", stats(samples, 2), "| mid80:", stats(mid, 2))
        print("allgpu    all:", stats(samples, 3), "| mid80:", stats(mid, 3))
        print("cpu       all:", stats(samples, 4), "| mid80:", stats(mid, 4))
        # how often was our own GPU utilisation below 50 / 80 % of its own median
        ours = [r[1] for r in mid if r[1] is not None]
        if ours:
            ours.sort()
            med = ours[len(ours) // 2]
            if med > 0:
                low50 = sum(1 for v in ours if v < 0.5 * med) / len(ours)
                low80 = sum(1 for v in ours if v < 0.8 * med) / len(ours)
                print(f"fraction of mid80 samples below 50%% of median: {low50*100:.0f}% ; "
                      f"below 80%%: {low80*100:.0f}%")


if __name__ == "__main__":
    main()
