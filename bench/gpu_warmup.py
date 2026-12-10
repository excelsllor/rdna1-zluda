"""Short GPU warm-up for timing-sensitive CI checks.

RDNA1 (gfx1010) aggressively downclocks an idle GPU; the first timed kernels in
a fresh process can come out 2-5x slower than steady state and produce bogus
"timing regressions" against a baseline recorded on a warm card. Run this right
before bench/regression_gate.py: it loads the GPU for a few seconds so clocks
ramp before the gate measures anything.
"""

import time

import torch


def main() -> int:
    if not torch.cuda.is_available():
        print("GPU warmup skipped: CUDA not available")
        return 0
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    start = time.time()
    iters = 0
    while time.time() - start < 6.0:
        for _ in range(3):
            (a @ b).sum().item()
        iters += 3
    torch.cuda.synchronize()
    print(f"GPU warmup OK: {iters} 4096^2 fp16 matmuls in 6s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
