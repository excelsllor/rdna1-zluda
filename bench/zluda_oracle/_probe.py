import sys

import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), file=sys.stderr)
if torch.cuda.is_available():
    print("dev", torch.cuda.get_device_name(0), file=sys.stderr)
try:
    import triton
    import triton.language as tl
    print("triton", triton.__version__, file=sys.stderr)

    @triton.jit
    def axpy(x_ptr, y_ptr, a, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        x = tl.load(x_ptr + i, mask=m, other=0.0)
        tl.store(y_ptr + i, a * x + 1.0, mask=m)

    import numpy as np
    n = 1000
    x = torch.randn(n, device="cuda")
    y = torch.empty(n, device="cuda")
    axpy[(triton.cdiv(n, 128),)](x, y, 2.5, n, BLOCK=128)
    ref = 2.5 * x.cpu().numpy() + 1.0
    err = np.max(np.abs(y.cpu().numpy() - ref))
    print("triton axpy max|d| =", err, file=sys.stderr)
except Exception as e:  # noqa: BLE001
    print("triton failed:", repr(e), file=sys.stderr)
