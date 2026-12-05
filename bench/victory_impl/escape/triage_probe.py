import torch
import triton
import triton.language as tl


@triton.jit
def triage_probe(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0)
    s = tl.sum(x, axis=0)
    y = s / (1.0 + tl.abs(s))
    tl.store(y_ptr + i, y, mask=m)


n = 4096
x = torch.randn(n, device="cuda")
y = torch.empty_like(x)
triage_probe[(triton.cdiv(n, 256),)](x, y, n, BLOCK=256)
torch.cuda.synchronize()
print("triage probe ok", float(y[0]))
