"""Stress the PyTorch cudaMallocAsync allocator path (mempool APIs) under ZLUDA."""
import gc
import torch

print("torch", torch.__version__, "alloc conf:", torch.cuda.get_allocator_backend())
dev = "cuda"


def stats(tag):
    s = torch.cuda.memory_stats()
    keys = ["allocated_bytes.all.current", "allocated_bytes.all.peak",
            "reserved_bytes.all.current", "reserved_bytes.all.peak",
            "active_bytes.all.current", "inactive_split_bytes.all.current"]
    print(tag, " ".join(f"{k.split('.')[0]}={(s[k] / 1e6 if k in s else -1):.1f}MB" for k in keys), flush=True)


stats("start")
x = torch.randn(1024, 1024, device=dev, dtype=torch.float16)
y = torch.randn(1024, 1024, device=dev, dtype=torch.float16)
for _ in range(3):
    z = (x @ y) + x
torch.cuda.synchronize()
print("matmul ok", float(z.float().abs().mean()), flush=True)
stats("after matmul")

del z, y
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
stats("after empty_cache (trim)")

torch.cuda.reset_peak_memory_stats()
stats("after reset_peak")

# conv / softmax / layernorm
a = torch.randn(4, 3, 32, 32, device=dev, dtype=torch.float16)
w = torch.randn(8, 3, 3, 3, device=dev, dtype=torch.float16)
c = torch.nn.functional.conv2d(a, w, padding=1)
c = torch.softmax(c.reshape(4, -1).float(), dim=-1).half()
c = torch.nn.functional.layer_norm(c, (c.shape[-1],))
torch.cuda.synchronize()
print("conv/softmax/ln ok", float(c.float().abs().mean()), flush=True)

# tiny training loop
lin = torch.nn.Linear(128, 64, device=dev, dtype=torch.float16)
opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
inp = torch.randn(256, 128, device=dev, dtype=torch.float16)
target = torch.randn(256, 64, device=dev, dtype=torch.float16)
for step in range(5):
    out = lin(inp)
    loss = torch.nn.functional.mse_loss(out, target)
    opt.zero_grad()
    loss.backward()
    opt.step()
torch.cuda.synchronize()
print("train steps ok loss=", float(loss), flush=True)
stats("after train")

# big alloc/free churn
tensors = []
for i in range(20):
    tensors.append(torch.empty(4 * 1024 * 1024, device=dev, dtype=torch.uint8))
for t in tensors:
    t.fill_(1)
torch.cuda.synchronize()
del tensors
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
stats("end")
print("ALL OK", flush=True)
