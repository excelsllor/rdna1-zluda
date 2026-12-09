import torch, time, math
torch.manual_seed(0)
dev='cuda'; dt=torch.float16
bh, n, d = 8, 8192, 128
q = torch.randn(bh, n, d, device=dev, dtype=dt)
k = torch.randn(bh, n, d, device=dev, dtype=dt)
v = torch.randn(bh, n, d, device=dev, dtype=dt)
scale = d ** -0.5

def peak(fn):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter(); out=fn(); torch.cuda.synchronize(); dt_=time.perf_counter()-t0
    return dt_, torch.cuda.max_memory_allocated()/1e9, out

# 1) full attention (what OOMs)
def full():
    s = torch.matmul(q, k.transpose(-1,-2)) * scale
    return torch.matmul(s.softmax(-1).to(dt), v)

# 2) ComfyUI style: split only over Q
def qsplit(steps):
    out = torch.empty(bh, n, d, device=dev, dtype=dt)
    cs = math.ceil(n/steps)
    for i in range(0, n, cs):
        s = torch.matmul(q[:, i:i+cs], k.transpose(-1,-2)) * scale
        out[:, i:i+cs] = torch.matmul(s.softmax(-1).to(dt), v)
        del s
    return out

# 3) chunked over Q and K with online softmax
def kchunk(cq, ck):
    out = torch.empty(bh, n, d, device=dev, dtype=dt)
    for i in range(0, n, cq):
        qc = q[:, i:i+cq]
        m = torch.full((bh, qc.shape[1], 1), float('-inf'), device=dev, dtype=dt)
        l = torch.zeros((bh, qc.shape[1], 1), device=dev, dtype=dt)
        acc = torch.zeros((bh, qc.shape[1], d), device=dev, dtype=dt)
        for j in range(0, n, ck):
            s = torch.matmul(qc, k[:, j:j+ck].transpose(-1,-2)) * scale
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            p = torch.exp(s - m_new)
            corr = torch.exp(m - m_new)
            l = l * corr + p.sum(-1, keepdim=True)
            acc = acc * corr + torch.matmul(p, v[:, j:j+ck])
            m = m_new
        out[:, i:i+cq] = acc / l
    return out

# 4) SDPA (efficient backend if available)
def sdpa():
    return torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)

ref = full()
for name, fn in (('full', lambda: ref), ('qsplit 8', lambda: qsplit(8)),
                 ('kchunk 1024x1024', lambda: kchunk(1024,1024)),
                 ('kchunk 512x2048', lambda: kchunk(512,2048)),
                 ('sdpa', sdpa)):
    try:
        t, mem, out = peak(fn)
        d_ = (out.float()-ref.float()).abs().max().item() if name!='full' else 0.0
        print(f'{name:18s} {t*1e3:8.1f} ms  peak {mem:6.2f} GB  max|diff| {d_:.5f}')
    except Exception as e:
        print(f'{name:18s} FAILED: {str(e)[:80]}')
