import sys, time, types, torch
sys.path.insert(0, r'D:\ComfiV2\ComfyUI\custom_nodes\ComfyUI-GGUF')
sys.path.insert(0, r'D:\ComfiV2\bench')
import gguf, dequant as dq
path = r'D:\ComfyUI\models\unet\Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf'
r = gguf.GGUFReader(path)
best = None
for t in r.tensors:
    if len(t.shape) == 2 and t.tensor_type in dq.dequantize_functions:
        n = 1
        for d in t.shape: n *= int(d)
        if best is None or n > best[0]: best = (n, t)
n, t = best
data = torch.from_numpy(t.data).clone()
fake = types.SimpleNamespace(data=data, tensor_type=t.tensor_type, tensor_shape=torch.Size(t.shape), shape=torch.Size(t.shape))
dev = torch.device('cuda')

# baseline: dequantise + move, as ComfyUI-GGUF does today
def cold():
    w = dq.dequantize_tensor(fake, torch.float16)
    return w.to(dev)

# cached: dequantise once on host, copy per call
wc = dq.dequantize_tensor(fake, torch.float16)
def warm():
    return wc.to(dev, non_blocking=False)

for name, fn in (('dequant+copy (today)', cold), ('cached host copy', warm)):
    fn(); torch.cuda.synchronize()
    best_t = 1e9
    for _ in range(3):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); best_t = min(best_t, time.perf_counter()-t0)
    print(f'{name:22s}: {best_t*1e3:7.1f} ms')
print(f'tensor: {tuple(t.shape)}  host fp16 {wc.numel()*2/2**20:.0f} MiB')
