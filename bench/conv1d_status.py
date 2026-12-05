"""conv1d / conv_transpose1d on ZLUDA (cuDNN -> MIOpen; PyTorch maps 1d to 2d).

Checks correctness vs CPU (fp32), fp16/fp32 forward+backward timing on
audio/speech-like shapes, stride/padding/dilation/groups variants, and whether
channels_last memory format applies (1d uses channels_last_1d).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from common import bench_median, save_report

DEV = "cuda"
torch.manual_seed(0)
res = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0),
       "cudnn_version": torch.backends.cudnn.version(), "cases": {}}


def add(name, ok, detail="", **kw):
    res["cases"][name] = {"ok": bool(ok), "detail": detail, **kw}
    print(f"{'OK  ' if ok else 'FAIL'} {name:<30} {detail}")


def try_path(fn):
    try:
        r = fn()
        return True, r
    except Exception as e:  # noqa: BLE001
        return False, type(e).__name__ + ": " + str(e)[:110]


# ---- correctness fp32 vs CPU ---------------------------------------------
x = torch.randn(2, 8, 64, device=DEV)
w = torch.randn(16, 8, 3, device=DEV)
y = F.conv1d(x, w, padding=1)
yc = F.conv1d(x.cpu(), w.cpu(), padding=1)
add("conv1d_fp32_correct", (y.cpu() - yc).abs().max().item() < 1e-3,
    f"max_abs={(y.cpu() - yc).abs().max().item():.2e}", shape=list(y.shape))

# small fp16 correctness vs fp32 (tolerance loose)
x16 = x.half(); w16 = w.half()
y16 = F.conv1d(x16, w16, padding=1).float()
add("conv1d_fp16_correct", (y16.cpu() - yc).abs().max().item() < 5e-2,
    f"max_abs={(y16.cpu() - yc).abs().max().item():.2e}")

# ---- timing: audio-ish shapes --------------------------------------------
for tag, (b, cin, L, cout, k, stride, pad, dil, groups) in {
    "conv1d_80x1000x64_k3": (1, 80, 1000, 64, 3, 1, 1, 1, 1),
    "conv1d_256x256x256_k3": (8, 256, 256, 256, 3, 1, 1, 1, 1),
    "conv1d_stride2_256x256": (8, 256, 256, 256, 3, 2, 1, 1, 1),
    "conv1d_depthwise_64x4096": (4, 64, 4096, 64, 3, 1, 1, 1, 64),
}.items():
    for dt in (torch.float32, torch.float16):
        ok, out = try_path(lambda: F.conv1d(
            torch.randn(b, cin, L, device=DEV, dtype=dt),
            torch.randn(cout, cin // groups, k, device=DEV, dtype=dt),
            stride=stride, padding=pad, dilation=dil, groups=groups))
        if ok:
            ms = bench_median(lambda: F.conv1d(
                torch.randn(b, cin, L, device=DEV, dtype=dt),
                torch.randn(cout, cin // groups, k, device=DEV, dtype=dt),
                stride=stride, padding=pad, dilation=dil, groups=groups), warmup=3)
            # fwd+bwd
            def fwd_bwd():
                xx = torch.randn(b, cin, L, device=DEV, dtype=dt, requires_grad=True)
                ww = torch.randn(cout, cin // groups, k, device=DEV, dtype=dt, requires_grad=True)
                F.conv1d(xx, ww, stride=stride, padding=pad, dilation=dil,
                         groups=groups).sum().backward()
            bw = bench_median(fwd_bwd, warmup=2)
            add(f"{tag}_{str(dt).split('.')[-1]}", True, f"fwd={ms:.3f}ms fwd+bwd={bw:.3f}ms")
        else:
            add(f"{tag}_{str(dt).split('.')[-1]}", False, out)

# ---- conv_transpose1d -----------------------------------------------------
ok, out = try_path(lambda: F.conv_transpose1d(
    torch.randn(2, 16, 32, device=DEV, dtype=torch.float16),
    torch.randn(16, 8, 3, device=DEV, dtype=torch.float16), padding=1))
add("conv_transpose1d_fp16", ok, "" if ok else out, shape=(tuple(out.shape) if ok else None))
ok, out = try_path(lambda: F.conv_transpose1d(
    torch.randn(2, 16, 32, device=DEV),
    torch.randn(16, 8, 3, device=DEV), padding=1))
add("conv_transpose1d_fp32", ok, "" if ok else out)

# ---- channels_last_1d -----------------------------------------------------
ok, out = try_path(lambda: F.conv1d(
    torch.randn(2, 8, 64, device=DEV).to(memory_format=torch.channels_last_1d),
    torch.randn(16, 8, 3, device=DEV), padding=1))
if ok:
    ms_cl = bench_median(lambda: F.conv1d(
        torch.randn(2, 8, 64, device=DEV).to(memory_format=torch.channels_last_1d),
        torch.randn(16, 8, 3, device=DEV), padding=1), warmup=3)
    add("conv1d_channels_last_1d", True, f"fwd={ms_cl:.3f}ms")
else:
    add("conv1d_channels_last_1d", False, out)

ok = sum(1 for v in res["cases"].values() if v["ok"])
res["summary"] = f"{ok}/{len(res['cases'])}"
print("SUMMARY", res["summary"])
save_report("conv1d_status", res)
