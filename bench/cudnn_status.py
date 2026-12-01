"""Live cuDNN/MIOpen status check on the current ZLUDA build.

Order matters: first probe the raw cuDNN paths (expected BN/LSTM failures),
then enable zluda_ops fallbacks and verify conv/pool/BN/RNN actually run.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from common import bench_median, save_report

DEV = "cuda"
torch.manual_seed(0)
res = {"torch": torch.__version__, "cudnn_version": torch.backends.cudnn.version(),
       "device": torch.cuda.get_device_name(0), "cases": {}}


def add(name, ok, detail="", **kw):
    res["cases"][name] = {"ok": bool(ok), "detail": detail, **kw}
    print(f"{'OK  ' if ok else 'FAIL'} {name:<28} {detail}")


def try_path(fn):
    try:
        fn()
        return "OK"
    except Exception as e:  # noqa: BLE001
        return type(e).__name__ + ": " + str(e)[:90]


# ---- raw cuDNN paths (no fallbacks installed yet) -------------------------
x = torch.randn(2, 16, 16, 16, device=DEV)
w = torch.randn(32, 16, 3, 3, device=DEV)
y = F.conv2d(x, w, padding=1)
yc = F.conv2d(x.cpu(), w.cpu(), padding=1)
err = (y.cpu() - yc).abs().max().item()
add("conv2d_fp32_correct", err < 1e-3, f"max_abs={err:.2e}")

xh = torch.randn(8, 64, 56, 56, device=DEV, dtype=torch.float16)
wh = torch.randn(64, 64, 3, 3, device=DEV, dtype=torch.float16)
t_fwd = bench_median(lambda: F.conv2d(xh, wh, padding=1), warmup=3)
xh32 = xh.float(); wh32 = wh.float()
t_fwd32 = bench_median(lambda: F.conv2d(xh32, wh32, padding=1), warmup=3)
add("conv2d_fwd", True, "via MIOpen", fwd_fp16_ms=t_fwd, fwd_fp32_ms=t_fwd32)

xh_g = xh.clone().requires_grad_(True); wh_g = wh.clone().requires_grad_(True)
def fwd_bwd():
    yy = F.conv2d(xh_g, wh_g, padding=1)
    yy.sum().backward()
    xh_g.grad = wh_g.grad = None
t_bwd = bench_median(fwd_bwd, warmup=2)
add("conv2d_fwd_bwd_fp16", True, "", ms=t_bwd)

xd = torch.randn(4, 64, 32, 32, device=DEV, dtype=torch.float16)
wd = torch.randn(64, 1, 3, 3, device=DEV, dtype=torch.float16)
yd = F.conv2d(xd, wd, padding=1, groups=64)
add("conv2d_depthwise_fp16", torch.isfinite(yd).all().item(), f"max={yd.abs().max().item():.1f}")

xt = torch.randn(2, 16, 16, 16, device=DEV, dtype=torch.float16)
wt = torch.randn(16, 8, 3, 3, device=DEV, dtype=torch.float16)
yt = F.conv_transpose2d(xt, wt, padding=1)
add("conv_transpose2d_fp16", torch.isfinite(yt).all().item(), f"shape={tuple(yt.shape)}")

pm = F.max_pool2d(xh, 2)
pa = F.avg_pool2d(xh, 2)
add("pool2d_fp16", torch.isfinite(pm).all().item() and torch.isfinite(pa).all().item(),
    f"maxpool={tuple(pm.shape)} avgpool={tuple(pa.shape)}")

bn_raw = try_path(lambda: torch.nn.BatchNorm2d(64).cuda().half()(xh).sum().item())
add("batchnorm_raw_cudnn", bn_raw == "OK", bn_raw)

lstm_raw = try_path(lambda: torch.nn.LSTM(32, 64, batch_first=True).cuda()(torch.randn(2, 8, 32, device=DEV)))
add("lstm_raw_cudnn", lstm_raw == "OK", lstm_raw)

# ---- fallbacks (what zluda_ops.auto installs automatically) --------------
from zluda_ops import cudnn_fallback
cudnn_fallback.install()

bn32 = torch.nn.BatchNorm2d(64).cuda().float()
y_bn = bn32(xh32)
y_ref = F.batch_norm(xh32.cpu(), None, None, bn32.weight.cpu(), bn32.bias.cpu(), training=True)
err_bn = (y_bn.cpu() - y_ref).abs().max().item()
add("batchnorm_native_fallback", err_bn < 1e-2, f"max_abs={err_bn:.2e}")

with cudnn_fallback.rnn_context():
    lstm = torch.nn.LSTM(32, 64, num_layers=2, batch_first=True).cuda()
    gru = torch.nn.GRU(32, 64, num_layers=1, batch_first=True).cuda()
    xi = torch.randn(4, 16, 32, device=DEV)
    yo, _ = lstm(xi)
    go, _ = gru(xi)
add("lstm_gru_rnn_context", torch.isfinite(yo).all().item() and torch.isfinite(go).all().item(),
    f"lstm={tuple(yo.shape)} gru={tuple(go.shape)}")

ok = sum(1 for v in res["cases"].values() if v["ok"])
res["summary"] = f"{ok}/{len(res['cases'])}"
print("SUMMARY", res["summary"])
save_report("cudnn_status", res)
