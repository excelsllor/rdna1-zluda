"""Validate/benchmark fast Mamba2/Mamba3 paths under ZLUDA using the pure-Triton
mamba_ssm shim in ``integrations/mamba_ssm``.

Run:  run-zluda.cmd venv\Scripts\python.exe bench\mamba_fast_test.py
      run-zluda.cmd venv\Scripts\python.exe bench\mamba_fast_test.py --only mamba2
"""
import argparse
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch  # noqa: E402

DEV = "cuda"
DT = torch.float16


def sync():
    torch.cuda.synchronize()


def timed(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    sync()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    sync()
    return e0.elapsed_time(e1) / iters


def diff(a, b):
    d = (a.float() - b.float()).abs()
    return d.max().item(), d.mean().item(), (d > 0.1).sum().item() / d.numel()


def build_mamba2(dtype=DT):
    from fla.layers.mamba2 import Mamba2
    return Mamba2(
        hidden_size=64, num_heads=8, head_dim=16, state_size=16, expand=2,
        conv_kernel=4, chunk_size=64, layer_idx=0,
    ).to(DEV, dtype).eval()


def test_mamba2(seqs=(64, 512, 2048), batch=2):
    import fla.layers.mamba2 as m2mod
    print(f"fla mamba2: is_fast_path_available={m2mod.is_fast_path_available}")
    torch.manual_seed(0)
    layer = build_mamba2()
    print(f"Mamba2 backend={layer.backend} num_heads={layer.num_heads} conv_dim={layer.conv_dim}")
    for T in seqs:
        x = torch.randn(batch, T, 64, device=DEV, dtype=DT)
        try:
            with torch.no_grad():
                y_fast, _, _ = layer(x)
                y_ref, _, _ = layer.torch_forward(x)
                torch.cuda.synchronize()
            mx, mn, frac = diff(y_fast, y_ref)
            ok = bool(torch.isfinite(y_fast).all().item() and torch.isfinite(y_ref).all().item())
            noise = y_fast.float().abs().mean().item()
            with torch.no_grad():
                t_fast = timed(lambda: layer(x)[0], iters=20, warmup=5)
                t_ref = timed(lambda: layer.torch_forward(x)[0], iters=3, warmup=1)
            print(f"Mamba2 T={T}: finite={ok} |y|={noise:.3f} fast_vs_ref max={mx:.4e} mean={mn:.4e} "
                  f"frac>0.1={frac:.4f} | fast {t_fast*1000:.1f} ms ({T/t_fast:.0f} tok/s) "
                  f"ref {t_ref*1000:.1f} ms ({t_ref/t_fast:.2f}x)")
        except Exception:
            print(f"Mamba2 T={T}: FAIL")
            traceback.print_exc()
    # fp32 numeric check (isolates fp16 noise)
    try:
        lay32 = build_mamba2(torch.float32)
        lay32.load_state_dict(layer.state_dict())
        x32 = torch.randn(batch, 128, 64, device=DEV, dtype=torch.float32)
        with torch.no_grad():
            a = lay32(x32)[0]
            b = lay32.torch_forward(x32)[0]
        mx, mn, frac = diff(a, b)
        print(f"Mamba2 fp32 T=128: fast_vs_ref max={mx:.4e} mean={mn:.4e} frac>0.1={frac:.4f}")
        with torch.no_grad():
            t32f = timed(lambda: lay32(x32)[0], iters=10, warmup=3)
            t32r = timed(lambda: lay32.torch_forward(x32)[0], iters=3, warmup=1)
        print(f"Mamba2 fp32 T=128: fast {t32f*1000:.1f} ms ref {t32r*1000:.1f} ms ({t32r/t32f:.2f}x)")
    except Exception:
        print("Mamba2 fp32: FAIL")
        traceback.print_exc()
    # decode path (selective_state_update) via fla Cache
    try:
        from fla.models.utils import Cache
        x = torch.randn(batch, 66, 64, device=DEV, dtype=DT)
        past = Cache()
        with torch.no_grad():
            y_pref = layer(x[:, :64], past_key_values=past, use_cache=True)[0]
            y1 = layer(x[:, 64:65], past_key_values=past, use_cache=True)[0]
            y2 = layer(x[:, 65:66], past_key_values=past, use_cache=True)[0]
            y_full = layer(x)[0]
        mx1, mn1, _ = diff(y1, y_full[:, 64:65])
        mx2, mn2, _ = diff(y2, y_full[:, 65:66])
        print(f"Mamba2 decode: pref_finite={bool(torch.isfinite(y_pref).all().item())} "
              f"step1_vs_full max={mx1:.4e} mean={mn1:.4e} step2 max={mx2:.4e} mean={mn2:.4e}")
        past = Cache()
        with torch.no_grad():
            layer(x[:, :64], past_key_values=past, use_cache=True)
            x1 = x[:, 64:65]
            t_step = timed(lambda: layer(x1, past_key_values=past, use_cache=True), iters=20, warmup=5)
        print(f"Mamba2 decode: {t_step*1000:.2f} ms/token ({1/t_step:.1f} tok/s)")
    except Exception:
        print("Mamba2 decode: FAIL")
        traceback.print_exc()
    # training/backward path (fused split kernel) - requires causal_conv1d ext
    try:
        xg = torch.randn(batch, 64, 64, device=DEV, dtype=DT, requires_grad=True)
        layer.train()
        y = layer(xg)[0]
        y.float().sum().backward()
        g = xg.grad
        print(f"Mamba2 backward: out_finite={bool(torch.isfinite(y).all().item())} "
              f"grad_finite={bool(g is not None and torch.isfinite(g).all().item())}")
    except Exception:
        print("Mamba2 backward: SKIP/FAIL (training fused kernel needs causal_conv1d)")
        traceback.print_exc()
    finally:
        layer.eval()
    return True


def test_mamba3(seqs=(64, 512), batch=2):
    import fla.layers.mamba3 as m3mod
    print(f"fla mamba3: fast={m3mod.is_fast_path_available} siso={m3mod.mamba3_siso_combined is not None} "
          f"step={m3mod.mamba3_step_fn is not None} rotary={m3mod.apply_rotary_qk_inference_fwd is not None}")
    torch.manual_seed(0)
    layer = m3mod.Mamba3(
        hidden_size=64, head_dim=16, state_size=16, expand=2, chunk_size=16, layer_idx=0,
    ).to(DEV, DT).eval()
    print(f"Mamba3 num_heads={layer.num_heads} chunk_size={layer.chunk_size}")
    for T in seqs:
        x = torch.randn(batch, T, 64, device=DEV, dtype=DT)
        try:
            with torch.no_grad():
                y = layer(x)[0]
            yf = bool(torch.isfinite(y).all().item())
            print(f"Mamba3 T={T}: out={tuple(y.shape)} finite={yf} mean_abs={y.float().abs().mean().item():.5f}")
            if not yf:
                continue
            with torch.no_grad():
                t = timed(lambda: layer(x)[0], iters=10, warmup=3)
            print(f"Mamba3 T={T}: fast {t*1000:.1f} ms ({T/t:.0f} tok/s)")
            try:
                torch.manual_seed(1)
                lay8 = m3mod.Mamba3(hidden_size=64, head_dim=16, state_size=16, expand=2,
                                    chunk_size=8, layer_idx=0).to(DEV, DT)
                lay8.load_state_dict(layer.state_dict())
                with torch.no_grad():
                    y8 = lay8(x)[0]
                mx, mn, _ = diff(y, y8)
                print(f"Mamba3 T={T}: chunk16_vs_chunk8 max={mx:.4e} mean={mn:.4e}")
            except Exception:
                print(f"Mamba3 T={T}: chunk8 check FAIL")
                traceback.print_exc()
        except Exception:
            print(f"Mamba3 T={T}: FAIL")
            traceback.print_exc()
    try:
        xg = torch.randn(batch, 64, 64, device=DEV, dtype=DT, requires_grad=True)
        layer.train()
        y = layer(xg)[0]
        y.float().sum().backward()
        g = xg.grad
        print(f"Mamba3 backward: out_finite={bool(torch.isfinite(y).all().item())} "
              f"grad_finite={bool(g is not None and torch.isfinite(g).all().item())}")
    except Exception:
        print("Mamba3 backward: FAIL")
        traceback.print_exc()
    finally:
        layer.eval()
    try:
        with torch.no_grad():
            y, _, _ = layer(torch.randn(batch, 1, 64, device=DEV, dtype=DT))
        print(f"Mamba3 T=1 (no cache): finite={bool(torch.isfinite(y).all().item())}")
    except Exception:
        print("Mamba3 T=1: FAIL")
        traceback.print_exc()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["mamba2", "mamba3"], default=None)
    args = ap.parse_args()
    print("cuda", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // 2**20, "MiB")
    if args.only in (None, "mamba2"):
        try:
            test_mamba2()
        except Exception:
            traceback.print_exc()
    if args.only in (None, "mamba3"):
        try:
            test_mamba3()
        except Exception:
            traceback.print_exc()
    print("DONE")


if __name__ == "__main__":
    main()
