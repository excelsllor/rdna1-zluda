"""Mamba2/Mamba3 layer benchmark on ZLUDA: prefill + decode.

Run without the shim for the FLA naive Mamba2 fallback:
    run-zluda.cmd venv\\Scripts\\python.exe bench\\mamba_bench.py
Run with the pure-Triton mamba_ssm shim for the fast paths:
    run-zluda.cmd venv\\Scripts\\python.exe bench\\mamba_bench.py --shim
"""
import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--shim", action="store_true")
ap.add_argument("--Ts", default="64,512,2048")
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--decode-iters", type=int, default=32)
args = ap.parse_args()

if args.shim:
    sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch

from fla.layers.mamba2 import Mamba2, is_fast_path_available as m2_fast
from fla.layers.mamba3 import Mamba3, is_fast_path_available as m3_fast
from fla.models.utils import Cache

DEV = "cuda"
DT = torch.float16
torch.manual_seed(0)


def make_m2():
    return Mamba2(hidden_size=64, num_heads=8, head_dim=16, state_size=16,
                  expand=2, conv_kernel=4, chunk_size=64, layer_idx=0).to(DEV, DT).eval()


def make_m3():
    return Mamba3(hidden_size=64, state_size=16, expand=2, head_dim=16,
                  chunk_size=64, layer_idx=0).to(DEV, DT).eval()


def fwd(layer, xx, cache=None):
    with torch.no_grad():
        out, _, past = layer(xx, past_key_values=cache, use_cache=cache is not None)
    return out, past


def timeit(label, fn, iters, warmup=3):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1000.0
    print(f"{label}: {ms:.3f} ms")
    return ms


def bench_layer(layer, tag, T, decode_iters):
    x = torch.randn(args.batch, T + 1, 64, device=DEV, dtype=DT)
    xp = x[:, :T]
    # warmup/compile
    fwd(layer, xp, Cache())
    torch.cuda.synchronize()
    pref_ms = timeit(f"{tag} prefill T={T} B={args.batch}", lambda: fwd(layer, xp, Cache())[0], iters=5)
    # decode: prefill once, then advance cache token by token
    past = Cache()
    fwd(layer, xp, past)
    tok = x[:, T:T + 1]
    with torch.no_grad():
        for _ in range(3):
            layer(tok, past_key_values=past, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(decode_iters):
            layer(tok, past_key_values=past, use_cache=True)
    torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t0) / decode_iters * 1000.0
    print(f"{tag} decode: {dec_ms:.4f} ms/token ({1000/dec_ms:.1f} tok/s)")
    return {"prefill_ms": round(pref_ms, 4), "prefill_tok_s": round(T / pref_ms * 1000, 1),
            "decode_ms": round(dec_ms, 4), "decode_tok_s": round(1000 / dec_ms, 1)}


def main():
    mode = "fast(shim)" if args.shim else "naive(FLA fallback)"
    print(f"MODE={mode} m2_fast={m2_fast} m3_fast={m3_fast} torch={torch.__version__}")
    results = {}
    Ts = [int(t) for t in args.Ts.split(",") if t]
    for T in Ts:
        row = {}
        try:
            layer2 = make_m2()
            row["mamba2"] = bench_layer(layer2, "mamba2", T, args.decode_iters)
        except Exception as e:
            print(f"mamba2 T={T} FAIL: {type(e).__name__}: {e}")
            row["mamba2"] = {"error": f"{type(e).__name__}: {e}"}
        try:
            layer3 = make_m3()
            row["mamba3"] = bench_layer(layer3, "mamba3", T, args.decode_iters)
        except Exception as e:
            print(f"mamba3 T={T} FAIL: {type(e).__name__}: {e}")
            row["mamba3"] = {"error": f"{type(e).__name__}: {e}"}
        results[T] = row
    out = os.path.join(ROOT, "bench", "results", f"mamba_{'fast' if args.shim else 'naive'}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "batch": args.batch, "torch": torch.__version__, "results": results},
                  f, indent=2)
    print("WROTE", out)
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    print("END")
