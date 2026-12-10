#!/usr/bin/env python3
"""Independent evaluation of the refinement objective, without the ridge.

The tool optimises  E_f = sum_i r_i H_f r_i^T  with  H_f = H + lambda*mean(diag H)*I
(lambda = 1, the paper's default).  This script recomputes both the *unridged*
    E = sum_i r_i H r_i^T
and the ridged one from the files themselves, so the reported gain cannot be an
artefact of the regulariser.  r is measured against the high-precision target
GGUF, exactly as in the refinement.

  python eval_objective.py --base B.gguf --refined R.gguf --target T.gguf \
      --hess _hess_full.npz --stats stats_full.json --ridge 1.0
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from gguf_io import GGUF                                   # noqa: E402
from q4k import Q4K, dequant_q80, dequant_f16              # noqa: E402


def hkey(name):
    import re
    m = re.match(r"blk\.(\d+)\.(.*)\.weight$", name)
    if not m:
        return None
    il, short = m.group(1), m.group(2)
    nm = {"attn_q": "attn", "attn_k": "attn", "attn_v": "attn",
          "attn_output": "attn_out", "ffn_gate": "ffn", "ffn_up": "ffn",
          "ffn_down": "ffn_down"}.get(short)
    return f"blk.{il}.{nm}" if nm else None


def target_weights(g, name):
    t = g.by_name[name]
    raw = g.read_tensor(name)
    if t.type == 8:
        return dequant_q80(raw, t.ne1, t.ne0)
    if t.type == 1:
        return dequant_f16(raw, t.ne1, t.ne0)
    if t.type == 0:
        return np.frombuffer(raw, dtype=np.float32, count=t.ne1 * t.ne0).reshape(t.ne1, t.ne0)
    raise ValueError(f"{name}: type {t.type_name}")


def obj(r, H):
    """sum_i r_i H r_i^T for a dense H or a stack of square blocks."""
    if H.ndim == 2:
        return float((r @ H * r).sum())
    B = H.shape[1]
    rb = r.reshape(r.shape[0], -1, B)
    tot = 0.0
    for b in range(H.shape[0]):
        tot += float((rb[:, b, :] @ H[b] * rb[:, b, :]).sum())
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--refined", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--hess", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--ridge", type=float, default=1.0)
    args = ap.parse_args()

    b, r, t = GGUF(args.base), GGUF(args.refined), GGUF(args.target)
    z = np.load(args.hess, allow_pickle=False)
    stats = json.load(open(args.stats))["tensors"]

    rows = []
    tot0 = tot1 = tot0f = tot1f = 0.0
    for name in sorted(stats):
        H = z[hkey(name)]
        Wt = target_weights(t, name)
        q0 = Q4K(b.read_tensor(name), t.by_name[name].ne1, t.by_name[name].ne0)
        q1 = Q4K(r.read_tensor(name), t.by_name[name].ne1, t.by_name[name].ne0)
        r0 = Wt - q0.dequant()
        r1 = Wt - q1.dequant()
        e0, e1 = obj(r0, H), obj(r1, H)
        if H.ndim == 2:
            mu = float(np.diagonal(H).mean())
            Hf = H + np.float32(args.ridge * mu) * np.eye(H.shape[0], dtype=np.float32)
            f0, f1 = obj(r0, Hf), obj(r1, Hf)
        else:
            mu = float(np.diagonal(H, axis1=1, axis2=2).mean())
            Hf = H + np.float32(args.ridge * mu) * np.eye(H.shape[1], dtype=np.float32)[None]
            f0, f1 = obj(r0, Hf), obj(r1, Hf)
        tot0 += e0
        tot1 += e1
        tot0f += f0
        tot1f += f1
        rows.append(dict(name=name, obj0=e0, obj1=e1,
                         rel=1.0 - e1 / e0 if e0 else 0.0,
                         reff=1.0 - f1 / f0 if f0 else 0.0,
                         flips=stats[name]["flips"]))

    print(f"{'tensor':30s} {'E_before':>12s} {'E_after':>12s} {'unridged':>9s} {'ridged':>8s} {'flips':>7s}")
    for x in rows:
        print(f"{x['name']:30s} {x['obj0']:12.4e} {x['obj1']:12.4e} "
              f"{x['rel']*100:+8.3f}% {x['reff']*100:+7.3f}% {x['flips']:7d}")
    print(f"\nTOTAL unridged E: {tot0:.6e} -> {tot1:.6e}  ({(1-tot1/tot0)*100:+.4f}%)")
    print(f"TOTAL ridged   E: {tot0f:.6e} -> {tot1f:.6e}  ({(1-tot1f/tot0f)*100:+.4f}%)")
    json.dump(rows, open(args.stats.replace(".json", "_obj.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

