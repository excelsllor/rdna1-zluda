"""Bisect where CUDA-graph capture crashes for the gdn2 training step.

Run one part per process (a capture crash takes the whole process down):

  python bench/gdn2_graph_parts.py --part gates
  python bench/gdn2_graph_parts.py --part chunk
  python bench/gdn2_graph_parts.py --part fwd
  python bench/gdn2_graph_parts.py --part bwd

Parts:
  gates : gates GEMM (3 F.linear via cat) + activations (softplus/sigmoid chains)
  chunk : fla chunk_gdn2 forward only (static prebuilt inputs, no_grad)
  fwd   : full Gdn2FlaAttn.forward under no_grad
  bwd   : forward+backward training step

Exit code 0 and "PART ... OK" means capture + replay succeeded; a crash prints
"C0000005" style codes in the launcher log.
"""

import argparse
import os
import sys
import torch

sys.path.insert(0, r"F:\ai project\scripts")

LAYER_D, LAYER_H = 168, 3
HEAD_DIM = LAYER_D // LAYER_H


def build(mode="0"):
    os.environ["GDN2_FUSED"] = mode
    from attn_impls import make_attn

    torch.manual_seed(0)
    return make_attn("gdn2", LAYER_D, LAYER_H).to("cuda").train()


def inputs(batch=2, seq=256):
    torch.manual_seed(0)
    q = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    k = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    v = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    return q, k, v


def capture(fn, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    ok = True
    if torch.is_tensor(out):
        ok = bool(torch.isfinite(out).all())
    print(f"captured+replayed, finite={ok}", flush=True)
    return g, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["gates", "chunk", "fwd", "bwd"])
    ap.add_argument("--mode", default="0")
    args = ap.parse_args()
    part = args.part
    q, k, v = inputs()
    print(f"part={part} mode={args.mode} torch={torch.__version__}", flush=True)

    if part == "gates":
        m = build(args.mode)
        B, S = q.shape[0], q.shape[1]

        def fn():
            with torch.autocast("cuda", dtype=torch.float16):
                ga, ba, wa = m._gates_raw(q, B, S)
                return m._gates_act(ga, ba, wa, B, S, LAYER_H, HEAD_DIM)[0]

        capture(fn)

    elif part == "chunk":
        from fla.ops.gdn2 import chunk_gdn2

        m = build(args.mode)
        B, S = q.shape[0], q.shape[1]
        with torch.autocast("cuda", dtype=torch.float16):
            ga, ba, wa = m._gates_raw(q, B, S)
            g, b, w = m._gates_act(ga, ba, wa, B, S, LAYER_H, HEAD_DIM)
        qn, kn, vn = q.half(), k.half(), v.half()
        scale = m.scale

        def fn():
            with torch.no_grad():
                o, _ = chunk_gdn2(q=qn, k=kn, v=vn, g=g, b=b, w=w, scale=scale,
                                  use_qk_l2norm_in_kernel=True, disable_recompute=True)
            return o

        capture(fn)

    elif part == "fwd":
        m = build(args.mode)

        def fn():
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.float16):
                    return m(q, k, v)

        capture(fn)

    else:  # bwd
        m = build(args.mode)

        def fn():
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(q, k, v)
            loss = out.float().pow(2).mean()
            loss.backward()
            return out

        capture(fn, warmup=2)

    print(f"PART {part} OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
