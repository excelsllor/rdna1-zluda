#!/usr/bin/env python3
"""Forward-pass validation: compute a PPL with the fp32 reference model of
calib.py and compare it with llama-perplexity on the same tokens.

If the reference forward (norms, RoPE, GQA, GELU, weight convention) is right,
the two numbers must agree to a few percent on a whole 512-token window.  This
is the check that the Hessians are built on a faithful model, not on a plausible
looking one.

Note llama-perplexity scores tokens [n_ctx/2, n_ctx-1] of the first window
(`first = n_ctx/2`), so compare `PPL(second half)`.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gguf_io import GGUF                       # noqa: E402
from q4k import dequant_q80                    # noqa: E402
import calib as C                              # noqa: E402
from flip_refine_q4k import tokenize           # noqa: E402


def logits(model, x, vocab_chunk=16384):
    """x: (T, ne) hidden state -> (T, n_vocab) logits (tied embedding)."""
    g = model.g
    t = g.by_name["token_embd.weight"]
    gn = model.dequant("output_norm.weight")
    h = C.rmsnorm(x, gn, model.eps)
    n_vocab = t.ne1
    out = torch.empty(h.shape[0], n_vocab, dtype=torch.float32)
    row_bytes = t.nbytes // n_vocab
    with open(g.path, "rb") as f:
        for v0 in range(0, n_vocab, vocab_chunk):
            v1 = min(v0 + vocab_chunk, n_vocab)
            f.seek(t.abs_offset + v0 * row_bytes)
            buf = np.frombuffer(f.read((v1 - v0) * row_bytes), dtype=np.uint8)
            W = torch.from_numpy(dequant_q80(buf, v1 - v0, t.ne0))
            out[:, v0:v1] = h @ W.t()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--ids-cache", default=None)
    ap.add_argument("--tokenize-exe",
                    default=r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-tokenize.exe")
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 8)
    g = GGUF(args.gguf)
    m = C.RefModel(g, verbose=True)
    ids = tokenize(args.gguf, args.text, args.tokenize_exe, args.ids_cache)
    L = min(args.seq_len, len(ids))
    ids = ids[:L]
    x = m.run(ids.reshape(1, L), C.Hess(mode="diag"))
    lg = logits(m, x)
    lp = torch.log_softmax(lg, dim=-1)
    tgt = torch.from_numpy(ids[1:].astype(np.int64))
    nll_all = -lp[:-1].gather(1, tgt[:, None]).mean().item()
    first = L // 2
    nll_half = -lp[first:-1].gather(1, tgt[first:, None]).mean().item()
    print(f"[ppl] tokens={L}  PPL(all)={math.exp(nll_all):.4f}  "
          f"PPL(second half)={math.exp(nll_half):.4f}")


if __name__ == "__main__":
    main()
