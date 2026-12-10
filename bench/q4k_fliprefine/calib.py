#!/usr/bin/env python3
"""Gemma-1 reference forward (torch CPU, fp32) + per-linear input Hessians.

The forward is a transcription of `src/models/gemma.cpp` (llama.cpp, Gemma 1):

    x = emb[tok] * sqrt(n_embd)
    per layer:
        a  = rmsnorm(x, attn_norm)
        q  = a Wq^T, k = a Wk^T, v = a Wv^T          (8 q heads, 1 kv head, d=256)
        q,k = rope(theta=10000, HF rotate_half); q *= 1/sqrt(256)
        o  = softmax(q k^T causal) v ; x += o Wo^T
        b  = rmsnorm(x, ffn_norm)
        g  = gelu_tanh(b Wg^T) * (b Wu^T) ; x += g Wd^T
    (the final norm / lm_head are not needed -- no logits are computed)

Weights come from a high-precision reference GGUF (Q8_0), i.e. this is the
"unquantised forward" the paper's fixed-H refinement assumes.  For each linear
we accumulate H = sum_t x_t x_t^T over the calibration tokens, in one of three
representations:

    diag  : d[j] = sum_t x_tj^2                      (K,)
    full  : H        (K, K)                          only for K <= full_max
    block : H_b      (K/B, B, B)                     B = 256 (Q4_K super-block)
"""
import math
import numpy as np
import torch

from q4k import dequant_q80, dequant_f16

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))


def rope(x, pos, theta=10000.0, mode="inter"):
    """x: (T, H, D), D even.  mode='inter': ggml_rope NORM (pairs 2i,2i+1).
    mode='half': HF rotate_half (pairs i, i+D/2)."""
    T, H, D = x.shape
    inv = theta ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)
    ang = pos[:, None].float() * inv[None, :]
    cos = torch.cos(ang)[:, None, :]
    sin = torch.sin(ang)[:, None, :]
    if mode == "half":
        x1 = x[:, :, :D // 2]
        x2 = x[:, :, D // 2:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    x1 = x[:, :, 0::2]
    x2 = x[:, :, 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.stack((o1, o2), dim=-1).reshape(T, H, D)


def hacc(arr, x, kind, B=256):
    """arr += x^T x in the representation `kind` (in place)."""
    if kind == "diag":
        arr += (x * x).sum(0).numpy()
    elif kind == "full":
        arr += (x.t() @ x).numpy()
    else:
        xb = x.reshape(x.shape[0], x.shape[1] // B, B).permute(1, 0, 2)
        arr += torch.bmm(xb.transpose(1, 2), xb).numpy()


class Hess(dict):
    """mode + block size + per-K representation choice; also the container."""

    def __init__(self, mode="full", block=256, full_max=4096):
        super().__init__()
        self.mode = mode
        self.block = block
        self.full_max = full_max

    def kind(self, k):
        if self.mode == "diag":
            return "diag"
        if self.mode == "full" and k <= self.full_max:
            return "full"
        return "block"

    def make(self, k):
        kind = self.kind(k)
        if kind == "diag":
            return np.zeros(k, dtype=np.float32)
        if kind == "full":
            return np.zeros((k, k), dtype=np.float32)
        assert k % self.block == 0, (k, self.block)
        return np.zeros((k // self.block, self.block, self.block), dtype=np.float32)

    def nbytes(self, k):
        return self.make(k).nbytes


class RefModel:
    def __init__(self, gguf, verbose=True):
        self.g = gguf
        hp = gguf.hparams()
        self.hp = hp
        self.n_embd = hp["n_embd"]
        self.n_layer = hp["n_layer"]
        self.n_head = hp["n_head"]
        self.n_head_kv = hp["n_head_kv"] or 1
        self.head_dim = hp["head_dim"] or (self.n_embd // self.n_head)
        self.n_ff = hp["n_ff"]
        self.eps = hp["eps"]
        self.theta = hp.get("rope_theta") or 10000.0
        self.rope_mode = "half"
        self.verbose = verbose

    def dequant(self, name):
        t = self.g.by_name[name]
        raw = self.g.read_tensor(name)
        if t.type == 8:
            arr = dequant_q80(raw, t.ne1, t.ne0)
        elif t.type == 12:
            from q4k import Q4K
            arr = Q4K(raw, t.ne1, t.ne0).dequant()
        elif t.type == 1:
            arr = dequant_f16(raw, t.ne1, t.ne0)
        elif t.type == 0:
            arr = np.frombuffer(raw, dtype=np.float32, count=t.ne1 * t.ne0).reshape(t.ne1, t.ne0)
        else:
            raise ValueError(f"{name}: cannot dequantise type {t.type_name}")
        return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))

    def embeddings(self, ids):
        """Gather + dequantise only the rows we need."""
        from q4k import Q4K
        t = self.g.by_name["token_embd.weight"]
        assert t.ne0 == self.n_embd, (t.type, t.dims)
        row_bytes = t.nbytes // t.ne1
        uniq, inv = np.unique(ids, return_inverse=True)
        out = np.empty((len(uniq), self.n_embd), dtype=np.float32)
        with open(self.g.path, "rb") as f:
            for i, tid in enumerate(uniq):
                f.seek(t.abs_offset + int(tid) * row_bytes)
                buf = f.read(row_bytes)
                if t.type == 8:
                    out[i] = dequant_q80(buf, 1, self.n_embd)[0]
                elif t.type == 12:
                    out[i] = Q4K(buf, 1, self.n_embd).dequant()[0]
                elif t.type == 1:
                    out[i] = np.frombuffer(buf, dtype=np.float16)[:self.n_embd]
                else:
                    raise ValueError(f"embedding type {t.type_name} unsupported")
        return torch.from_numpy(out)[torch.from_numpy(inv.astype(np.int64))].reshape(*ids.shape, self.n_embd)

    def run(self, ids, hess, layer_range=None):
        """ids: (n_seq, L) int64; fills `hess` with blk.<il>.<name> arrays."""
        n_seq, L = ids.shape
        ne = self.n_embd
        x = (self.embeddings(ids) * math.sqrt(ne)).reshape(n_seq * L, ne)
        l0, l1 = layer_range if layer_range else (0, self.n_layer)
        pos = torch.arange(L, dtype=torch.float32)
        mask = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)

        for il in range(l0, l1):
            p = f"blk.{il}."
            Wq = self.dequant(p + "attn_q.weight")
            Wk = self.dequant(p + "attn_k.weight")
            Wv = self.dequant(p + "attn_v.weight")
            Wo = self.dequant(p + "attn_output.weight")
            Wg = self.dequant(p + "ffn_gate.weight")
            Wu = self.dequant(p + "ffn_up.weight")
            Wd = self.dequant(p + "ffn_down.weight")
            n_attn = self.dequant(p + "attn_norm.weight")
            n_ffn = self.dequant(p + "ffn_norm.weight")

            H = {"attn": hess.make(Wq.shape[1]),
                 "attn_out": hess.make(Wo.shape[1]),
                 "ffn": hess.make(Wg.shape[1]),
                 "ffn_down": hess.make(Wd.shape[1])}
            kinds = {"attn": hess.kind(Wq.shape[1]), "attn_out": hess.kind(Wo.shape[1]),
                     "ffn": hess.kind(Wg.shape[1]), "ffn_down": hess.kind(Wd.shape[1])}

            xs = x.reshape(n_seq, L, ne)
            out = torch.empty_like(xs)
            for s in range(n_seq):
                xi = xs[s]
                a = rmsnorm(xi, n_attn, self.eps)
                hacc(H["attn"], a, kinds["attn"], hess.block)
                q = (a @ Wq.t()).reshape(L, self.n_head, self.head_dim)
                k = (a @ Wk.t()).reshape(L, self.n_head_kv, self.head_dim)
                v = (a @ Wv.t()).reshape(L, self.n_head_kv, self.head_dim)
                q = rope(q, pos, self.theta, self.rope_mode) / math.sqrt(self.head_dim)
                k = rope(k, pos, self.theta, self.rope_mode)
                kk = k[:, 0].t()
                vv = v[:, 0]
                att = torch.einsum("thd,ds->hts", q, kk) + mask
                att = att.softmax(-1)
                ao = torch.einsum("hts,se->the", att, vv).reshape(L, ne)
                hacc(H["attn_out"], ao, kinds["attn_out"], hess.block)
                xi = xi + ao @ Wo.t()

                b = rmsnorm(xi, n_ffn, self.eps)
                hacc(H["ffn"], b, kinds["ffn"], hess.block)
                f = gelu_tanh(b @ Wg.t()) * (b @ Wu.t())
                hacc(H["ffn_down"], f, kinds["ffn_down"], hess.block)
                xi = xi + f @ Wd.t()
                out[s] = xi
                del a, q, k, v, att, ao, b, f
            x = out.reshape(n_seq * L, ne)
            for nm, arr in H.items():
                hess[f"blk.{il}.{nm}"] = arr
            if self.verbose:
                mb = sum(a.nbytes for a in H.values()) / 1e6
                print(f"  [calib] layer {il:2d}: H ({', '.join(kinds.values())}) {mb:.1f} MB", flush=True)
            del Wq, Wk, Wv, Wo, Wg, Wu, Wd, n_attn, n_ffn, xs, out, H
        return x


