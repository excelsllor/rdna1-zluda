# -*- coding: utf-8 -*-
"""Kernels and CPU references for the ZLUDA differential oracle.

Every case is a pair:

  gpu(world)  -> torch tensors, computed by a Triton kernel which ZLUDA turns
                 into AMDGPU code through *its own* PTX path (Triton emits PTX,
                 ZLUDA compiles and runs it on the card);
  ref(world)  -> numpy array, computed straight from the operation's spec.

The Q4_K references come from `bench/q4kt_accept/q4kt_ref.py` (the decoder that
already backs 110 acceptance checks), the Triton side is written independently
from the Q4_K block layout, so a shared bug is unlikely.

Layout of the Q4_K payload used here is the shipped row-major one:
  block = 144 B: half d, half dmin, 12 B packed scales, 128 B qs (4 chunks x 32).
"""
import numpy as np
import torch
import triton
import triton.language as tl

BLK = 144
QK_K = 256
META = 16


# ---------------------------------------------------------------------------
# device kernels
# ---------------------------------------------------------------------------
@triton.jit
def _decode_lane(blk_ptr, base, k, pos, c, s):
    """One 256-value k-block -> fp32 weights for the 256 lanes of `k`."""
    byte = tl.load(blk_ptr + base + 16 + c * 32 + (pos & 31)).to(tl.int32)
    nib = tl.where(pos < 32, byte & 0xF, byte >> 4)
    # 12 packed scale/min bytes: q[0..3] = sc[0..3] | mn[0..3]<<6 style packing
    qs = tl.load(blk_ptr + base + 4 + s).to(tl.int32)          # q[s]
    q4 = tl.load(blk_ptr + base + 8 + s).to(tl.int32)          # q[s+4]
    qi = tl.load(blk_ptr + base + 4 + tl.maximum(s - 4, 0)).to(tl.int32)
    sc = tl.where(s < 4, qs & 0x3F, (q4 & 0x0F) | ((qi >> 6) << 4))
    mn = tl.where(s < 4, q4 & 0x3F, (q4 >> 4) | ((qs >> 6) << 4))
    p16 = blk_ptr.to(tl.pointer_type(tl.uint16))
    d = tl.load(p16 + (base >> 1)).to(tl.float16, bitcast=True).to(tl.float32)
    dmin = tl.load(p16 + (base >> 1) + 1).to(tl.float16, bitcast=True).to(tl.float32)
    return d * sc.to(tl.float32) * nib.to(tl.float32) - dmin * mn.to(tl.float32)


@triton.jit
def k_dequant(blk_ptr, out_ptr, nkb, nrows):
    pid = tl.program_id(0)
    row = pid // nkb
    kb = pid % nkb
    k = tl.arange(0, 256)
    pos = k % 64
    c = k // 64
    s = k // 32
    w = _decode_lane(blk_ptr, (row * nkb + kb) * 144, k, pos, c, s)
    tl.store(out_ptr + (row * nkb + kb) * 256 + k, w)


@triton.jit
def k_get_rows(blk_ptr, idx_ptr, out_ptr, nkb, nsel):
    pid = tl.program_id(0)
    i = pid // nkb
    kb = pid % nkb
    row = tl.load(idx_ptr + i).to(tl.int64)
    k = tl.arange(0, 256)
    w = _decode_lane(blk_ptr, (row * nkb + kb) * 144, k, k % 64, k // 64, k // 32)
    tl.store(out_ptr + (i * nkb + kb) * 256 + k, w)


@triton.jit
def k_dot(blk_ptr, x_ptr, y_ptr, nkb, K: tl.constexpr):
    row = tl.program_id(0)
    t = tl.program_id(1)
    k = tl.arange(0, 256)
    pos = k % 64
    c = k // 64
    s = k // 32
    acc = 0.0
    for kb in range(0, nkb):
        w = _decode_lane(blk_ptr, (row * nkb + kb) * 144, k, pos, c, s)
        xv = tl.load(x_ptr + t * K + kb * 256 + k)
        acc += tl.sum(w * xv, axis=0)
    tl.store(y_ptr + t * tl.num_programs(0) + row, acc)


@triton.jit
def k_softmax(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(x_ptr + row * n + i, mask=m, other=float("-inf"))
    mx = tl.max(v, axis=0)
    e = tl.exp(v - mx)
    s = tl.sum(tl.where(m, e, 0.0), axis=0)
    tl.store(y_ptr + row * n + i, e / s, mask=m)


# ---------------------------------------------------------------------------
# worlds: the input generators, including the edges the task asks for
# ---------------------------------------------------------------------------
def _q4k_world(rng, nrows, nkb, kind):
    # pylint: disable=import-outside-toplevel
    import q4kt_ref

    n, s, m, d, dm = None, None, None, None, None
    if kind == "zeros":
        n = np.zeros((nrows, nkb, QK_K), np.uint8)
        s = np.zeros((nrows, nkb, 8), np.int64)
        m = np.zeros((nrows, nkb, 8), np.int64)
        d = np.full((nrows, nkb), 2e-3)
        dm = np.full((nrows, nkb), 1e-3)
    elif kind == "range_edges":
        n = np.where(np.arange(QK_K) % 2 == 0, 0, 15).astype(np.uint8)
        n = np.broadcast_to(n, (nrows, nkb, QK_K)).copy()
        s = np.where(np.arange(8) % 2 == 0, 0, 63)
        s = np.broadcast_to(s, (nrows, nkb, 8)).copy()
        m = np.broadcast_to(np.where(np.arange(8) % 2 == 0, 63, 0), (nrows, nkb, 8)).copy()
        d = np.full((nrows, nkb), 5e-3)
        dm = np.full((nrows, nkb), 3e-3)
    raw, blocks, fields = q4kt_ref.make_q4k_bytes(rng, nrows, nkb, nib=n, sc=s, mn=m, d=d, dmin=dm)
    return raw, fields


def _x_world(rng, ncols, K, kind):
    if kind == "zeros":
        return np.zeros((ncols, K), np.float32)
    if kind == "range_edges":
        # +-1 alternating and a couple of large values still inside fp32 range
        x = np.tile(np.array([1.0, -1.0, 0.0, 2.0 ** -20, 2.0 ** 20], np.float32), K // 5 + 1)[:K]
        return np.tile(x, (ncols, 1))
    return rng.standard_normal((ncols, K)).astype(np.float32)


Q4K_SHAPE = (64, 4)          # nrows, nkb  -> K = 1024, payload 36 KB
XCOLS = (8, "m8")            # 8 tokens


def case_dequant(world):
    rng = np.random.default_rng(1234 + world)
    nrows, nkb = Q4K_SHAPE
    raw, fields = _q4k_world(rng, nrows, nkb, ["random", "zeros", "range_edges"][world % 3])
    blk = torch.tensor(np.frombuffer(raw, np.uint8).copy(), device="cuda")
    out = torch.empty(nrows * nkb * QK_K, device="cuda", dtype=torch.float32)
    k_dequant[(nrows * nkb,)](blk, out, nkb, nrows)
    return "dequant_q4k", out.cpu().numpy().reshape(nrows, nkb * QK_K), _ref_decode(raw, nrows, nkb)


def case_get_rows(world):
    rng = np.random.default_rng(2345 + world)
    nrows, nkb = Q4K_SHAPE
    raw, _ = _q4k_world(rng, nrows, nkb, ["random", "zeros", "range_edges"][world % 3])
    rows = np.array([0, 3, 5, 7, 11, 17, 31, 63], np.int32) if nrows >= 64 else \
        rng.choice(nrows, 8, replace=False).astype(np.int32)
    blk = torch.tensor(np.frombuffer(raw, np.uint8).copy(), device="cuda")
    idx = torch.tensor(rows, device="cuda", dtype=torch.int32)
    out = torch.empty(len(rows) * nkb * QK_K, device="cuda", dtype=torch.float32)
    k_get_rows[(len(rows) * nkb,)](blk, idx, out, nkb, len(rows))
    return "get_rows_q4k", out.cpu().numpy().reshape(len(rows), nkb * QK_K), _ref_decode(raw, nrows, nkb, rows)


def _dot_case(world, m):
    rng = np.random.default_rng(3456 + world + 7 * m)
    nrows, nkb = Q4K_SHAPE
    K = nkb * QK_K
    raw, _ = _q4k_world(rng, nrows, nkb, ["random", "zeros", "range_edges"][world % 3])
    x = _x_world(rng, m, K, ["random", "zeros", "range_edges"][world % 3])
    blk = torch.tensor(np.frombuffer(raw, np.uint8).copy(), device="cuda")
    xt = torch.tensor(x, device="cuda")
    y = torch.empty(m * nrows, device="cuda", dtype=torch.float32)
    k_dot[(nrows, m)](blk, xt, y, nkb, K=K)
    W = _ref_decode(raw, nrows, nkb)
    return f"dot_q4k_m{m}", y.cpu().numpy().reshape(m, nrows), x.astype(np.float64) @ W.T


def case_gemv(world):
    return _dot_case(world, 1)


def case_mmv(world):
    return _dot_case(world, 8)


def case_softmax(world):
    rng = np.random.default_rng(4567 + world)
    n, rows = 1000, 16                  # odd n on purpose
    kind = ["random", "zeros", "inf_mix", "nan", "magnitudes"][world % 5]
    if kind == "random":
        x = rng.standard_normal((rows, n)).astype(np.float32) * 3.0
    elif kind == "zeros":
        x = np.zeros((rows, n), np.float32)
    elif kind == "inf_mix":
        x = rng.standard_normal((rows, n)).astype(np.float32)
        x[:, 3] = np.inf
        x[:, 7] = -np.inf
        x[1, :] = -np.inf
        x[2, 0] = np.inf
    elif kind == "nan":
        x = rng.standard_normal((rows, n)).astype(np.float32)
        x[0, 5] = np.nan
        x[3, 0] = np.nan
    else:
        x = (rng.standard_normal((rows, n)) * 80.0).astype(np.float32)
        x[:, 0] = 1e38
        x[:, 1] = -1e38
        x[:, 2] = 1e-45
    xt = torch.tensor(x, device="cuda")
    y = torch.empty_like(xt)
    k_softmax[(rows,)](xt, y, n, BLOCK=triton.next_power_of_2(n))
    v = x.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        mx = v.max(axis=1, keepdims=True)
        e = np.exp(v - mx)
        ref = e / e.sum(axis=1, keepdims=True)
    return "softmax_edge", y.cpu().numpy(), ref


def _ref_decode(raw, nrows, nkb, rows=None):
    import q4kt_ref
    W, _ = q4kt_ref.decode_logical(raw, nrows, nkb, rows)
    return W


CASES = {
    "dequant": case_dequant,
    "get_rows": case_get_rows,
    "gemv": case_gemv,
    "mmv": case_mmv,
    "softmax": case_softmax,
}

WORLDS = {
    "dequant": 3,
    "get_rows": 3,
    "gemv": 3,
    "mmv": 3,
    "softmax": 5,
}

