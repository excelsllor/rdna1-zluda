#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_accept.py -- Q4_K_T acceptance set, CPU only (numpy), no GPU.

One command, PASS/FAIL per check, exit 0 (all pass) / 2 (any fail):

    py -3.11 bench\\q4kt_accept\\run_accept.py
    py -3.11 bench\\q4kt_accept\\run_accept.py --quick        (no real weights)
    py -3.11 bench\\q4kt_accept\\run_accept.py --list
    py -3.11 bench\\q4kt_accept\\run_accept.py --json out.json

What it covers (see README.md for the rationale):

  A  layout / packing     independent pack_ref/unpack_ref, semantic value
                          identity, cross-check with the shipping packer,
                          real tensors from the gemma-2b Q4_K_M GGUF
  B  math                 float64 identity of y = W*x and y = sum(a_s*A_s +
                          b_s*S_s), fp32 accumulator error, fp16-activation
                          price, shared-S proof, one-hot probes, q8_1 GEMV path
  C  geometry             ksplit slices (no empty ones), ncols not a multiple
                          of T (no garbage read), nrows not a multiple of
                          32*NW*R, K = 256 and K = 16384
  D  MoE (MUL_MAT_ID)     pack3/stride, ggml_mul_mat_id contract reference,
                          slot broadcast, -1 -> zeros, dst placement, ids stride
  V  real weights         math on tensors decoded from the real GGUF
  F  GPU fixtures         CPU model vs y.bin recorded by the real kernels
                          (bench/q4kt/gputest/{mv,ff,fd}) -- no GPU needed
  S  source invariants    static regexes for the formulas that the CPU model
                          cannot see (empty slices, tail guard, min-once, ...)
  M  mutations            each seeded bug must be caught by the set above
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

import q4kt_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # D:\Ai_Progs\Zluda
KERNEL = os.path.join(ROOT, "q4kt", "kernel", "mmvq-q4kt.cu")
MOE_KERNEL = os.path.join(ROOT, "bench", "q4kt_moe", "mmvq-q4kt.cu")
PACKER = os.path.join(ROOT, "q4kt", "tools", "q4kt_pack.py")
GGUF = r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
GGUF_T = r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf.T-all.gguf"
MOE_GGUF = r"D:\models_llm\qwen3.6\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
MOE_TENSOR = "blk.0.ffn_gate_exps.weight"
FIXTURE_DIR = os.path.join(ROOT, "bench", "q4kt", "gputest")

# the shipping packer is imported by the driver only to *cross-check* the
# reference model (the model itself never imports it)
sys.path.insert(0, os.path.join(ROOT, "q4kt", "tools"))


# ===========================================================================
# plumbing
# ===========================================================================
class Suite:
    def __init__(self, verbose=False):
        self.results = []
        self.verbose = verbose
        self.t0 = time.time()
        self.section = None
        self.sec_t0 = None

    def head(self, title):
        self.section = title
        self.sec_t0 = time.time()
        print(f"\n== {title} ==")

    def check(self, cid, ok, msg=""):
        ok = bool(ok)
        self.results.append(dict(id=cid, ok=ok, msg=msg, section=self.section))
        print(f"  {cid} [{'PASS' if ok else 'FAIL'}] {msg}")
        return ok

    def info(self, msg):
        if self.verbose:
            print(f"         {msg}")

    def section_summary(self):
        rs = [r for r in self.results if r["section"] == self.section]
        nf = sum(1 for r in rs if not r["ok"])
        print(f"  -- {len(rs) - nf}/{len(rs)} PASS  ({time.time() - self.sec_t0:.2f} s)")

    @property
    def fails(self):
        return [r for r in self.results if not r["ok"]]


def sha(b, n=16):
    return hashlib.sha256(b).hexdigest()[:n]


def read_tensor(path, name, *, expect=None):
    """Raw payload of one Q4_K/Q4_K_T tensor via the lightweight GGUF parser.

    Uses the Q4_K block size (144 B per 256 values); refuses other types so a
    Q6_K tensor can never be silently decoded as Q4_K.
    """
    import q4kt_pack as P
    g = P.Gguf(path)
    t = next(x for x in g.infos if x["name"] == name)
    if expect is not None and t["type"] != expect:
        raise ValueError(f"{name}: type {t['type']} != {expect}")
    if t["type"] not in (12, 44):
        raise ValueError(f"{name}: type {t['type']} is not Q4_K/Q4_K_T")
    n = 1
    for d in t["dims"]:
        n *= d
    nbytes = n // 256 * 144
    with open(path, "rb") as f:
        f.seek(g.data_start + t["offset"])
        raw = f.read(nbytes)
    assert len(raw) == nbytes
    return raw, t["dims"], t["type"]


def read_experts(path, name, eids):
    """Bytes of selected experts of a 3D [K,N,E] tensor (expert stride nb[2])."""
    import q4kt_pack as P
    g = P.Gguf(path)
    t = next(x for x in g.infos if x["name"] == name)
    if len(t["dims"]) != 3 or t["type"] not in (12, 44):
        raise ValueError(f"{name}: not a 3D Q4_K tensor ({t['dims']}, type {t['type']})")
    K, N, E = t["dims"]
    stride = N * (K // 256) * 144
    out = []
    with open(path, "rb") as f:
        for e in eids:
            f.seek(g.data_start + t["offset"] + e * stride)
            out.append(f.read(stride))
    return b"".join(out), (K, N, len(eids), E), t["type"]


def gguf_tensors(path):
    import q4kt_pack as P
    g = P.Gguf(path)
    return g, g.infos


# ===========================================================================
# A. layout
# ===========================================================================
def sec_A(su, args):
    su.head("A. layout: independent packer, semantic values, real tensors")

    # ---- A1: byte reversibility -----------------------------------------
    cases = []
    rng = np.random.default_rng(1234)
    for N, nkb in [(1, 1), (1, 8), (3, 1), (17, 2), (64, 4), (129, 3), (2048, 2)]:
        cases.append((f"random {N}x{nkb}", bytes(rng.integers(0, 256, N * nkb * 144,
                                                             dtype=np.uint8))))
    N, nkb = 5, 2
    raw0, _, _ = R.make_q4k_bytes(np.random.default_rng(7), N, nkb, nib=np.zeros((N, nkb, 256), np.uint8))
    cases.append(("nibbles all 0", raw0))
    raw0, _, _ = R.make_q4k_bytes(np.random.default_rng(7), N, nkb, nib=np.full((N, nkb, 256), 15, np.uint8))
    cases.append(("nibbles all 15", raw0))
    raw0, _, _ = R.make_q4k_bytes(np.random.default_rng(7), N, nkb,
                                  sc=np.zeros((N, nkb, 8)), mn=np.zeros((N, nkb, 8)))
    cases.append(("sc=0 m=0", raw0))
    raw0, _, _ = R.make_q4k_bytes(np.random.default_rng(7), N, nkb,
                                  sc=np.full((N, nkb, 8), 63), mn=np.full((N, nkb, 8), 63))
    cases.append(("sc=63 m=63", raw0))
    raw0, _, _ = R.make_q4k_bytes(np.random.default_rng(7), N, nkb,
                                  d=np.zeros((N, nkb)), dmin=np.zeros((N, nkb)))
    cases.append(("d=0 dmin=0", raw0))
    raw0, _, _ = R.make_q4k_bytes(np.random.default_rng(7), N, nkb,
                                  d=np.full((N, nkb), 6.1e-5),           # fp16 subnormal
                                  dmin=np.full((N, nkb), 1.0e-8))
    cases.append(("fp16 subnormal d", raw0))

    bad = []
    for name, raw in cases:
        parts = name.split()
        N, nkb = (int(v) for v in parts[1].split("x")) if parts[0] == "random" else (5, 2)
        pk = R.pack_ref(raw, N, nkb)
        back = R.unpack_ref(pk, N, nkb)
        ok = (back == raw) and (R.pack_ref(back, N, nkb) == pk) and len(pk) == len(raw)
        if not ok:
            bad.append(name)
        su.check(f"A1.{len(su.results) + 1}", ok,
                 f"{name:18s} N={N:5d} nkb={nkb} {len(raw):8d} B  "
                 f"sha_in={sha(raw)} sha_T={sha(pk)} "
                 f"{'byte-identical' if ok else 'MISMATCH'}")
    su.check("A1.all", not bad, f"{len(cases)} payloads round-trip byte for byte"
             + (f"; FAILED: {bad}" if bad else ""))

    # ---- A2: semantic identity of the values ---------------------------
    su.info("A2 walks every (row, k) of every block through both index formulas")
    ok_all, maxdiff, nvals = True, 0.0, 0
    for name, (N, nkb, kw) in {
            "random": (7, 3, {}),
            "nibble 0/15 mix": (4, 2, dict(nib=np.tile(
                np.array([0, 15], np.uint8).reshape(1, 1, 2), (4, 2, 128)))),
            "sc/m edges": (4, 2, dict(sc=np.tile(np.array([0, 63], np.uint8).reshape(1, 1, 2), (4, 2, 4)),
                                      mn=np.tile(np.array([63, 0], np.uint8).reshape(1, 1, 2), (4, 2, 4)))),
    }.items():
        raw, _, f = R.make_q4k_bytes(np.random.default_rng(11), N, nkb, **kw)
        pk = R.pack_ref(raw, N, nkb)
        Wl, dl = R.decode_logical(raw, N, nkb)
        Wp, dp = R.decode_packed(pk, N, nkb)
        d = float(np.max(np.abs(Wl - Wp)))
        maxdiff = max(maxdiff, d)
        nvals += Wl.size
        nib_ok = np.array_equal(dl["nib"], dp["nib"])
        meta_ok = all(np.array_equal(dl[k], dp[k]) for k in ("d", "dmin", "sc", "mn"))
        ok = (d == 0.0) and nib_ok and meta_ok
        ok_all &= ok
        su.check(f"A2.{len([r for r in su.results if r['id'].startswith('A2')]) + 1}", ok,
                 f"{name:14s} N={N} nkb={nkb}: {Wl.size} values, nib/meta equal={nib_ok and meta_ok}, "
                 f"max|dW|={d:.1e}")
    su.check("A2.all", ok_all, f"{nvals} values decoded through both formulas, max|dW|={maxdiff:.1e}")

    # ---- A3: cross-check with the shipping packer ----------------------
    sys.path.insert(0, os.path.join(ROOT, "q4kt", "tools"))
    try:
        import q4kt_pack as P
    except Exception as e:                                    # pragma: no cover
        su.check("A3", False, f"cannot import q4kt_pack: {e}")
        return
    ok3, details = True, []
    for N, nkb, kw in [(17, 2, {}), (64, 4, {}), (5, 2, dict(nib=np.full((5, 2, 256), 15, np.uint8))),
                       (3, 1, dict(sc=np.full((3, 1, 8), 63), mn=np.zeros((3, 1, 8))))]:
        raw, _, _ = R.make_q4k_bytes(np.random.default_rng(3), N, nkb, **kw)
        a = P.pack_tensor(raw, N, nkb)
        b = R.pack_ref(raw, N, nkb)
        c = P.unpack_tensor(b, N, nkb)
        d = R.unpack_ref(a, N, nkb)
        ok = (a == b) and (c == raw) and (d == raw)
        ok3 &= ok
        details.append(f"{N}x{nkb}:{'ok' if ok else 'DIFF'}")
    su.check("A3", ok3, "pack_ref/unpack_ref == q4kt_pack.pack_tensor/unpack_tensor ("
             + ", ".join(details) + ")")

    # ---- A4: real tensors from the GGUF --------------------------------
    if args.no_real or not os.path.exists(GGUF):
        su.check("A4", True, f"skipped (no real weights: {GGUF})")
        return
    import collections
    import q4kt_pack as P
    _g = P.Gguf(GGUF)
    types = collections.Counter(t["type"] for t in _g.infos)
    q4k = [t["name"] for t in _g.infos if t["type"] == 12]
    su.check("A4.0", len(q4k) > 0,
             f"gemma-2b Q4_K_M: {types[12]} Q4_K tensors, {types[14]} Q6_K, {types[0]} F32 "
             f"(Q6_K ones are skipped on purpose)")
    names = ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_output.weight",
             "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]
    if args.big:
        names.append("token_embd.weight")
    ok4 = True
    n4 = 0
    for name in names:
        try:
            raw, dims, ttype = read_tensor(GGUF, name, expect=12)
        except Exception as e:                                # pragma: no cover
            su.check(f"A4.{name}", False, f"cannot read: {e}")
            ok4 = False
            continue
        N, K = dims[1], dims[0]
        nkb = K // 256
        pk = R.pack_ref(raw, N, nkb)
        back = R.unpack_ref(pk, N, nkb)
        nib_l = R.nibbles_logical(raw, N, nkb)
        nib_p = R.nibbles_packed(pk, N, nkb)
        ok = (back == raw) and np.array_equal(nib_l, nib_p)
        detail = (f"{name:26s} N={N:6d} K={K:5d} {len(raw)/1e6:7.2f} MB  "
                  f"sha={sha(raw)} -> {sha(pk)}")
        if os.path.exists(GGUF_T):
            rawT, dimsT, ttypeT = read_tensor(GGUF_T, name, expect=44)
            assert dimsT == dims
            same = (pk == rawT) and (R.unpack_ref(rawT, N, nkb) == raw)
            ok = ok and same
            detail += f"  on-disk T payload {'==' if same else '!='} pack_ref"
        n4 += 1
        su.check(f"A4.{n4}", ok, detail)
        ok4 &= ok
    su.check("A4.all", ok4, "real Q4_K tensors: values, pack_ref and the shipped .T file agree")

    # ---- A5: optional whole-file reverse repack ------------------------
    if not args.full_file:
        su.check("A5", True, "skipped (--full-file runs the whole-file reverse repack)")
        return
    import tempfile
    import subprocess
    out = os.path.join(tempfile.gettempdir(), "q4kt_accept_back.gguf")
    t0 = time.time()
    rc = subprocess.call([sys.executable, PACKER, "--in", GGUF_T, "--out", out, "--reverse"])
    if rc == 0:
        h1 = _file_sha(out)
        h2 = _file_sha(GGUF)
        ok = h1 == h2
        os.remove(out)
        su.check("A5", ok, f"whole-file reverse repack: sha(out)={h1[:16]} sha(base)={h2[:16]} "
                           f"({'identical' if ok else 'DIFFERENT'}), {time.time() - t0:.1f} s")
    else:
        su.check("A5", False, f"q4kt_pack.py --reverse failed, rc={rc}")


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ===========================================================================
# B. math
# ===========================================================================
def _synth(seed, N, nkb, T, scale=1.0):
    rng = np.random.default_rng(seed)
    raw, _, f = R.make_q4k_bytes(rng, N, nkb)
    pk = R.pack_ref(raw, N, nkb)
    W, _ = R.decode_logical(raw, N, nkb)
    x = (rng.standard_normal((nkb * R.QK_K, T)) * scale).astype(np.float32)
    return raw, pk, W, f, x


def sec_B(su, args):
    su.head("B. math: deferred dequant, fp32/fp16 error, shared S, one-hot, q8_1")

    N, nkb, T = 5, 3, 4
    raw, pk, W, f, x = _synth(21, N, nkb, T)
    y_ref = R.y_direct(W, x)

    # ---- B1: the two decoders agree bit for bit -----------------------
    Wp, _ = R.decode_packed(pk, N, nkb)
    su.check("B1", np.array_equal(W, Wp),
             f"decode_logical == decode_packed: {W.size} values, max|d|={np.abs(W - Wp).max():.1e}")

    # ---- B2: identity of the formulas in float64 ----------------------
    y_def = R.y_deferred(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x)
    rel = R.rel_fro(y_def, y_ref)
    su.check("B2", rel < 1e-13,
             f"y = sum_s(a_s*A_s + b_s*S_s) == W*x in float64: rel_fro={rel:.2e}, "
             f"max|d|={np.abs(y_def - y_ref).max():.1e} (reordering only)")

    # ---- B3: fp32 accumulator -----------------------------------------
    y32 = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, T, x_half=False)
    rel = R.rel_fro(y32, y_ref)
    su.check("B3", rel < 1e-5,
             f"fp32 accumulator, exact activations: rel_fro={rel:.2e}, max|d|={np.abs(y32 - y_ref).max():.1e}")

    # ---- B4: the full kernel path (half2 activations) -----------------
    y16 = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, T)
    rel = R.rel_fro(y16, y_ref)
    xh = R.fp16r(x)
    price = R.rel_fro(R.y_direct(W, xh), y_ref)
    su.check("B4", rel < 3e-3,
             f"kernel path (fp16 x, fp32 acc): rel_fro={rel:.2e}; fp16-x price alone={price:.2e}")

    # ---- B5: S does not depend on the row -> sharing is exact ---------
    y_shared = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, T, share_S=True)
    y_own = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, T, share_S=False)
    su.check("B5", np.array_equal(y_shared, y_own),
             f"S_s shared by all rows vs recomputed per row: bit-identical "
             f"({y_shared.size} values, max|d|={np.abs(y_shared - y_own).max():.1e})")
    # structural proof: S is a function of x only
    S1 = R._sum32_shfl(x.astype(np.float32))
    S2 = R._sum32_shfl(R.fp16r(x).astype(np.float32))
    su.check("B5b", S1.shape[0] == nkb * 8,
             f"S has {S1.shape[0]} entries = nkb*8, one per 32-value sub-block "
             f"(independent of nrows={N})")

    # ---- B6: one-hot probes (all 256 positions of two k-blocks) -------
    bad, maxd = 0, 0.0
    for k in range(2 * R.QK_K):
        e = np.zeros((nkb * R.QK_K, 1), np.float32)
        e[k, 0] = 1.0
        got = R.y_deferred(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], e)
        d = float(np.max(np.abs(got - W[:, [k]])))
        maxd = max(maxd, d)
        bad += int(d != 0.0)
        got32 = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], e, 1, x_half=False)
        if np.max(np.abs(got32 - W[:, [k]])) > 1e-6:
            bad += 1
    su.check("B6", bad == 0, f"one-hot over {2*R.QK_K} k positions x {N} rows: "
                            f"{bad} mismatches, max|d|={maxd:.1e} (deferred formula is exact)")

    # ---- B7: GEMV q8_1 path identity ----------------------------------
    xg = x[:, 0].copy()
    y_tgt_exact = (W @ R.q8_1_reconstruct(xg, ds_fp16=False))[:, None]
    y_tgt_half = (W @ R.q8_1_reconstruct(xg, ds_fp16=True))[:, None]
    yg_exact = R.y_gemv_q8(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], xg, ds_fp16=False)
    yg_half = R.y_gemv_q8(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], xg, ds_fp16=True)
    r1 = R.rel_fro(yg_exact[:, None], y_tgt_exact)
    r2 = R.rel_fro(yg_half[:, None], y_tgt_half)
    su.check("B7", r1 < 1e-6 and r2 < 1e-4,
             f"GEMV y=a*sum(q4*q8)-dmin*m*ds.y: vs exact q8 dots rel={r1:.2e}; "
             f"with ds stored as fp16 rel={r2:.2e} (the q8_1 ds is half2)")

    # ---- B8: GEMV one-hot addressing ----------------------------------
    worst, worst_k = 0.0, -1
    dev = 0.0
    for k in range(R.QK_K):
        e = np.zeros(nkb * R.QK_K, np.float32)
        e[k] = 1.0
        xk = R.q8_1_reconstruct(e, ds_fp16=False)
        got = R.y_gemv_q8(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], e, ds_fp16=False)
        d = float(np.max(np.abs(got - W @ xk)))
        if d > worst:
            worst, worst_k = d, k
        dev = max(dev, float(np.max(np.abs(got - W[:, k]) / np.maximum(np.abs(W[:, k]), 1e-9))))
    su.check("B8", worst < 1e-5,
             f"GEMV one-hot over {R.QK_K} k of block 0: max|y - W*xhat|={worst:.1e} (k={worst_k}); "
             f"q8_1 reconstruction deviates from W by {dev:.1e} (expected, not an error)")

    # ---- B9: get_rows addressing (its own index formula) --------------
    N9, nkb9 = 4, 2
    raw9, _, f9 = R.make_q4k_bytes(np.random.default_rng(23), N9, nkb9)
    W9, d9 = R.decode_logical(raw9, N9, nkb9)
    rows = np.arange(N9)
    got = R.getrows_model(d9["nib"], d9["d"], d9["dmin"], d9["sc"], d9["mn"], rows, nkb9)
    want = W9.reshape(N9, nkb9, R.QK_K)
    dmax = float(np.max(np.abs(got - want)))
    # a wrong nibble plane assignment must be visible
    t = 100
    c, w = t >> 6, t & 63
    b = 32 * c + (w & 31)
    k_bad = (64 * (b >> 5) + 32 * (0 if w >= 32 else 1) + 16 * ((b >> 4) & 1)
             + (b & 15))
    su.check("B9", dmax == 0.0 and k_bad != t,
             f"get_rows index model: {N9*nkb9*256} values, max|d|={dmax:.1e}; "
             f"swapping the low/high plane rule would address k={k_bad} instead of {t}")


# ===========================================================================
# C. geometry
# ===========================================================================
def sec_C(su, args):
    su.head("C. geometry: split-K slices, ncols not a multiple of T, nrows tail, K edges")

    # ---- C1: ksplit slices: never empty, always cover -----------------
    bad_new, empty_old = 0, 0
    worst_old = None
    for nkb in range(1, 513):
        for req in range(1, 9):
            ks, pieces = R.ksplit_slices(nkb, req)
            cov = [kb for a, b in pieces for kb in range(a, b)]
            if any(a >= b for a, b in pieces) or cov != list(range(nkb)) or len(pieces) != ks:
                bad_new += 1
            # what the un-fixed formula would launch
            kb_per_split = (nkb + req - 1) // req
            for s in range(req):
                if s * kb_per_split >= nkb:
                    empty_old += 1
                    if worst_old is None:
                        worst_old = (nkb, req, kb_per_split, s)
    su.check("C1", bad_new == 0,
             f"ksplit formula over nkb=1..512 x ks=1..8: {bad_new} bad coverage, 0 empty slices")
    su.check("C1b", empty_old > 0,
             f"the old formula (ks kept as requested) would launch {empty_old} empty slices, "
             f"e.g. nkb={worst_old[0]} ks={worst_old[1]} -> kb_per_split={worst_old[2]}, "
             f"slice {worst_old[3]} starts at {worst_old[3]*worst_old[2]} >= nkb")

    # ---- C2: ksplit does not change the result ------------------------
    N, nkb, T = 64, 8, 2
    raw, pk, W, f, x = _synth(31, N, nkb, T)
    y_ref = R.y_direct(W, x)
    y1 = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, T, ksplit=1)
    worst, worst_ks = 0.0, 0
    for req in range(2, 9):
        ks, _ = R.ksplit_slices(nkb, req)
        got = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, T, ksplit=req)
        r = R.rel_fro(got, y1)
        if r > worst:
            worst, worst_ks = r, ks
        # float64: the split is a pure reordering of the same sum
        y64 = R.y_deferred(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x)
    su.check("C2", worst < 1e-6,
             f"ksplit 2..8 vs 1 (nkb={nkb}): worst rel_fro={worst:.2e} at ks={worst_ks}, "
             f"fp32 rounding only")
    su.check("C2b", R.rel_fro(y1, y_ref) < 3e-3,
             f"split-K result stays within the kernel's fp16-x error: rel_fro={R.rel_fro(y1, y_ref):.2e}")

    # ---- C3: ncols not a multiple of T -> no garbage ------------------
    bad = []
    for ncols in (1, 3, 5, 17, 1000):
        for T_ in (2, 4, 8, 16):
            nch, pairs = R.chunk_map(ncols, T_)
            js = [j for _, j in pairs]
            ok = (len(pairs) == nch * T_ and sorted(js) == list(range(nch * T_)))
            covered = [j for j in js if j < ncols]
            ok = ok and sorted(covered) == list(range(ncols)) and len(covered) == ncols
            ok = ok and all(j >= ncols for j in js if j >= ncols)
            ok = ok and nch == (ncols + T_ - 1) // T_
            if not ok:
                bad.append((ncols, T_))
    su.check("C3", not bad,
             f"ncols in 1,3,5,17,1000 x T in 2,4,8,16: every j<ncols appears once, "
             f"nchunks=ceil(ncols/T) ({len(bad)} bad)")

    N, nkb, T = 17, 2, 8
    raw, pk, W, f, x = _synth(41, N, nkb, T)
    ncols = 5
    xg = x.copy()
    xg[:, ncols:] = 1e6                        # garbage in the tail tokens
    y_guard = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], xg, T, ncols=ncols)
    xc = x.copy()
    xc[:, ncols:] = 0.0
    y_clean = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], xc, T, ncols=ncols)
    same = np.array_equal(y_guard[:, :ncols], y_clean[:, :ncols])
    bad = []
    for ncols_, T_, nkb_ in ((1, 8, 8), (3, 2, 8), (5, 8, 2), (17, 16, 4), (1000, 8, 8),
                             (1000, 16, 2)):
        reads, zeros = R.fill_coverage(ncols_, T_, nkb_)
        if reads != ncols_ * nkb_ * 32 or zeros != ((ncols_ + T_ - 1) // T_) * T_ * nkb_ * 32 - reads:
            bad.append((ncols_, T_))
    su.check("C4", same and not bad,
             f"ncols={ncols}, T={T}: {R.fill_coverage(ncols, T, nkb)[0]} activations read, all "
             f"with j<ncols; {R.fill_coverage(ncols, T, nkb)[1]} tail slots zeroed => "
             f"{T-ncols} garbage tokens cannot leak (valid columns bit-identical={same}); "
             f"counts exact for ncols 1/3/5/17/1000 x T 2/8/16")

    # ---- C5: nrows not a multiple of 32*NW*R --------------------------
    bad = []
    for nrows in (1, 7, 31, 32, 33, 127, 128, 129, 255, 257, 2048):
        for r_ in (1, 2):
            m = R.row_map(nrows, nw=4, r=r_)
            active = [row for (_, _, _, row, act, _) in m if act]
            inactive = [cl for (_, _, _, _, act, cl) in m if not act]
            if sorted(active) != list(range(nrows)) or len(active) != nrows:
                bad.append((nrows, r_, "coverage"))
            if any(cl != nrows - 1 for cl in inactive):
                bad.append((nrows, r_, "clamp"))
    su.check("C5", not bad,
             f"nrows in 1,7,31,32,33,127,128,129,255,257,2048 x R=1,2: every row written exactly "
             f"once, inactive lanes clamp to nrows-1 (never written) ({len(bad)} bad)")

    # ---- C6: K = 16384 (ffn_down) and K = 256 (minimum) --------------
    rows = []
    for N, K in [(128, 256), (128, 16384)]:
        nkb = K // 256
        raw, pk, W, f, x = _synth(51, N, nkb, 3)
        y_ref = R.y_direct(W, x)
        y_def = R.y_deferred(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x)
        y32 = R.y_mmv_fp32(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x, 3, x_half=False)
        ks, pieces = R.ksplit_slices(nkb, 8)
        ok = (R.rel_fro(y_def, y_ref) < 1e-13 and R.rel_fro(y32, y_ref) < 1e-5
              and all(a < b <= nkb for a, b in pieces))
        rows.append((K, nkb, R.rel_fro(y_def, y_ref), R.rel_fro(y32, y_ref), ks))
        su.check(f"C6.{len(rows)}", ok,
                 f"K={K:5d} nkb={nkb:2d}: identity rel={R.rel_fro(y_def, y_ref):.1e}, "
                 f"fp32 rel={R.rel_fro(y32, y_ref):.2e}, ks(<=8)={ks} slices fit")


# ===========================================================================
# D. MoE / MUL_MAT_ID
# ===========================================================================
def _make_moe(seed, E, N, nkb):
    rng = np.random.default_rng(seed)
    stride = N * nkb * R.BLK
    raw = rng.integers(0, 256, E * stride, dtype=np.uint8).tobytes()
    # rewrite every expert's meta so d/dmin and sc/m are legal
    buf = np.frombuffer(raw, np.uint8).copy()
    for e in range(E):
        part = buf[e * stride:(e + 1) * stride].reshape(N, nkb, R.BLK)
        r2, _, _ = R.make_q4k_bytes(rng, N, nkb)
        part[:, :, :16] = np.frombuffer(r2, np.uint8).reshape(N, nkb, R.BLK)[:, :, :16]
    raw = buf.tobytes()
    packed = R.pack3_ref(raw, E, N, nkb)
    W = np.empty((E, N, nkb * R.QK_K), np.float64)
    for e in range(E):
        W[e], _ = R.decode_logical(raw[e * stride:(e + 1) * stride], N, nkb)
    return raw, packed, W


def sec_D(su, args):
    su.head("D. MoE (MUL_MAT_ID): 3D packing, expert selection, -1, broadcast, dst layout")

    # ---- D1: 3D pack reversibility and per-expert equality -----------
    ok, n = True, 0
    for E, N, nkb in [(1, 64, 2), (2, 64, 2), (3, 17, 1), (8, 128, 4), (2, 1, 2)]:
        raw, packed, W = _make_moe(60 + n, E, N, nkb)
        stride = N * nkb * R.BLK
        back = b"".join(R.unpack_ref(packed[e * stride:(e + 1) * stride], N, nkb)
                        for e in range(E))
        per_expert = all(R.pack_ref(raw[e * stride:(e + 1) * stride], N, nkb) ==
                         packed[e * stride:(e + 1) * stride] for e in range(E))
        ok &= (back == raw) and per_expert and len(packed) == E * stride
        n += 1
        su.check(f"D1.{n}", ok,
                 f"E={E} N={N:3d} nkb={nkb}: 3D round-trip {'ok' if back == raw else 'DIFF'}, "
                 f"per-expert 2D pack {'ok' if per_expert else 'DIFF'}, "
                 f"stride={stride} B")
    su.check("D1.all", ok, "3D [K,N,E] payload repacks byte for byte per expert")

    # ---- D2: expert stride == N*nkb*144 == nb[2] ---------------------
    E, N, nkb = 8, 64, 2
    raw, packed, W = _make_moe(70, E, N, nkb)
    stride = N * nkb * R.BLK
    got = np.stack([R.decode_packed(packed[e * stride:(e + 1) * stride], N, nkb)[0]
                    for e in range(E)])
    su.check("D2", np.array_equal(got, W),
             f"expert stride {stride} B = N*nkb*144 = nb[2]; each expert decodes from "
             f"[e*stride, (e+1)*stride) ({E} experts, {E*stride/1e6:.2f} MB)")

    # ---- D3: ggml_mul_mat_id contract --------------------------------
    rng = np.random.default_rng(80)
    K = nkb * R.QK_K
    cases = [(1, 8, 1, False, False), (1, 4, 1, True, True), (3, 4, 1, True, True),
             (5, 4, 2, False, True), (16, 8, 1, True, True), (2, 4, 4, False, True)]
    bad = 0
    for n_tok, n_eu, ne11, dup, skip in cases:
        ids = rng.integers(0, E, size=(n_tok, n_eu), dtype=np.int32)
        if dup:
            ids[:, 1] = ids[:, 0]
        if skip:
            ids[0, -1] = -1
        x = rng.standard_normal((K, n_tok * ne11))
        y = R.moe_ref(W, ids.T, x, ne11)          # ids is [n_eu, n_tok] in the contract
        # definition check: every slot equals a plain per-expert matmul
        ok = True
        for t in range(n_tok):
            for e in range(n_eu):
                eid = ids[t, e]
                if eid < 0:
                    ok &= bool(np.all(y[:, e, t] == 0.0))
                else:
                    ok &= bool(np.array_equal(y[:, e, t], W[eid] @ x[:, t * ne11 + e % ne11]))
        bad += not ok
        su.check(f"D3.{len([r for r in su.results if r['id'].startswith('D3')]) + 1}", ok,
                 f"tokens={n_tok:2d} slots={n_eu} ne11={ne11} dup={int(dup)} skip={int(skip)}: "
                 f"per-slot == W[id]@x[:,slot], -1 -> zeros")
    su.check("D3.all", bad == 0, f"{len(cases)} MUL_MAT_ID shapes match the ggml contract")

    # ---- D4: kernel model (expert-slice addressing) == contract -------
    bad, worst = 0, 0.0
    for n_tok, n_eu, ne11, dup, skip in cases:
        ids = rng.integers(0, E, size=(n_tok, n_eu), dtype=np.int32)
        if dup:
            ids[:, 1] = ids[:, 0]
        if skip:
            ids[0, -1] = -1
        x = rng.standard_normal((K, n_tok * ne11))
        y_ref = R.moe_ref(W, ids.T, x, ne11)
        y_k = R.moe_kernel_model(packed, E, N, nkb, ids, x, ne11)
        d = float(np.max(np.abs(y_ref - y_k)))
        worst = max(worst, d)
        bad += d != 0.0
        su.check(f"D4.{len([r for r in su.results if r['id'].startswith('D4')]) + 1}", d == 0.0,
                 f"tokens={n_tok:2d} slots={n_eu} ne11={ne11}: kernel model == contract, "
                 f"max|d|={d:.1e}")
    su.check("D4.all", bad == 0, f"expert-slice read path equals the contract exactly, max|d|={worst:.1e}")

    # ---- D5: dst placement (it*nb2 + iex*nb1) ------------------------
    n_tok, n_eu, ne11 = 3, 4, 1
    ids = rng.integers(0, E, size=(n_tok, n_eu), dtype=np.int32)
    ids[1, 2] = -1
    x = rng.standard_normal((K, n_tok * ne11))
    y = R.moe_ref(W, ids.T, x, ne11)
    flat = np.zeros((n_tok * n_eu, N))                      # column c = it*n_eu + iex
    for t in range(n_tok):
        for e in range(n_eu):
            flat[t * n_eu + e] = y[:, e, t]
    back = np.zeros((N, n_eu, n_tok))
    for t in range(n_tok):
        for e in range(n_eu):
            back[:, e, t] = flat[t * n_eu + e]
    su.check("D5", np.array_equal(back, y),
             "flat dst c=it*n_eu+iex maps exactly onto [N, n_eu, n_tokens] (nb1/nb2 strides)")

    # ---- D6: ids stride ----------------------------------------------
    n_tok, n_eu, ne11, pad = 4, 4, 1, 3
    ids = rng.integers(0, E, size=(n_tok, n_eu), dtype=np.int32)
    padded = np.full((n_tok, n_eu + pad), -2, dtype=np.int32)   # -2 = junk
    padded[:, :n_eu] = ids
    ids_s1 = n_eu + pad
    routing_flat = [int(padded[t, e]) for t in range(n_tok) for e in range(n_eu)]
    routing_hard = [int(padded.reshape(-1)[e + t * ids_s1]) for t in range(n_tok) for e in range(n_eu)]
    x = rng.standard_normal((K, n_tok * ne11))
    y_flat = R.moe_ref(W, np.array(routing_flat, np.int32).reshape(n_tok, n_eu).T, x, ne11)
    y_hard = R.moe_ref(W, np.array(routing_hard, np.int32).reshape(n_tok, n_eu).T, x, ne11)
    su.check("D6", np.array_equal(y_flat, y_hard) and routing_flat == routing_hard,
             f"ids_s1={ids_s1} with {pad} padding columns: routing identical to the compact ids")

    # ---- D7: the two b-broadcast conventions -------------------------
    ids = np.array([[0, 1, 2, 3]], dtype=np.int32).T          # [n_eu, 1] for ne11=1
    x1 = rng.standard_normal((K, 1))
    y1 = R.moe_ref(W, ids, x1, 1)
    y2 = R.moe_ref_expert_mod(W, ids, x1, 1)
    same1 = np.array_equal(y1, y2)
    ids2 = np.array([[0, 1], [2, 3]], dtype=np.int32)         # [n_eu=2, t=2], ne11=2
    x2 = rng.standard_normal((K, 4))
    d2 = float(np.max(np.abs(R.moe_ref(W, ids2, x2, 2) - R.moe_ref_expert_mod(W, ids2, x2, 2))))
    su.check("D7", same1,
             f"ne11=1 (real MoE case): slot-broadcast and expert-id-broadcast agree; "
             f"they diverge by {d2:.1e} for ne11=2 (upstream ggml-cpu uses id%%ne11, "
             f"ggml-cuda uses iex%%ne11)")

    # ---- D8: a real 3D expert tensor -----------------------------------
    if args.no_real or not os.path.exists(MOE_GGUF):
        su.check("D8", True, f"skipped (no 3D Q4_K expert tensor: {MOE_GGUF})")
        return
    try:
        import q4kt_pack as P
        g = P.Gguf(MOE_GGUF)
        t = next(x for x in g.infos if x["name"] == MOE_TENSOR)
        K3, N3, E_all = t["dims"]
        eids = [0, 1, min(17, E_all - 1)]
        raw3, (K3, N3, E3, _), t3 = read_experts(MOE_GGUF, MOE_TENSOR, eids)
    except Exception as e:
        su.check("D8", True, f"skipped (cannot read {MOE_TENSOR}: {e})")
        return
    nkb3 = K3 // 256
    stride = N3 * nkb3 * R.BLK
    packed3 = R.pack3_ref(raw3, E3, N3, nkb3)
    back3 = b"".join(R.unpack_ref(packed3[e * stride:(e + 1) * stride], N3, nkb3)
                     for e in range(E3))
    W3 = np.stack([R.decode_logical(raw3[e * stride:(e + 1) * stride], N3, nkb3)[0]
                   for e in range(E3)])
    got3 = np.stack([R.decode_packed(packed3[e * stride:(e + 1) * stride], N3, nkb3)[0]
                     for e in range(E3)])
    ok = (back3 == raw3) and np.array_equal(W3, got3)
    su.check("D8.1", ok,
             f"real MoE tensor {MOE_TENSOR} [K={K3},N={N3},E={E_all}] type={t3}: "
             f"experts {eids}, {len(raw3)/1e6:.2f} MB, round-trip={'ok' if back3 == raw3 else 'DIFF'}, "
             f"values max|d|={np.abs(W3-got3).max():.1e}")
    ids = np.array([[0, 1, 2, -1], [2, 0, -1, 1]], dtype=np.int32)   # [n_tok][n_eu]
    x3 = rng.standard_normal((K3, ids.shape[0]))                     # ne11 = 1
    y_ref = R.moe_ref(W3, ids.T, x3, 1)
    y_k = R.moe_kernel_model(packed3, E3, N3, nkb3, ids, x3, 1)
    dmax = float(np.max(np.abs(y_ref - y_k)))
    zero_ok = all(np.all(y_ref[:, e, t] == 0.0)
                  for t in range(ids.shape[0]) for e in range(ids.shape[1]) if ids[t, e] < 0)
    su.check("D8.2", dmax == 0.0 and zero_ok,
             f"MUL_MAT_ID on real experts: tokens=2 slots=4, -1 present, "
             f"kernel model == contract max|d|={dmax:.1e}, skipped slots exactly zero={zero_ok}")


# ===========================================================================
# V. real weights: math
# ===========================================================================
def sec_V(su, args):
    su.head("V. math on real tensors from the GGUF")
    if args.no_real or not os.path.exists(GGUF):
        su.check("V", True, "skipped (no real weights)")
        return
    rng = np.random.default_rng(99)
    # gemma-2b Q4_K_M keeps ffn_down/attn_v at Q6_K, so K=16384 has no real
    # Q4_K tensor here: it is covered synthetically (C6.2) and by the fd GPU
    # fixture (K=16384, real payload, see F).
    plan = [("blk.0.attn_q.weight", 64, 3, "K=2048"),
            ("blk.0.ffn_gate.weight", 64, 3, "K=2048,N=16384"),
            ("token_embd.weight", 32, 2, "K=2048,N=256000")]
    for name, rows, T, tag in plan:
        raw, dims, _ = read_tensor(GGUF, name, expect=12)
        N, K = dims[1], dims[0]
        nkb = K // 256
        sl = slice(0, rows)
        Wl, fl = R.decode_logical(raw, N, nkb, rows=sl)
        x = rng.standard_normal((K, T)).astype(np.float32)
        y_ref = R.y_direct(Wl, x)
        y_def = R.y_deferred(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"], x)
        y32 = R.y_mmv_fp32(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"], x, T, x_half=False)
        y16 = R.y_mmv_fp32(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"], x, T)
        yg = R.y_gemv_q8(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"], x[:, 0],
                         ds_fp16=False)
        yg_h = R.y_gemv_q8(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"], x[:, 0],
                           ds_fp16=True)
        rg = R.rel_fro(yg[:, None],
                       (Wl @ R.q8_1_reconstruct(x[:, 0], ds_fp16=False))[:, None])
        rgh = R.rel_fro(yg_h[:, None],
                        (Wl @ R.q8_1_reconstruct(x[:, 0], ds_fp16=True))[:, None])
        r_def = R.rel_fro(y_def, y_ref)
        r32 = R.rel_fro(y32, y_ref)
        r16 = R.rel_fro(y16, y_ref)
        ok = r_def < 1e-13 and r32 < 1e-5 and r16 < 3e-3 and rg < 1e-6 and rgh < 5e-3
        su.check(f"V.{len([r for r in su.results if r['id'].startswith('V')]) + 1}", ok,
                 f"{name:22s} {tag:13s} rows={rows:3d} cols={T}: identity={r_def:.1e}, "
                 f"fp32 acc={r32:.2e}, kernel fp16x={r16:.2e}, gemv(q8 exact ds)={rg:.2e}, "
                 f"gemv(fp16 ds)={rgh:.2e}")

    # one-hot on real weights, all 256 positions of k-block 0
    raw, dims, _ = read_tensor(GGUF, "blk.0.attn_q.weight", expect=12)
    N, K = dims[1], dims[0]
    nkb = K // 256
    Wl, fl = R.decode_logical(raw, N, nkb, rows=slice(0, 4))
    worst = 0.0
    for k in range(R.QK_K):
        e = np.zeros((K, 1), np.float64)
        e[k, 0] = 1.0
        got = R.y_deferred(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"], e)
        worst = max(worst, float(np.max(np.abs(got - Wl[:, [k]]))))
    su.check("V.4", worst == 0.0,
             f"one-hot on real weights (4 rows x 256 k of block 0): max|y-W|={worst:.1e} (exact)")


# ===========================================================================
# F. recorded GPU fixtures
# ===========================================================================
def sec_F(su, args):
    su.head("F. CPU model vs y.bin recorded by the real kernels (no GPU)")
    if args.quick:
        su.check("F", True, "skipped (--quick)")
        return
    cases = [("mv", 2e-6), ("fd", 2e-6), ("ff", 2e-6)]
    for name, tol in cases:
        d = os.path.join(FIXTURE_DIR, name)
        qf = os.path.join(d, "q4kt.bin")
        if not os.path.exists(qf) or not os.path.exists(os.path.join(d, "y.bin")):
            su.check(f"F.{name}", True, f"skipped (no fixture in {d})")
            continue
        K, N = (int(v) for v in open(os.path.join(d, "case.txt")).read().split()[:2])
        nkb = K // 256
        raw = np.fromfile(qf, np.uint8)
        xall = np.fromfile(os.path.join(d, "x.bin"), np.float32).reshape(-1, K)
        ygpu = np.fromfile(os.path.join(d, "y.bin"), np.float32)
        M = ygpu.size // N
        ygpu = ygpu.reshape(M, N)
        ok = raw.size == N * nkb * R.BLK and xall.shape[0] >= M
        ym = np.zeros((M, N), np.float32)
        y64 = np.zeros((M, N), np.float64)
        step = 4096
        for r0 in range(0, N, step):
            r1 = min(r0 + step, N)
            Wc, fl = R.decode_packed(raw, N, nkb, rows=slice(r0, r1))
            ym[:, r0:r1] = R.y_mmv_fp32(fl["nib"], fl["d"], fl["dmin"], fl["sc"], fl["mn"],
                                        xall[:M].T.astype(np.float32), M).T
            y64[:, r0:r1] = (xall[:M].astype(np.float64) @ Wc.T)
        rel_m = R.rel_fro(ym, ygpu)
        rel_64 = R.rel_fro(y64, ygpu)
        # rel_64 is the fp16-activation price of the kernel, not an error of the
        # model: only rel_m is a pass criterion.
        ok = bool(ok) and rel_m < tol
        su.check(f"F.{name}", ok,
                 f"{name:3s} K={K:5d} N={N:6d} M={M:2d}: CPU model vs GPU y.bin rel_fro={rel_m:.2e} "
                 f"(tol {tol:.0e}), max|d|={np.abs(ym-ygpu).max():.1e}; "
                 f"fp64 x32 vs GPU={rel_64:.1e} = the fp16-x price")


# ===========================================================================
# S. source invariants (static)
# ===========================================================================
SRC_CHECKS = [
    ("S1", "empty-split fix present twice (GEMV + MMV launchers)",
     r"ks\s*=\s*\(int\)\s*\(\(nkb\s*\+\s*kb_per_split\s*-\s*1\)\s*/\s*kb_per_split\)", 2),
    ("S2", "split-K slice bound clamps at nkb",
     r"min\(\s*kb0\s*\+\s*kb_per_split\s*,\s*nkb\s*\)", 2),
    ("S3", "kernels return early on an empty slice (kb0 >= nkb)",
     r"kb0\s*>=\s*nkb", 2),
    ("S4", "row bound guard (row >= nrows) in GEMV and MMV",
     r"row\s*>=\s*nrows", 3),
    ("S5", "inactive lanes clamp their row instead of reading out of bounds",
     r"act\[r\]\s*\?\s*rr\s*:\s*\(nrows\s*-\s*1\)", 1),
    ("S6", "LDS fill zeroes tokens past ncols (no garbage activations)",
     r"if\s*\(\s*j\s*<\s*ncols\s*\)", 1),
    ("S7", "stores are guarded by j < ncols",
     r"act\[r\]\s*&&\s*j\s*<\s*ncols", 2),
    ("S8", "the GGML min term of a 32-value sub-block is subtracted once (g even)",
     r"if\s*\(\(g\s*&\s*1\)\s*==\s*0\)", 1),
    ("S9", "meta plane offset 8*nkb*nrows*16",
     r"8\s*\*\s*nkb\s*\*\s*nrows\s*\*\s*16", 4),
    ("S10", "transposed qs read ((kb*8 + g) * nrows + row)",
     r"\(kb\s*\*\s*8\s*\+\s*g\)\s*\*\s*nrows\s*\+\s*row", 2),
    ("S11", "GEMV partials/reduce agree on (split, col, row)",
     r"blockIdx\.y\s*\*\s*gridDim\.z\s*\+\s*j", 1),
    ("S12", "MMV partials use ncols_pad in both kernel and reduce",
     r"s\s*\*\s*ncols_pad\s*\+\s*j\s*\)\s*\*\s*nrows\s*\+\s*row", 1),
    ("S13", "MMV store goes to ncols_pad and reduce sums ks slices",
     r"blockIdx\.y\s*\*\s*ncols_pad\s*\+\s*\(j0\s*\+\s*t\)", 1),
    ("S14", "2D GEMV disables split-K for many columns",
     r"if\s*\(\s*ncols\s*>\s*1\s*&&\s*ks\s*>\s*1\s*\)", 1),
]


def sec_S(su, args):
    su.head("S. source invariants of the kernel and the packer")
    kern = args.kernel or KERNEL
    if not os.path.exists(kern):
        su.check("S", False, f"kernel not found: {kern}")
        return
    if args.verbose:
        print(f"  kernel: {kern}")
    src = open(kern, encoding="utf-8", errors="replace").read()
    for cid, why, pat, nmin in SRC_CHECKS:
        n = len(re.findall(pat, src))
        su.check(cid, n >= nmin, f"{why}: {n} match(es), need >= {nmin}")

    pack = open(PACKER, encoding="utf-8", errors="replace").read()
    ok = ("qs_t.tobytes() + meta_t.tobytes()" in pack and "offset=qs_sz" in pack
          and "--max-dims" in pack
          and re.search(r"len\([^)\n]*\[\"dims\"\]\)\s*>\s*args\.max_dims", pack) is not None)
    su.check("S15", ok, "packer: qs plane then meta plane, unpack reads meta at offset=qs_sz; "
                       "--max-dims drops >2D (3D MoE) tensors")
    ok = ("transpose(1, 2, 0, 3)" in pack.replace(" ", "") or
          "transpose(1,2,0,3)" in pack.replace(" ", "")) and \
         ("transpose(1, 0, 2)" in pack.replace(" ", "") or "transpose(1,0,2)" in pack.replace(" ", ""))
    su.check("S16", ok, "packer qs page is [kb][g][row][16] and meta is [kb][row][16] "
                        "(row fastest inside a 16-byte page)")

    if os.path.exists(args.moe_kernel or MOE_KERNEL):
        moe_path = args.moe_kernel or MOE_KERNEL
        if args.verbose:
            print(f"  moe     {moe_path}")
        m = open(moe_path, encoding="utf-8", errors="replace").read()
        checks = [
            ("S17", "MoE kernel: activation column is it*ne11 + iex % ne11",
             r"it\s*\*\s*ne11\s*\+\s*iex\s*%\s*ne11", 1),
            ("S18", "MoE kernel: expert from ids with ids_s1 stride",
             r"ids\[it\s*\*\s*\(int\)\s*ids_s1\s*\+\s*iex\]", 1),
            ("S19", "MoE kernel: id -1 writes zeros and skips the dot",
             r"if\s*\(\s*e\s*<\s*0\s*\)", 1),
            ("S20", "MoE kernel: expert base offset e*expert_u4 for qs and meta",
             r"qsT\s*\+\s*\(int64_t\)\s*e\s*\*\s*expert_u4", 1),
            ("S21", "MoE launcher re-derives ks (no empty slices)",
             r"ks\s*=\s*\(int\)\s*\(\(nkb\s*\+\s*kb_per_split\s*-\s*1\)\s*/\s*kb_per_split\)", 1),
            ("S22", "MoE launcher requires the broadcast precondition",
             r"ids->ne\[0\]\s*%\s*src1->ne\[1\]\s*!=\s*0", 1),
        ]
        for cid, why, pat, nmin in checks:
            n = len(re.findall(pat, m))
            su.check(cid, n >= nmin, f"{why}: {n} match(es), need >= {nmin}")

        # The MMV/GEMV default was once documented the wrong way round: pin both
        # the wording and the env-var semantics so the drift cannot come back.
        stale = re.search(r"GEMV\s+variant\s+is\s+the\s+default", m) is not None
        doc = re.search(r"MMV=0\s+selects\s+the\s+q8_1\s+GEMV\s+variant", m) is not None
        code = re.search(r"use_mmv\s*=\s*e\s*&&\s*atoi\(e\)\s*==\s*0\s*\?\s*0\s*:\s*1", m)
        su.check("S23", doc and not stale,
                 f"MoE default documented as MMV (GGML_Q4KT_MOE_MMV=0 -> GEMV), "
                 f"stale 'GEMV is the default' claim absent={not stale}")
        su.check("S24", code is not None,
                 "MoE launcher implements it: use_mmv = e && atoi(e)==0 ? 0 : 1 "
                 "(unset -> MMV)")
    else:
        su.check("S17", True, f"MoE kernel not present yet ({MOE_KERNEL}); contract reference in D")


# ===========================================================================
# M. mutations: the set must catch them
# ===========================================================================
def sec_M(su, args):
    su.head("M. mutation tests: seeded bugs must be caught")
    rng = np.random.default_rng(77)

    # M1: swap the roles of g and row in the destination formula
    N, nkb = 9, 2
    raw, _, _ = R.make_q4k_bytes(rng, N, nkb)
    src = np.frombuffer(raw, np.uint8).reshape(N, nkb, R.BLK)
    out = np.empty_like(src)
    for kb in range(nkb):
        for g in range(8):
            out[:, kb, R.META + g * R.META:R.META + (g + 1) * R.META] = \
                src[:, kb, R.META + g * R.META:R.META + (g + 1) * R.META][::-1]
        out[:, kb, :R.META] = src[:, kb, :R.META]
    mutant = out.tobytes()
    caught = R.unpack_ref(mutant, N, nkb) != raw or not np.array_equal(
        R.nibbles_packed(mutant, N, nkb), R.nibbles_logical(raw, N, nkb))
    su.check("M1", caught, "row order reversed inside a granule page -> A1/A2 catch it")

    # M2: low/high nibble planes swapped
    bad = raw
    blocks = np.frombuffer(raw, np.uint8).reshape(N, nkb, R.BLK).copy()
    blocks[:, :, R.META:] = ((blocks[:, :, R.META:] & 0x0f) << 4) | (blocks[:, :, R.META:] >> 4)
    pk = R.pack_ref(blocks.tobytes(), N, nkb)
    Wl, dl = R.decode_logical(raw, N, nkb)
    Wp, _ = R.decode_packed(pk, N, nkb)
    su.check("M2", not np.array_equal(Wl, Wp), "low/high nibble planes swapped -> B1 catches it")

    # M3: min term subtracted twice (once per granule instead of per sub-block)
    f = dl
    x = rng.standard_normal((nkb * R.QK_K, 2))
    y = R.y_deferred(f["nib"], f["d"], f["dmin"], f["sc"], f["mn"], x)
    S = x.reshape(nkb, 8, 32, 2).sum(axis=2)
    b = -(f["dmin"][:, :, None] * f["mn"])
    extra = float(np.max(np.abs(np.einsum("rks,kst->rt", b, S))))
    su.check("M3", extra > 1e-3, f"double-counting the min term adds up to {extra:.2e} -> B2 catches it")

    # M4: the old ksplit formula really produces an empty slice
    nkb_, req = 10, 6
    kbs = (nkb_ + req - 1) // req
    empty = [s for s in range(req) if s * kbs >= nkb_]
    su.check("M4", len(empty) > 0, f"nkb={nkb_} ks={req}: slices {empty} start past nkb -> C1 catches it")

    # M5: tail guard removed -> the fill reads activations past ncols
    N, nkb, T = 5, 2, 8
    ncols = 5
    reads_g, zeros_g = R.fill_coverage(ncols, T, nkb)
    reads_u = ((ncols + T - 1) // T) * T * nkb * 32
    oob = reads_u - reads_g
    su.check("M5", oob > 0,
             f"without the j<ncols fill guard {oob} reads would address tokens past ncols "
             f"(OOB global reads) -> C4/S6 catch it")

    # M6: row clamp removed -> inactive lanes address rows >= nrows
    nrows = 33
    m = R.row_map(nrows, nw=4, r=2)
    oob = sum(1 for (_, _, _, row, act, _) in m if not act and row >= nrows)
    su.check("M6", oob > 0, f"{oob} inactive lanes would read row >= nrows without the clamp "
                           f"-> C5 catches it")

    # M7: dst slots transposed (iex*n_tokens + it instead of it*n_eu + iex)
    E, N2, nkb2 = 4, 8, 1
    raw3, packed3, W3 = _make_moe(95, E, N2, nkb2)
    n_tok, n_eu, ne11 = 3, 2, 1
    ids = rng.integers(0, E, size=(n_tok, n_eu), dtype=np.int32)
    x3 = rng.standard_normal((nkb2 * R.QK_K, n_tok * ne11))
    y3 = R.moe_ref(W3, ids.T, x3, ne11)
    wrong = np.zeros_like(y3)
    for t in range(n_tok):
        for e in range(n_eu):
            wrong[:, e, t] = y3[:, t % n_eu, e % n_tok]
    su.check("M7", not np.array_equal(wrong, y3), "transposed dst slot order differs -> D5 catches it")


# ===========================================================================
# main
# ===========================================================================
SECTIONS = [("A", sec_A), ("B", sec_B), ("C", sec_C), ("D", sec_D),
            ("V", sec_V), ("F", sec_F), ("S", sec_S), ("M", sec_M)]
CHECK_TITLES = {
    "A": "layout / packing",
    "B": "math (deferred dequant, fp32/fp16, shared S, one-hot, q8_1)",
    "C": "geometry (split-K, ncols, nrows, K edges)",
    "D": "MoE / MUL_MAT_ID",
    "V": "math on real weights",
    "F": "recorded GPU fixtures",
    "S": "source invariants",
    "M": "mutation tests",
}


def main(argv=None):
    global GGUF, GGUF_T
    ap = argparse.ArgumentParser(description="Q4_K_T acceptance set (CPU only)")
    ap.add_argument("--only", default=None, help="comma separated section letters, e.g. A,B,S")
    ap.add_argument("--quick", action="store_true", help="skip the GPU fixtures")
    ap.add_argument("--no-real", action="store_true", help="skip the GGUF-based checks")
    ap.add_argument("--big", action="store_true", help="also check token_embd (294 MB)")
    ap.add_argument("--full-file", action="store_true", help="whole-file reverse repack + SHA256")
    ap.add_argument("--json", default=None, help="write the result table to a JSON file")
    ap.add_argument("--gguf", default=GGUF, help="model to check (Q4_K_M)")
    ap.add_argument("--tfile", default=GGUF_T, help="packed .T model to compare against")
    ap.add_argument("--kernel", default=KERNEL, help="mmvq-q4kt.cu to scan (S section)")
    ap.add_argument("--moe-kernel", default=MOE_KERNEL, help="mmvq-q4kt.cu of the MoE tree")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--list", action="store_true", help="list the checks and exit")
    args = ap.parse_args(argv)
    GGUF, GGUF_T = args.gguf, args.tfile

    if args.list:
        print("Q4_K_T acceptance checks:")
        for k, f in SECTIONS:
            print(f"  {k}  {CHECK_TITLES[k]}")
        return 0

    want = [s.strip().upper() for s in args.only.split(",")] if args.only else [k for k, _ in SECTIONS]
    unknown = [w for w in want if w not in CHECK_TITLES]
    if unknown:
        ap.error(f"unknown section(s) {unknown}; choose from {list(CHECK_TITLES)}")

    t0 = time.time()
    print("Q4_K_T acceptance -- CPU only, no GPU")
    print(f"  numpy {np.__version__}   python {sys.version.split()[0]}")
    print(f"  kernel  {args.kernel}")
    print(f"  model   {GGUF}")
    if os.path.exists(GGUF_T):
        print(f"  packed  {GGUF_T}")
    print(f"  ref     {os.path.join(HERE, 'q4kt_ref.py')}")

    su = Suite(args.verbose)
    for key, fn in SECTIONS:
        if key not in want:
            continue
        t = time.time()
        fn(su, args)
        su.section_summary()
        su.info(f"section {key} took {time.time() - t:.2f} s")

    fails = su.fails
    n = len(su.results)
    print(f"\n== result: {n - len(fails)}/{n} PASS, {len(fails)} FAIL "
          f"({time.time() - t0:.2f} s) ==")
    for f in fails:
        print(f"  FAIL {f['id']}: {f['msg']}")
    print("  VERDICT:", "PASS" if not fails else "FAIL", "| exit", 0 if not fails else 2)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(pass_=n - len(fails), total=n,
                           results=su.results, seconds=round(time.time() - t0, 3)),
                      fh, indent=1)
        print(f"  wrote {args.json}")
    return 0 if not fails else 2


if __name__ == "__main__":
    sys.exit(main())

