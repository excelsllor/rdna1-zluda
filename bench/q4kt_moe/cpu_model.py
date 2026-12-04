#!/usr/bin/env python3
"""cpu_model.py -- CPU proof of the Q4_K_T MoE expert layout and of the
MUL_MAT_ID expert selection, without a GPU.

What is proven (all checks must print PASS, exit code 0):

  T1  byte reversibility of the 3D repack
      pack_tensor3() from q4kt_pack3d.py, then unpack_tensor3(), must give the
      original GGUF payload bit for bit (SHA256 of the whole tensor + per
      expert).  Shapes cover E=1/2/3/8, N=1/17/64/128 and nkb=1/2/4.

  T2  expert stride
      the kernel takes src0->nb[2] as the expert stride; for a [K,N,E] tensor
      that is N*nkb*144 B, and packed expert e must occupy exactly
      [e*stride, (e+1)*stride).

  T3  kernel addressing reads the same values as the logical Q4_K bytes
      decode_row_via_kernel() uses the *same index expressions as
      mmvq-q4kt-moe.cu*: qs entry ((kb*8+g)*nrows + row)*16 of the expert's
      qs plane, meta entry (kb*nrows + row)*16 of the expert's meta plane,
      meta plane at qs + 8*nkb*nrows*16.  Every decoded value is compared to
      the value decoded from the original logical [row][k-block][144] bytes
      (dequantize_row_q4_K formula) -- must be exactly equal (same fp16 meta,
      same integers, same float64 arithmetic).

  T4  MUL_MAT_ID expert selection
      reference:  y[row, iex, it] = sum_k W[ids[iex,it], row, k] * x[k, iex % ne11, it]
      kernel:     one block per column c = it*n_eu + iex, expert = ids[c],
                  y quantized-column = it*ne11 + iex % ne11,
                  dst offset = it*nb2 + iex*nb1
      ids include duplicates and -1 (skip).  The kernel-model result must equal
      the reference to 0.0 (both are float64 over the same decoded weights), and
      the dst placement must match a plain [N][n_eu][n_tokens] tensor.

Build/run:  py -3.11 cpu_model.py
"""
import hashlib
import sys

import numpy as np

sys.path.insert(0, ".")
from q4kt_pack3d import pack_tensor, pack_tensor3, unpack_tensor3  # noqa: E402

QK_K = 256
BLK = 144
META = 16

rng = np.random.default_rng(20261204)

fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


# ---------------------------------------------------------------------------
# random logical Q4_K tensor, [E][N][nkb][144]
# ---------------------------------------------------------------------------

def make_logical(E, N, nkb):
    """Bytes of a [K,N,E] row-major Q4_K tensor (expert stride = N*nkb*144)."""
    raw = rng.integers(0, 256, size=(E, N, nkb, BLK), dtype=np.uint8)
    # the meta plane must be valid Q4_K: fp16 d/dmin and 8x6-bit scale/min pairs
    # (all 144 bytes of the block are meaningful, so nothing else to fix up)
    for e in range(E):
        for r in range(N):
            for kb in range(nkb):
                d = np.float16(rng.uniform(3e-4, 1.5e-3))
                dm = np.float16(rng.uniform(2e-4, 8e-4))
                raw[e, r, kb, 0:2] = np.frombuffer(d.tobytes(), dtype=np.uint8)
                raw[e, r, kb, 2:4] = np.frombuffer(dm.tobytes(), dtype=np.uint8)
                sc = rng.integers(0, 64, size=8, dtype=np.uint8)   # 6-bit
                mn = rng.integers(0, 64, size=8, dtype=np.uint8)   # 6-bit
                q = raw[e, r, kb, 4:16]
                for j in range(4):
                    q[j] = sc[j] & 0x3F
                    q[j + 4] = mn[j] & 0x3F
                for j in range(4, 8):
                    q[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4)
                    q[j - 4] = (q[j - 4] & 0x3F) | (((sc[j] >> 4) & 0x03) << 6)
                    q[j] = (q[j] & 0x3F) | (((mn[j] >> 4) & 0x03) << 6)
    return raw.tobytes(), raw


# ---------------------------------------------------------------------------
# scale/min unpacking: get_scale_min_k4() of ggml-quants.c
# ---------------------------------------------------------------------------

def scales_mins(meta):
    s = np.zeros(8, dtype=np.int64)
    m = np.zeros(8, dtype=np.int64)
    for j in range(8):
        if j < 4:
            s[j] = meta[4 + j] & 0x3F
            m[j] = meta[8 + j] & 0x3F
        else:
            s[j] = (meta[4 + j] & 0x0F) | (((meta[4 + j - 4] >> 6) & 0x03) << 4)
            m[j] = ((meta[4 + j] >> 4) & 0x0F) | (((meta[4 + j] >> 6) & 0x03) << 4)
    return s, m


# ---------------------------------------------------------------------------
# T3: decode through the kernel's index expressions
# ---------------------------------------------------------------------------

def decode_row_via_kernel(packed, E, N, nkb, e, row):
    """Exactly the addressing of mmvq-q4kt-moe.cu's q4kt_mmv / GEMV path."""
    expert_stride = N * nkb * BLK
    qs_base = e * expert_stride
    meta_base = qs_base + 8 * nkb * N * 16           # = qsT + 8*nkb*nrows*16
    out = np.zeros(nkb * QK_K, dtype=np.float64)
    for kb in range(nkb):
        h = packed[meta_base + (kb * N + row) * 16: meta_base + (kb * N + row) * 16 + 16]
        d = np.frombuffer(h[0:2], dtype=np.float16)[0].astype(np.float64)
        dmin = np.frombuffer(h[2:4], dtype=np.float16)[0].astype(np.float64)
        s, m = scales_mins(h)
        for c in range(4):
            for hh in range(2):
                g = kb * 8 + 2 * c + hh
                qv = packed[qs_base + (g * N + row) * 16: qs_base + (g * N + row) * 16 + 16]
                for l in range(16):
                    lo = qv[l] & 0x0F
                    hi = (qv[l] >> 4) & 0x0F
                    # low nibbles carry sub-block 2c, high nibbles 2c+1;
                    # granule h selects the half of the 64-value chunk
                    out[kb * QK_K + 64 * c + 16 * hh + l] = d * s[2 * c] * lo - dmin * m[2 * c]
                    out[kb * QK_K + 64 * c + 32 + 16 * hh + l] = d * s[2 * c + 1] * hi - dmin * m[2 * c + 1]
    return out


def decode_row_logical(raw, e, N, nkb, row):
    """dequantize_row_q4_K() of ggml-quants.c, on the original [E][N][nkb][144]."""
    out = np.zeros(nkb * QK_K, dtype=np.float64)
    for kb in range(nkb):
        blk = raw[e, row, kb]
        meta = blk[:META]
        qs = blk[META:]
        d = np.frombuffer(bytes(meta[0:2]), dtype=np.float16)[0].astype(np.float64)
        dmin = np.frombuffer(bytes(meta[2:4]), dtype=np.float16)[0].astype(np.float64)
        s, m = scales_mins(meta)
        for c in range(4):
            for l in range(32):
                lo = qs[32 * c + l] & 0x0F
                hi = (qs[32 * c + l] >> 4) & 0x0F
                out[kb * QK_K + 64 * c + l] = d * s[2 * c] * lo - dmin * m[2 * c]
                out[kb * QK_K + 64 * c + 32 + l] = d * s[2 * c + 1] * hi - dmin * m[2 * c + 1]
    return out


# ---------------------------------------------------------------------------
# T4: MUL_MAT_ID reference and kernel model
# ---------------------------------------------------------------------------

def moe_reference(W, ids, x, ne11):
    """W: [E][N][K] float64, ids: [n_eu][n_tokens], x: [K][ne11][n_tokens]."""
    n_eu, n_tokens = ids.shape
    N = W.shape[1]
    y = np.zeros((N, n_eu, n_tokens), dtype=np.float64)
    for it in range(n_tokens):
        for iex in range(n_eu):
            e = ids[iex, it]
            if e < 0:
                continue
            y[:, iex, it] = W[e] @ x[:, iex % ne11, it]
    return y


def moe_kernel_model(packed, E, N, nkb, ids, x, ne11):
    """Column mapping of the launcher: c = it*n_eu + iex, expert = ids[c],
    y column = it*ne11 + iex%ne11, dst offset = it*nb2 + iex*nb1."""
    n_eu, n_tokens = ids.shape
    K = nkb * QK_K
    y = np.zeros((N, n_eu, n_tokens), dtype=np.float64)
    # decode every expert row once, through the kernel's addressing
    W = np.empty((E, N, K), dtype=np.float64)
    for e in range(E):
        for r in range(N):
            W[e, r] = decode_row_via_kernel(packed, E, N, nkb, e, r)
    for it in range(n_tokens):
        for iex in range(n_eu):
            c = it * n_eu + iex                      # blockIdx.y
            e = ids[c % n_eu, c // n_eu]             # ids[iex + it*n_eu]
            if e < 0:
                continue                             # skip slot -> zeros
            ycol = it * ne11 + iex % ne11            # src1 column (q8_1)
            y[:, iex, it] = W[e] @ x[:, ycol % ne11, it]
    return y, W


# ---------------------------------------------------------------------------
# T6: block/thread -> (row, column) mapping of the real launch
# ---------------------------------------------------------------------------

def moe_launch_model(W, ids, x, nrows, nkb, n_eu, ne11, ks_req):
    """Mirror of the launcher and of both MoE kernels' coordinate math.

    grid = (ceil(nrows/128), ncols, ks), block = (32, 4);
    row  = blockIdx.x*128 + threadIdx.y*32 + lane, excess rows are clamped and
    their store is skipped, each slice writes its partial and the reduce pass
    sums the slices (dst[.., iex, it] = it*nb2 + iex*nb1 + row).
    """
    n_tokens = ids.shape[1]
    ncols = n_tokens * n_eu
    kb_per_split = (nkb + ks_req - 1) // ks_req
    ks = (nkb + kb_per_split - 1) // kb_per_split
    bx = (nrows + 127) // 128

    partials = np.zeros((ks, ncols, nrows), dtype=np.float64)
    for bz in range(ks):
        kb0 = bz * kb_per_split
        if kb0 >= nkb:
            continue
        kb1 = min(kb0 + kb_per_split, nkb)
        for by in range(ncols):
            it, iex = divmod(by, n_eu)
            e = int(ids[iex, it])
            xv = x[:, iex % ne11, it]
            for bx_i in range(bx):
                for ty in range(4):
                    for lane in range(32):
                        row = bx_i * 128 + ty * 32 + lane
                        if row >= nrows:       # clamped to nrows-1, store skipped
                            continue
                        if e < 0:
                            partials[bz, by, row] = 0.0
                            continue
                        acc = 0.0
                        for kb in range(kb0, kb1):
                            lo = kb * QK_K
                            acc += float(np.dot(W[e, row, lo:lo + QK_K], xv[lo:lo + QK_K]))
                        partials[bz, by, row] = acc
    y = np.zeros((nrows, n_eu, n_tokens), dtype=np.float64)
    for it in range(n_tokens):
        for iex in range(n_eu):
            y[:, iex, it] = partials[:, it * n_eu + iex, :].sum(axis=0)
    return y


# ---------------------------------------------------------------------------

def main():
    print("T1/T2  byte reversibility of the 3D repack (variant A)")
    shapes = [(1, 64, 2), (2, 64, 2), (3, 17, 1), (8, 128, 4), (2, 1, 2)]
    for (E, N, nkb) in shapes:
        raw, raw4 = make_logical(E, N, nkb)
        packed = pack_tensor3(raw, E, N, nkb)
        back = unpack_tensor3(packed, E, N, nkb)
        stride = N * nkb * BLK
        per_expert_ok = all(
            pack_tensor(raw[e * stride:(e + 1) * stride], N, nkb) == packed[e * stride:(e + 1) * stride]
            for e in range(E))
        back_per_expert = all(
            unpack_tensor3(packed, E, N, nkb)[e * stride:(e + 1) * stride] == raw[e * stride:(e + 1) * stride]
            for e in range(E))
        print(f"    E={E:2d} N={N:3d} nkb={nkb} nbytes={len(raw):9d} "
              f"sha_in={sha(raw)} sha_packed={sha(packed)} sha_back={sha(back)}")
        check(f"T1 E={E} N={N} nkb={nkb} round trip identical", back == raw)
        check(f"T1 E={E} N={N} nkb={nkb} per-expert 2D pack == slice of 3D pack", per_expert_ok)
        check(f"T1 E={E} N={N} nkb={nkb} per-expert slices restore", back_per_expert)
        check(f"T2 E={E} N={N} nkb={nkb} expert stride == N*nkb*144 == GGUF nb[2]",
              stride == N * nkb * 144 and len(packed) == E * stride, f"{stride} B")

    print("T3  kernel addressing == logical Q4_K values")
    E, N, nkb = 4, 64, 2
    raw, raw4 = make_logical(E, N, nkb)
    packed = pack_tensor3(raw, E, N, nkb)
    maxdiff = 0.0
    maxrel = 0.0
    n_checked = 0
    for e in range(E):
        for r in range(N):
            a = decode_row_via_kernel(packed, E, N, nkb, e, r)
            b = decode_row_logical(raw4, e, N, nkb, r)
            d = np.max(np.abs(a - b))
            maxdiff = max(maxdiff, d)
            nz = np.abs(b) > 1e-12
            if nz.any():
                maxrel = max(maxrel, float(np.max(np.abs((a[nz] - b[nz]) / b[nz]))))
            n_checked += a.size
    print(f"    {n_checked} values, {E*N*nkb} blocks;  max|diff| = {maxdiff:.3e}, max rel = {maxrel:.3e}")
    check("T3 packed-read values identical to logical Q4_K values", maxdiff == 0.0)

    print("T4  MUL_MAT_ID: expert selection by ids")
    E, N, nkb = 6, 32, 2
    raw, raw4 = make_logical(E, N, nkb)
    packed = pack_tensor3(raw, E, N, nkb)
    K = nkb * QK_K
    # decode logical weights for the reference (float64, independent path)
    W = np.empty((E, N, K), dtype=np.float64)
    for e in range(E):
        for r in range(N):
            W[e, r] = decode_row_logical(raw4, e, N, nkb, r)

    for (n_tokens, n_eu, ne11, dup, skip) in [
            (1, 8, 1, False, False),
            (1, 4, 1, True, True),
            (3, 4, 1, True, True),
            (5, 4, 2, False, True),
            (16, 8, 1, True, True)]:
        ids = rng.integers(0, E, size=(n_eu, n_tokens), dtype=np.int32)
        if dup:
            ids[1, :] = ids[0, :]                     # same expert twice for one token
        if skip:
            ids[-1, 0] = -1                           # skipped slot -> zeros
        x = rng.standard_normal((K, ne11, n_tokens)).astype(np.float64)

        y_ref = moe_reference(W, ids, x, ne11)
        y_k, W_k = moe_kernel_model(packed, E, N, nkb, ids, x, ne11)
        d = float(np.max(np.abs(y_ref - y_k)))
        check(f"T4 tokens={n_tokens:2d} n_eu={n_eu} ne11={ne11} dup={dup} skip={skip}: "
              f"kernel-model == reference", d == 0.0, f"max|diff|={d:.3e}")

        # ids routing actually exercised: every slot with id>=0 must be nonzero
        routed_ok = True
        for it in range(n_tokens):
            for iex in range(n_eu):
                if ids[iex, it] < 0:
                    routed_ok &= bool(np.all(y_k[:, iex, it] == 0.0))
                else:
                    routed_ok &= bool(np.allclose(y_k[:, iex, it], W[ids[iex, it]] @ x[:, iex % ne11, it], rtol=0, atol=0))
        check(f"T4 tokens={n_tokens:2d} n_eu={n_eu} ne11={ne11}: per-slot routing and -1 zeros",
              routed_ok)

    print("T5  flat dst placement (it*nb2 + iex*nb1) == [N][n_eu][n_tokens]")
    n_tokens, n_eu, ne11 = 3, 4, 1
    ids = rng.integers(0, E, size=(n_eu, n_tokens), dtype=np.int32)
    x = rng.standard_normal((K, ne11, n_tokens))
    y_ref = moe_reference(W, ids, x, ne11)
    flat = np.zeros((n_tokens * n_eu, N), dtype=np.float64)   # [n_tokens*n_eu][N]
    for it in range(n_tokens):
        for iex in range(n_eu):
            flat[it * n_eu + iex] = W[ids[iex, it]] @ x[:, iex % ne11, it]
    back = np.zeros((N, n_eu, n_tokens), dtype=np.float64)
    for it in range(n_tokens):
        for iex in range(n_eu):
            back[:, iex, it] = flat[it * n_eu + iex]
    check("T5 column order c=it*n_eu+iex reproduces [N][n_eu][n_tokens]", float(np.max(np.abs(back - y_ref))) == 0.0)

    print("T6  launch mapping of both MoE kernels (grid, block, row clamp, split-K)")
    # nrows deliberately not a multiple of 128 (clamped rows) and ks > 1
    E6, N6, nkb6 = 5, 70, 2
    raw6, raw6a = make_logical(E6, N6, nkb6)
    packed6 = pack_tensor3(raw6, E6, N6, nkb6)
    K6 = nkb6 * QK_K
    W6 = np.empty((E6, N6, K6), dtype=np.float64)
    for e in range(E6):
        for r in range(N6):
            W6[e, r] = decode_row_via_kernel(packed6, E6, N6, nkb6, e, r)
    n_tokens6, n_eu6 = 2, 4
    ids6 = rng.integers(0, E6, size=(n_eu6, n_tokens6), dtype=np.int32)
    ids6[1, 0] = ids6[0, 0]          # duplicate expert in two slots
    ids6[3, 1] = -1                  # skipped slot
    x6 = rng.standard_normal((K6, 1, n_tokens6))
    y6_ref = moe_reference(W6, ids6, x6, 1)
    for ks_req in (1, 2, 3):
        y6 = moe_launch_model(W6, ids6, x6, N6, nkb6, n_eu6, 1, ks_req)
        d = float(np.max(np.abs(y6 - y6_ref)))
        # 1e-14 is float64 summation order (per k-block / per slice vs one BLAS
        # dot); the mapping itself must be exact.
        check(f"T6 nrows=70 nkb=2 ks={ks_req}: kernel launch mapping == reference", d <= 1e-12,
              f"max|diff|={d:.3e}")

    print()
    if fails:
        print(f"FAILED: {len(fails)} check(s)")
        for f in fails:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
