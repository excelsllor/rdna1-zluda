#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cpu_model.py -- CPU index model for the Q4_K_T MMQ skeleton.

Purpose (no GPU involved):
  1. build a Q4_K tensor at random, permute it to the Q4_K_T layout with the
     exact formula of q4kt/tools/q4kt_pack.py,
  2. compute the reference  Y = X @ W^T  in float64 from the *Q4_K* bytes
     (an independent code path: it never looks at the transposed layout),
  3. replay the skeleton's address arithmetic of mmq_q4kt_skel.cu
     (lane = row, M_TILE tokens, K_TILE tile, granule/plane/byte mapping,
     LDS 8-value permuted block, per-subblock scales) and compare,
  4. one-hot probes: for every k of every k-block the kernel's dot must return
     exactly W[row, k] -- this proves the tiling addresses the right elements,
  5. print the LDS / block-count / VGPR arithmetic of every tiling option.

Usage:  python cpu_model.py
"""
import numpy as np

QK_K = 256


# ---------------------------------------------------------------------------
# 1. random Q4_K tensor -> Q4_K_T
# ---------------------------------------------------------------------------
def make_q4k(rng, N, nkb):
    """random but valid Q4_K: {half2 d,dmin; u8 s|m<<6 packed in 12 B; u8 qs[128]}"""
    # d/dmin live in the 16-byte meta record as fp16 -> round them up front so
    # that the float64 reference and the kernel see the same numbers
    d = rng.uniform(0.001, 0.02, size=(N, nkb)).astype(np.float16).astype(np.float32)
    dmin = rng.uniform(0.001, 0.02, size=(N, nkb)).astype(np.float16).astype(np.float32)
    sc = rng.integers(0, 64, size=(N, nkb, 8))
    mn = rng.integers(0, 64, size=(N, nkb, 8))
    qs = rng.integers(0, 256, size=(N, nkb, 8, 16), dtype=np.uint8)   # [kb][granule][byte]
    return d, dmin, sc, mn, qs


def pack_meta(sc, mn):
    """12 packed bytes, inverse of q4kt_scale_min() used by the kernel/llvm"""
    q = np.zeros((12,), dtype=np.uint8)
    for j in range(4):
        q[j]     = sc[j] & 0x3f
        q[j + 4] = mn[j] & 0x3f
    for j in range(4, 8):
        lo_s, hi_s = sc[j] & 0x0f, (sc[j] >> 4) & 0x03
        lo_m, hi_m = mn[j] & 0x0f, (mn[j] >> 4) & 0x03
        q[j + 4] = lo_s | (lo_m << 4)
        q[j - 4] |= hi_s << 6
        q[j]     |= hi_m << 6
    return q


def unpack_meta(q):
    """q4kt_scale_min() of mmvq-q4kt.cu, verbatim -- the kernel-side decoder"""
    sc = np.zeros(8, dtype=np.int64)
    mn = np.zeros(8, dtype=np.int64)
    for j in range(8):
        if j < 4:
            sc[j] = q[j] & 0x3f
            mn[j] = q[j + 4] & 0x3f
        else:
            sc[j] = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4)
            mn[j] = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4)
    return sc, mn


def to_q4kt(d, dmin, sc, mn, qs):
    """[q][kb][g][row][16] + [meta][kb][row][16], exactly q4kt_pack.pack_tensor"""
    N, nkb = d.shape
    qs_t = np.ascontiguousarray(qs.transpose(1, 2, 0, 3))         # [kb][g][row][16]
    meta = np.zeros((nkb, N, 16), dtype=np.uint8)
    meta[:, :, 0:2] = d.astype(np.float16).view(np.uint8).reshape(N, nkb, 2).transpose(1, 0, 2)
    meta[:, :, 2:4] = dmin.astype(np.float16).view(np.uint8).reshape(N, nkb, 2).transpose(1, 0, 2)
    for r in range(N):
        for kb in range(nkb):
            meta[kb, r, 4:16] = pack_meta(sc[r, kb], mn[r, kb])
    return qs_t, meta


# ---------------------------------------------------------------------------
# 2. reference: dequantize the Q4_K bytes (independent of the T layout)
#    k = 64c + 32p + 16h + bi   <->   byte 16*(2c+h)+bi, nibble p (0=low, 1=high)
# ---------------------------------------------------------------------------
def dequant_ref(d, dmin, sc, mn, qs):
    N, nkb = d.shape
    W = np.zeros((N, nkb * QK_K), dtype=np.float64)
    for r in range(N):
        for kb in range(nkb):
            for c in range(4):
                for h in range(2):
                    g = 2 * c + h
                    for bi in range(16):
                        byte = qs[r, kb, g, bi]
                        for p in (0, 1):
                            k = 64 * c + 32 * p + 16 * h + bi
                            sb = k // 32
                            nib = (byte >> (4 * p)) & 0x0f
                            W[r, kb * QK_K + k] = (float(d[r, kb]) * sc[r, kb, sb] * nib
                                                   - float(dmin[r, kb]) * mn[r, kb, sb])
    return W


# ---------------------------------------------------------------------------
# 3. the skeleton's arithmetic, replayed on the CPU
# ---------------------------------------------------------------------------
def h2_lanes(w, sh):
    """q4kt_h2(): (nib(byte0 of w>>sh), nib(byte2 of w>>sh)) as ints 0..15,
    unbiased by the fp16 1024 trick -> plain integers here."""
    x = (w >> sh) & 0xffffffff
    return ((x >> 0) & 0xf, (x >> 16) & 0xf)


def run_kernel(x, qs_t, meta, N, nkb, M, M_TILE=16, K_TILE=256, N_TILE=128):
    """Mirror of mmq_q4kt_kernel(): same indices, float64 accumulators."""
    NCK, NSUB, NS = K_TILE // 64, QK_K // K_TILE, K_TILE // 32
    acc = np.zeros((N, M), dtype=np.float64)
    seen = {}                       # (row, k) -> number of times it was used
    for bx in range((N + N_TILE - 1) // N_TILE):
        xoff = bx * N_TILE
        for by in range((M + M_TILE - 1) // M_TILE):
            j0 = by * M_TILE
            # ---- LDS fill: X[t][q*8..+8] = [v0,v2,v4,v6,v1,v3,v5,v7], S[t][sb]
            for kb in range(nkb):
                for sub in range(NSUB):
                    X = np.zeros((M_TILE, K_TILE), dtype=np.float64)
                    S = np.zeros((M_TILE, NS), dtype=np.float64)
                    for t in range(M_TILE):
                        j = j0 + t
                        if j >= M:
                            continue
                        for q in range(K_TILE // 8):
                            k0 = kb * QK_K + sub * K_TILE + q * 8
                            v = x[j, k0:k0 + 8]
                            X[t, q * 8:q * 8 + 8] = [v[0], v[2], v[4], v[6], v[1], v[3], v[5], v[7]]
                            S[t, q // 4] += v.sum()
                    # ---- compute
                    for lane in range(32):
                        row = xoff + lane
                        if row >= N:
                            continue
                        hd = meta[kb, row]
                        dm = np.frombuffer(hd[0:4].tobytes(), dtype=np.float16).astype(np.float64)
                        sc8, mn8 = unpack_meta(hd[4:16])
                        for cl in range(NCK):
                            cabs = sub * NCK + cl
                            for p in (0, 1):
                                A = np.zeros(M_TILE)
                                for hh in (0, 1):
                                    for wp in (0, 1):
                                        qv = qs_t[kb, 2 * cabs + hh, row]      # 16 B
                                        qw = qv.view(np.uint32)
                                        w0 = qw[2] if wp else qw[0]
                                        w1 = qw[3] if wp else qw[1]
                                        sh = 4 if p else 0
                                        u0 = h2_lanes(int(w0), sh)
                                        u1 = h2_lanes(int(w1), sh)
                                        u2 = h2_lanes(int(w0), sh + 8)
                                        u3 = h2_lanes(int(w1), sh + 8)
                                        lx = 64 * cl + 16 * hh + 8 * wp + 32 * p
                                        for t in range(M_TILE):
                                            xv = X[t, lx:lx + 8]
                                            A[t] += (u0[0] * xv[0] + u0[1] * xv[1] +
                                                     u1[0] * xv[2] + u1[1] * xv[3] +
                                                     u2[0] * xv[4] + u2[1] * xv[5] +
                                                     u3[0] * xv[6] + u3[1] * xv[7])
                                        # bookkeeping: which k does each of the 8 slots
                                        # of this 8-value block carry?  (checked by
                                        # probe_onehot below: slot s carries local index
                                        # perm[s] of the block starting at lx)
                                sb = 2 * cabs + p
                                a_s = dm[0] * sc8[sb]
                                b_s = -dm[1] * mn8[sb]
                                for t in range(M_TILE):
                                    j = j0 + t
                                    if j < M:
                                        acc[row, j] += a_s * A[t] + b_s * S[t, 2 * cl + p]
    return acc


# ---------------------------------------------------------------------------
# 4. one-hot probe: x = e_k must reproduce W[row, k] exactly
# ---------------------------------------------------------------------------
def probe_onehot(W, qs_t, meta, d, dmin, sc, mn, qs, N, nkb, M_TILE=4, K_TILE=256):
    """Walk every k of every k-block as a one-hot activation and check that the
    kernel's own address arithmetic returns W[row, k] bit-exactly."""
    NCK, NSUB = K_TILE // 64, QK_K // K_TILE
    bad, checked = 0, 0
    for kb in range(nkb):
        for k in range(QK_K):
            x = np.zeros((M_TILE, nkb * QK_K))
            x[0, kb * QK_K + k] = 1.0
            # LDS fill (only token 0)
            X = np.zeros((M_TILE, K_TILE))
            S = np.zeros((M_TILE, K_TILE // 32))
            for q in range(K_TILE // 8):
                k0 = kb * QK_K + q * 8
                v = x[0, k0:k0 + 8]
                X[0, q * 8:q * 8 + 8] = [v[0], v[2], v[4], v[6], v[1], v[3], v[5], v[7]]
                S[0, q // 4] += v.sum()
            for lane in (0, N - 1):
                row = lane
                hd = meta[kb, row]
                dm = np.frombuffer(hd[0:4].tobytes(), dtype=np.float16).astype(np.float64)
                sc8, mn8 = unpack_meta(hd[4:16])
                got = 0.0
                for cl in range(NCK):
                    cabs = sub = 0  # NSUB == 1 for K_TILE == 256
                    cabs = cl
                    for p in (0, 1):
                        A = 0.0
                        for hh in (0, 1):
                            for wp in (0, 1):
                                qv = qs_t[kb, 2 * cabs + hh, row]
                                qw = qv.view(np.uint32)
                                w0 = int(qw[2] if wp else qw[0])
                                w1 = int(qw[3] if wp else qw[1])
                                sh = 4 if p else 0
                                for u, off in ((h2_lanes(w0, sh), 0), (h2_lanes(w1, sh), 2),
                                               (h2_lanes(w0, sh + 8), 4), (h2_lanes(w1, sh + 8), 6)):
                                    lx = 64 * cl + 16 * hh + 8 * wp + 32 * p
                                    A += u[0] * X[0, lx + off] + u[1] * X[0, lx + off + 1]
                        sb = 2 * cabs + p
                        got += dm[0] * sc8[sb] * A + (-dm[1] * mn8[sb]) * S[0, 2 * cl + p]
                checked += 1
                if abs(got - W[row, kb * QK_K + k]) > 1e-9:
                    bad += 1
                    if bad < 6:
                        print("   MISMATCH row=%d k=%d got=%.9f want=%.9f"
                              % (row, kb * QK_K + k, got, W[row, kb * QK_K + k]))
    print("one-hot probes: %d checked, %d mismatched" % (checked, bad))
    return bad


# ---------------------------------------------------------------------------
# 5. tiling arithmetic table
# ---------------------------------------------------------------------------
def tiling_table():
    print("\n%-30s %6s %7s %8s %7s %7s %9s %8s" %
          ("option", "VGPRmin", "LDS_B", "LDS_dbl", "blk/CU", "waves/CU", "instr/grp", "M used"))
    shapes = [(2048, 2048, "attn_q/o"), (16384, 2048, "ffn_gate/up"),
              (2048, 16384, "ffn_down"), (256000, 2048, "lm_head")]
    opts = [(128, 8, 256, 1), (128, 16, 256, 1), (128, 32, 256, 1),
            (128, 16, 128, 1), (128, 8, 256, 2), (256, 16, 256, 1)]
    for N_TILE, M_TILE, K_TILE, R in opts:
        lds = M_TILE * K_TILE * 2 + M_TILE * (K_TILE // 32) * 4
        vgpr = 2 * R * M_TILE + 10 * R + 6
        blk_cu = 65536 // lds if lds else 16
        waves_cu = min(40, blk_cu * (N_TILE // 32))
        instr = 32 + 4 + 3 + (32 + 10) / M_TILE      # per 32 weights x 1 token
        print("%-30s %6d %7d %8d %7d %7d %9.1f %8s" %
              ("N=%d M=%d K=%d R=%d" % (N_TILE, M_TILE, K_TILE, R), vgpr, lds,
               2 * lds, blk_cu, waves_cu, instr, ""))
    print("\nblocks of work per shape (ceil(N/N_TILE) * ceil(M/M_TILE)), "
          "fill target = 40 CU * 5 blocks = 200:")
    for N, K, name in shapes:
        nkb = K // QK_K
        line = "  %-12s N=%6d K=%5d : " % (name, N, K)
        for Mm in (16, 32, 64, 128, 256, 512):
            b = ((N + 127) // 128) * ((Mm + 15) // 16)
            line += " M=%d:%d" % (Mm, b)
        print(line)


def main():
    rng = np.random.default_rng(7)
    N, nkb, M = 6, 2, 5
    d, dmin, sc, mn, qs = make_q4k(rng, N, nkb)
    qs_t, meta = to_q4kt(d, dmin, sc, mn, qs)
    assert qs_t.shape == (nkb, 8, N, 16) and meta.shape == (nkb, N, 16)
    # pack/unpack meta round-trip
    for r in range(N):
        for kb in range(nkb):
            s2, m2 = unpack_meta(pack_meta(sc[r, kb], mn[r, kb]))
            assert (s2 == sc[r, kb]).all() and (m2 == mn[r, kb]).all()
    print("meta pack/unpack round-trip: ok (%d rows x %d k-blocks)" % (N, nkb))

    W = dequant_ref(d, dmin, sc, mn, qs)
    x = rng.standard_normal((M, nkb * QK_K))
    ref = (x @ W.T).T          # [row][token], same orientation as the kernel model

    got = run_kernel(x, qs_t, meta, N, nkb, M, M_TILE=4, K_TILE=256, N_TILE=128)
    err = np.abs(got - ref)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    print("tiled kernel model vs float64 reference: max|d|=%.3e  rel_fro=%.3e  %s"
          % (err.max(), rel, "OK" if err.max() < 1e-9 else "FAIL"))

    # same with a K-tile of 128 (two sub-tiles per k-block) and with N_TILE=256
    got2 = run_kernel(x, qs_t, meta, N, nkb, M, M_TILE=8, K_TILE=128, N_TILE=256)
    print("K_TILE=128, M_TILE=8, N_TILE=256   : max|d|=%.3e %s"
          % (np.abs(got2 - ref).max(), "OK" if np.abs(got2 - ref).max() < 1e-9 else "FAIL"))

    probe_onehot(W, qs_t, meta, d, dmin, sc, mn, qs, N, nkb, M_TILE=4)
    from tables import tiling_table, fp16_acc_precision
    fp16_acc_precision()
    tiling_table()


if __name__ == "__main__":
    main()
