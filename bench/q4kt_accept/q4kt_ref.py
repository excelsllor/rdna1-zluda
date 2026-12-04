#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""q4kt_ref.py -- CPU (numpy) reference model for the Q4_K_T layout and math.

Everything here is transcribed from the *description* of the format and of the
kernel, not from their code:

  shipped Q4_K block (144 B) = [ meta 16 B: fp16 d, fp16 dmin, u8 sc[12] ]
                              [ qs 128 B: 4 chunks x 32 B ]
    chunk c of qs holds 64 values: byte bi, low  nibble -> value 64c +    bi
                                   byte bi, high nibble -> value 64c + 32 + bi
    sub-block s (32 values) = values [32s, 32s+32), scale sc[s], min m[s]:
        w = d*sc[s]*q - dmin*m[s],   q = nibble 0..15

  Q4_K_T payload = [ qs plane ][ meta plane ]
    qs   : 16 B of granule g (0..7) of row r of k-block kb
           at ((kb*8 + g)*N + r)*16          (rows are contiguous -> g page)
    meta : 16 B of row r of k-block kb at 8*N*nkb*16 + (kb*N + r)*16
    granule g = 2c+h of a k-block: 16 values
           low  nibble, byte bi -> value 64c + 16h +    bi
           high nibble, byte bi -> value 64c + 16h + 32 + bi

  MMV/GEMV math of mmvq-q4kt.cu:
    y = sum over 32-value sub-blocks s of  a_s*A_s + b_s*S_s
        a_s = d*sc_s,  b_s = -dmin*m_s
        A_s = sum q_i*x_i,  S_s = sum x_i  (depends on x only -> shared by rows)
  q8_1 activations (GEMV path): per 32 values d8 = amax/127, q8 = round(x/d8),
        ds = (fp16 d8, fp16 d8*sum(q8));  y = a_s*d8*sum(q4*q8) - dmin*m_s*ds.y

q4kt_pack.py / the .cu files are deliberately NOT imported here.
"""
import numpy as np

QK_K = 256
BLK = 144
META = 16
QS = 128
NB = 8          # 16-byte granules per k-block
NSB = 8         # 32-value sub-blocks per k-block
QK8 = 32        # values per q8_1 block


# ===========================================================================
# layout -- write side, from the destination formula
# ===========================================================================
def _sizes(nrows, nkb):
    assert nrows > 0 and nkb > 0
    return nrows * nkb * BLK, 8 * nrows * nkb * META


def pack_ref(raw, nrows, nkb):
    """Q4_K payload -> Q4_K_T payload.  Walks the destination formula.

    For one (kb, g) the 16-byte granules of rows 0..N-1 are contiguous, so a
    single assignment writes that page; the meta pages are laid out the same
    way.  This is the only structural claim of the layout: row is the fast
    index inside a granule page.
    """
    nbytes, qs_sz = _sizes(nrows, nkb)
    src = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8))
    assert src.size == nbytes, (src.size, nbytes)
    blocks = src.reshape(nrows, nkb, BLK)
    out = np.empty(nbytes, dtype=np.uint8)
    for kb in range(nkb):
        for g in range(NB):
            dst = ((kb * NB + g) * nrows) * META
            out[dst:dst + nrows * META] = blocks[:, kb, META + g * META:
                                                 META + (g + 1) * META].reshape(-1)
        dst = qs_sz + (kb * nrows) * META
        out[dst:dst + nrows * META] = blocks[:, kb, :META].reshape(-1)
    return out.tobytes()


def unpack_ref(packed, nrows, nkb):
    """Q4_K_T payload -> Q4_K payload (inverse of pack_ref)."""
    nbytes, qs_sz = _sizes(nrows, nkb)
    src = np.ascontiguousarray(np.frombuffer(packed, dtype=np.uint8))
    assert src.size == nbytes, (src.size, nbytes)
    out = np.empty((nrows, nkb, BLK), dtype=np.uint8)
    for kb in range(nkb):
        for g in range(NB):
            off = ((kb * NB + g) * nrows) * META
            out[:, kb, META + g * META: META + (g + 1) * META] = \
                src[off:off + nrows * META].reshape(nrows, META)
        off = qs_sz + (kb * nrows) * META
        out[:, kb, :META] = src[off:off + nrows * META].reshape(nrows, META)
    return out.tobytes()


# ===========================================================================
# layout -- read side (what the kernel addresses) and the logical decoder
# ===========================================================================
def meta_pack(sc, mn):
    """8 (6-bit scale, 6-bit min) pairs -> the 12 packed bytes of the block.

    get_scale_min_k4(): j<4 uses bytes j and j+4; j>=4 puts sc[j]&0xf and
    m[j]&0xf in byte j+4 and the top two bits in bytes j-4 / j.
    """
    sc = np.asarray(sc, dtype=np.uint8)
    mn = np.asarray(mn, dtype=np.uint8)
    q = np.zeros(sc.shape[:-1] + (12,), dtype=np.uint8)
    for j in range(4):
        q[..., j] = sc[..., j] & 0x3f
        q[..., j + 4] = mn[..., j] & 0x3f
    for j in range(4, 8):
        i = j - 4
        q[..., j + 4] = (sc[..., j] & 0x0f) | ((mn[..., j] & 0x0f) << 4)
        q[..., i] = (q[..., i] & 0x3f) | ((sc[..., j] >> 4) << 6)
        q[..., j] = (q[..., j] & 0x3f) | ((mn[..., j] >> 4) << 6)
    return q


def meta_unpack(q):
    """12 packed bytes -> (sc[8], m[8]) -- get_scale_min_k4() formula."""
    q = np.asarray(q, dtype=np.uint8)
    sc = np.zeros(q.shape[:-1] + (8,), dtype=np.uint8)
    mn = np.zeros(q.shape[:-1] + (8,), dtype=np.uint8)
    for j in range(4):
        sc[..., j] = q[..., j] & 0x3f
        mn[..., j] = q[..., j + 4] & 0x3f
    for j in range(4, 8):
        i = j - 4
        sc[..., j] = (q[..., j + 4] & 0x0f) | ((q[..., i] >> 6) << 4)
        mn[..., j] = (q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4)
    return sc, mn


def _block_meta(blocks):
    """blocks [R,nkb,144] -> d[R,nkb], dmin[R,nkb], sc,mn[R,nkb,8] (float64/int)."""
    d = blocks[:, :, 0:2].copy().view("<f2").astype(np.float64)[..., 0]
    dmin = blocks[:, :, 2:4].copy().view("<f2").astype(np.float64)[..., 0]
    sc, mn = meta_unpack(blocks[:, :, 4:16])
    return d, dmin, sc.astype(np.int64), mn.astype(np.int64)


def nibbles_logical(raw, nrows, nkb):
    """values as stored in the shipped Q4_K block: [R, nkb, 256] nibbles."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nkb, BLK)
    qs = blocks[:, :, META:].reshape(nrows, nkb, 4, 32)
    nib = np.empty((nrows, nkb, QK_K), dtype=np.uint8)
    for c in range(4):
        nib[:, :, 64 * c:64 * c + 32] = qs[:, :, c, :] & 0x0f
        nib[:, :, 64 * c + 32:64 * c + 64] = qs[:, :, c, :] >> 4
    return nib


def decode_logical(raw, nrows, nkb, rows=None):
    """Dequantize the shipped row-major Q4_K payload (independent of the T layout).

    Returns (W [Rs, K] float64, fields dict).  `rows` optionally selects a slice
    of output rows (the payload keeps its full row count).
    """
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nkb, BLK)
    if rows is not None:
        blocks = blocks[rows]
    rs = blocks.shape[0]
    d, dmin, sc, mn = _block_meta(blocks)
    nib = np.empty((rs, nkb, QK_K), dtype=np.uint8)
    qs = blocks[:, :, META:].reshape(rs, nkb, 4, 32)
    for c in range(4):
        nib[:, :, 64 * c:64 * c + 32] = qs[:, :, c, :] & 0x0f
        nib[:, :, 64 * c + 32:64 * c + 64] = qs[:, :, c, :] >> 4
    # per-sub-block a = d*sc, b = dmin*m broadcast over the 32 values
    a = (d[:, :, None] * sc).repeat(32, axis=2)          # [Rs,nkb,256]
    b = (dmin[:, :, None] * mn).repeat(32, axis=2)
    W = a * nib.astype(np.float64) - b
    return W.reshape(rs, nkb * QK_K), dict(d=d, dmin=dmin, sc=sc, mn=mn, nib=nib)


def _packed_parts(packed, nrows, nkb, rows=None):
    """Slice the T payload with the kernel's own index expressions.

    qs plane: granule (kb,g) of row r  -> qsp[kb, g, r, :16]
    meta    : row r of k-block kb      -> mp[kb, r, :16]
    """
    nbytes, qs_sz = _sizes(nrows, nkb)
    src = np.frombuffer(packed, dtype=np.uint8)
    assert src.size >= nbytes, (src.size, nbytes)
    qsp = src[:qs_sz].reshape(nkb, NB, nrows, META)
    mp = src[qs_sz:qs_sz + nrows * nkb * META].reshape(nkb, nrows, META)
    if rows is not None:
        qsp = qsp[:, :, rows, :]
        mp = mp[:, rows, :]
    return qsp, mp


def nibbles_packed(packed, nrows, nkb, rows=None):
    """Nibbles read through the T layout, transposed back to [Rs, nkb, 256].

    The kernel reads granule g = 2c+h as one 16-byte word and maps byte bi:
    low nibble -> 64c + 16h + bi, high nibble -> 64c + 16h + 32 + bi.
    """
    qsp, _ = _packed_parts(packed, nrows, nkb, rows)
    rs = qsp.shape[2]
    nib = np.empty((rs, nkb, QK_K), dtype=np.uint8)
    for c in range(4):
        for h in range(2):
            gran = qsp[:, 2 * c + h, :, :]                # [nkb, Rs, 16]
            base = 64 * c + 16 * h
            nib[:, :, base:base + 16] = np.transpose(gran & 0x0f, (1, 0, 2))
            nib[:, :, base + 32:base + 48] = np.transpose(gran >> 4, (1, 0, 2))
    return nib


def decode_packed(packed, nrows, nkb, rows=None):
    """Dequantize through the T layout: (W, fields) exactly like decode_logical."""
    qsp, mp = _packed_parts(packed, nrows, nkb, rows)
    rs = qsp.shape[2]
    kb_idx = np.arange(nkb)[:, None]
    d = mp[:, :, 0:2].copy().view("<f2").astype(np.float64)[..., 0].T      # [Rs,nkb]
    dmin = mp[:, :, 2:4].copy().view("<f2").astype(np.float64)[..., 0].T
    sc, mn = meta_unpack(mp[:, :, 4:16])                                    # [nkb,Rs,8]
    sc = sc.transpose(1, 0, 2).astype(np.int64)
    mn = mn.transpose(1, 0, 2).astype(np.int64)
    nib = nibbles_packed(packed, nrows, nkb, rows)
    a = (d[:, :, None] * sc).repeat(32, axis=2)
    b = (dmin[:, :, None] * mn).repeat(32, axis=2)
    W = a * nib.astype(np.float64) - b
    return W.reshape(rs, nkb * QK_K), dict(d=d, dmin=dmin, sc=sc, mn=mn, nib=nib,
                                           kb_idx=kb_idx)


# ===========================================================================
# random Q4_K tensors
# ===========================================================================
def make_q4k_bytes(rng, nrows, nkb, *, nib=None, sc=None, mn=None, d=None, dmin=None):
    """Build a valid Q4_K payload ([R,nkb,144]) from (optionally fixed) fields."""
    R = (nrows, nkb)
    if nib is None:
        nib = rng.integers(0, 16, size=R + (QK_K,), dtype=np.uint8)
    if sc is None:
        sc = rng.integers(0, 64, size=R + (NSB,))
    if mn is None:
        mn = rng.integers(0, 64, size=R + (NSB,))
    if d is None:
        d = rng.uniform(2e-4, 5e-3, size=R).astype(np.float16).astype(np.float64)
    if dmin is None:
        dmin = rng.uniform(1e-4, 3e-3, size=R).astype(np.float16).astype(np.float64)
    blocks = np.zeros(R + (BLK,), dtype=np.uint8)
    blocks[..., 0:2] = d.astype(np.float16).view(np.uint8).reshape(R + (2,))
    blocks[..., 2:4] = dmin.astype(np.float16).view(np.uint8).reshape(R + (2,))
    blocks[..., 4:16] = meta_pack(np.asarray(sc, np.uint8), np.asarray(mn, np.uint8))
    qs = blocks[..., META:].reshape(R + (4, 32))
    nib = np.asarray(nib, np.uint8)
    for c in range(4):
        qs[..., c, :] = (nib[..., 64 * c:64 * c + 32] & 0x0f) | \
                        (nib[..., 64 * c + 32:64 * c + 64] << 4)
    return blocks.tobytes(), blocks, dict(nib=nib, sc=np.asarray(sc, np.int64),
                                          mn=np.asarray(mn, np.int64),
                                          d=np.asarray(d, np.float64),
                                          dmin=np.asarray(dmin, np.float64))


# ===========================================================================
# MMV / GEMV math
# ===========================================================================
def y_direct(W, x):
    """y[row,t] = sum_k W[row,k]*x[k,t] in float64 (the definition)."""
    return np.asarray(W, np.float64) @ np.asarray(x, np.float64)


def y_deferred(nib, d, dmin, sc, mn, x):
    """The kernel's decomposition, float64:
       y = sum_s a_s*A_s + b_s*S_s,  a_s = d*sc_s, b_s = -dmin*m_s."""
    R, nkb, _ = nib.shape
    x = np.asarray(x, np.float64)
    T = x.shape[1]
    xs = x.reshape(nkb, NSB, 32, T)
    A = np.einsum("rksj,ksjt->rkst", nib.reshape(R, nkb, NSB, 32).astype(np.float64), xs)
    S = xs.sum(axis=2)                                   # [nkb,NSB,T]
    a = d[:, :, None] * sc
    b = -(dmin[:, :, None] * mn)
    y = np.einsum("rks,rkst->rt", a, A) + np.einsum("rks,kst->rt", b, S)
    return y


def _f32(v):
    return np.float32(v)


def _fma_seq(acc, w, xs):
    """acc += w_i*xs_i for i in order, one fp32 rounding per step.

    w is a 4-bit int and xs is an fp16 value: their product is exact in fp32
    (<=15 significant bits), so np.float32(acc + w*x) is exactly the FMA that
    v_fma_mix_f32 performs (single rounding).  Shapes: acc [R,T], w [R,8], xs [8,T].
    """
    R, T = acc.shape
    for i in range(w.shape[1]):
        prod = _f32(w[:, i:i + 1]) * _f32(xs[i:i + 1, :])
        acc = _f32(acc + prod)
    return acc


def _sum32_shfl(x):
    """S_s exactly like q4kt_fill: 8 values summed pairwise into a lane sum,
    then the four lane sums combined by shfl_xor(1)/(2): ((s0+s1)+(s2+s3)).

    x is [K] or [K,T]; the result is [K/32] or [K/32,T]."""
    v = np.asarray(x, np.float32)
    multi = v.ndim == 2
    if not multi:
        v = v[:, None]
    T = v.shape[1]
    g = v.reshape(-1, 4, 8, T)
    s = (((g[:, :, 0, :] + g[:, :, 1, :]) + (g[:, :, 2, :] + g[:, :, 3, :])) +
         ((g[:, :, 4, :] + g[:, :, 5, :]) + (g[:, :, 6, :] + g[:, :, 7, :])))
    out = ((s[:, 0, :] + s[:, 1, :]) + (s[:, 2, :] + s[:, 3, :]))     # [n,T]
    return out if multi else out[:, 0]


def y_mmv_fp32(nib, d, dmin, sc, mn, x, T, ksplit=1, x_half=True, share_S=True,
               ncols=None, S_fp16=False):
    """Kernel-order fp32 model of mul_mat_vec_q4kt_multi_kernel.

    Per k-block and 64-value chunk C:
        Alo = sum over granules hh=0,1 of the 16 low  nibbles (sub-block 2C)
        Ahi = ...                         high nibbles (sub-block 2C+1)
        acc += a_2C*Alo + b_2C*S_2C ;  acc += a_2C+1*Ahi + b_2C+1*S_2C+1
    A uses fp16(x) (the kernel stages half2), S uses fp32(x) unless S_fp16.
    `ncols` models q4kt_fill: columns >= ncols are staged as zeros, so garbage
    in the tail cannot reach the output.  Returns y [R, T] float32.
    """
    R, nkb, _ = nib.shape
    x = np.asarray(x, np.float32)
    if ncols is not None and x.shape[1] > ncols:
        x = x.copy()
        x[:, ncols:] = 0.0
    xh = x.astype(np.float16).astype(np.float32) if x_half else x
    xS = x.astype(np.float16).astype(np.float32) if S_fp16 else x
    if share_S:
        S = _sum32_shfl(xS).reshape(nkb, NSB, T)                       # [nkb,8,T]
    y = np.zeros((R, T), np.float32)
    ks, kbs = ksplit_slices(nkb, ksplit)
    a_all = (d[:, :, None] * sc).astype(np.float32)
    b_all = (-(dmin[:, :, None] * mn)).astype(np.float32)
    order = [0, 2, 1, 3, 4, 6, 5, 7]      # q4kt_h2 order inside a granule
    for s in range(ks):
        kb0, kb1 = kbs[s]
        acc = np.zeros((R, T), np.float32)
        for kb in range(kb0, kb1):
            # S for this k-block; per-row recomputation must be bit-identical
            S_kb = S[kb] if share_S else _sum32_shfl(xS[kb * QK_K:(kb + 1) * QK_K])
            for C in range(4):
                Alo = np.zeros((R, T), np.float32)
                Ahi = np.zeros((R, T), np.float32)
                for hh in range(2):
                    for wp in range(2):
                        base = 64 * C + 16 * hh + 8 * wp
                        idx = kb * QK_K + base + np.array(order)
                        lo = nib[:, kb, idx - kb * QK_K]
                        hi = nib[:, kb, idx - kb * QK_K + 32]
                        Alo = _fma_seq(Alo, lo, xh[np.ix_(idx, np.arange(T))])
                        Ahi = _fma_seq(Ahi, hi, xh[np.ix_(idx + 32, np.arange(T))])
                for (A, sbi) in ((Alo, 2 * C), (Ahi, 2 * C + 1)):
                    alo = a_all[:, kb, sbi][:, None]
                    blo = b_all[:, kb, sbi][:, None]
                    sk = np.float32(S_kb[sbi])[None, :]
                    t1 = np.float32(blo * sk)
                    t2 = np.float32(alo * A + t1)
                    acc = np.float32(acc + t2)
        y += acc
    return y


def q8_1_quantize(x):
    """ggml quantize_row_q8_1: per 32 values, d = amax/127, q = roundf(x/d),
    ds = (fp16(d), fp16(d*sum(q))).  Returns q int8, d f32, s f32 (half-rounded)."""
    x = np.asarray(x, np.float32)
    assert x.size % QK8 == 0
    xb = x.reshape(-1, QK8)
    amax = np.abs(xb).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.zeros_like(d)
    np.divide(np.float32(1.0), d, out=inv, where=(d != 0))
    v = xb * inv[:, None]
    # roundf: half away from zero (numpy's rint is banker's rounding)
    q = np.copysign(np.floor(np.abs(v) + np.float32(0.5)), v)
    q = np.clip(q, -127, 127).astype(np.int32)
    s = q.sum(axis=1, dtype=np.int64)
    dh = d.astype(np.float16).astype(np.float32)
    sh = (d * s.astype(np.float32)).astype(np.float16).astype(np.float32)
    return q.reshape(-1).astype(np.int8), dh, sh


def y_gemv_q8(nib, d, dmin, sc, mn, x, ds_fp16=True):
    """Kernel-order fp32 model of mul_mat_vec_q4kt_kernel (GEMV, q8_1 path).

    y = sum_s (d*sc_s*(d8*sum q4*q8)) - dmin*m_s*ds.y,   ds.y = d8*sum(q8),
    the min term subtracted once per 32-value sub-block (at granule g even).
    ds is a half2 in block_q8_1, so with ds_fp16 the min term uses fp16(d*sum)
    exactly like the kernel; ds_fp16=False isolates the formula itself.
    """
    R, nkb, _ = nib.shape
    q8, d8, s8 = q8_1_quantize(x)
    if not ds_fp16:
        xb = np.asarray(x, np.float32).reshape(-1, QK8)
        amax = np.abs(xb).max(axis=1)
        d8 = (amax / np.float32(127.0)).astype(np.float32)
        s8 = d8 * q8.reshape(-1, QK8).sum(axis=1, dtype=np.int64).astype(np.float32)
    q8 = q8.astype(np.int64).reshape(nkb, QK_K)
    acc = np.zeros(R, np.float32)
    for kb in range(nkb):
        for g in range(NB):
            c, h = g // 2, g % 2
            off = 64 * c + 16 * h
            sbA, sbB = 2 * c, 2 * c + 1
            dotA = (nib[:, kb, off:off + 16].astype(np.int64) *
                    q8[kb, off:off + 16]).sum(axis=1)
            dotB = (nib[:, kb, off + 32:off + 48].astype(np.int64) *
                    q8[kb, off + 32:off + 48]).sum(axis=1)
            dA, sA = d8[kb * NSB + sbA], s8[kb * NSB + sbA]
            dB, sB = d8[kb * NSB + sbB], s8[kb * NSB + sbB]
            dW, dm = d[:, kb].astype(np.float32), dmin[:, kb].astype(np.float32)
            kA = np.float32(np.float32(np.float32(dW * np.float32(sc[:, kb, sbA])) * dA))
            kB = np.float32(np.float32(np.float32(dW * np.float32(sc[:, kb, sbB])) * dB))
            acc = np.float32(acc + np.float32(kA * dotA.astype(np.float32)))
            acc = np.float32(acc + np.float32(kB * dotB.astype(np.float32)))
            if h == 0:
                # the min of a 32-value sub-block is subtracted once, at g even
                acc = np.float32(acc - np.float32(
                    (dm * np.float32(mn[:, kb, sbA])) * np.float32(sA)))
                acc = np.float32(acc - np.float32(
                    (dm * np.float32(mn[:, kb, sbB])) * np.float32(sB)))
    return acc


def getrows_model(nib, d, dmin, sc, mn, rows, nkb):
    """Mirror of get_rows_q4kt_kernel: one thread t (0..255) per k-block value.

        c = t>>6, w = t&63, b = 32c + (w&31), g = b>>4, bi = b&15
        nibble = byte bi, low if w<32 else high;  sub-block = 2*(g>>1) + (w>=32)

    Returns [R, nkb, 256] float64.  The dequantized values must come out as
    out[:, kb, t] == W[row, kb*256 + t] of the logical decoder.
    """
    rows = np.atleast_1d(np.asarray(rows, dtype=np.int64))
    R = rows.size
    out = np.zeros((R, nkb, 256), dtype=np.float64)
    for t in range(256):
        c, w = t >> 6, t & 63
        b = 32 * c + (w & 31)
        g = b >> 4
        bi = b & 15
        c2, h = g >> 1, g & 1
        plane = 0 if w < 32 else 1
        k = 64 * c2 + 32 * plane + 16 * h + bi
        s = 2 * c2 + plane
        for kb in range(nkb):
            a = d[rows, kb] * sc[rows, kb, s]
            bb = dmin[rows, kb] * mn[rows, kb, s]
            out[:, kb, t] = a * nib[rows, kb, k] - bb
    return out


# ===========================================================================
# launch geometry (transcribed from the launchers)
# ===========================================================================
def ksplit_slices(nkb, ks_request):
    """(ks, [(kb0,kb1), ...]) exactly as the launchers build them:
       kb_per_split = ceil(nkb/ks);  ks = ceil(nkb/kb_per_split)
    The second line is the fix for empty slices."""
    ks_request = max(1, int(ks_request))
    kb_per_split = (nkb + ks_request - 1) // ks_request
    ks = (nkb + kb_per_split - 1) // kb_per_split
    return ks, [(s * kb_per_split, min((s + 1) * kb_per_split, nkb)) for s in range(ks)]


def q8_1_reconstruct(x, ds_fp16=True):
    """x reconstructed from q8_1: q8*d for the stored (fp16) or exact d.

    With ds_fp16=False the scale is the float32 amax/127 used while quantizing;
    with True it is the half2 that block_q8_1 actually stores (ggml's format)."""
    q8, d8, _ = q8_1_quantize(x)
    if not ds_fp16:
        xb = np.asarray(x, np.float32).reshape(-1, QK8)
        d8 = (np.abs(xb).max(axis=1) / np.float32(127.0)).astype(np.float32)
    return q8.astype(np.float64) * d8.repeat(QK8).astype(np.float64)


def row_map(nrows, nw=4, r=1, bx=None):
    """(row, active) for every lane of every (block, warp, r) as the MMV kernel
    computes it: rr = bx*(32*NW*R) + (warp*R + r)*32 + lane; inactive lanes are
    clamped to nrows-1 but never written."""
    if bx is None:
        bx = (nrows + 32 * nw * r - 1) // (32 * nw * r)
    out = []
    for b in range(bx):
        for warp in range(nw):
            for rr in range(r):
                for lane in range(32):
                    v = b * (32 * nw * r) + (warp * r + rr) * 32 + lane
                    act = v < nrows
                    out.append((b, warp, rr, v, act, v if act else nrows - 1))
    return out


def chunk_map(ncols, T):
    """(chunk, j0, t, j) for every column the MMV kernel would compute."""
    nchunks = (ncols + T - 1) // T
    return nchunks, [(c, c * T + t) for c in range(nchunks) for t in range(T)]


def fill_coverage(ncols, T, nkb):
    """Activation slots q4kt_fill stages for one launch, as counts.

    Returns (reads, zeros): `reads` slots with j < ncols are read from global
    memory, `zeros` slots with j >= ncols are written as zeros.  Without the
    `if (j < ncols)` guard the `zeros` slots would become out-of-bounds reads.
    """
    nchunks = (ncols + T - 1) // T
    slots = nchunks * T * nkb * 32
    reads = ncols * nkb * 32
    return reads, slots - reads


# ===========================================================================
# MoE: MUL_MAT_ID
# ===========================================================================
def pack3_ref(raw, n_exp, nrows, nkb):
    """3D [K,N,E] expert tensor -> E independent 2D Q4_K_T matrices, back to back
    (layout "variant A", expert stride = N*nkb*144 B)."""
    stride = nrows * nkb * BLK
    src = np.frombuffer(raw, dtype=np.uint8)
    assert src.size == n_exp * stride, (src.size, n_exp, stride)
    return b"".join(pack_ref(src[e * stride:(e + 1) * stride], nrows, nkb)
                    for e in range(n_exp))


def moe_ref(W, ids, x, ne11):
    """ggml_mul_mat_id contract.
        as [K,N,E], b [K,ne11,T], ids [n_eu,T] -> c [N,n_eu,T]
        c[:,e,t] = as[:,:,ids[e,t]] @ b[:, t*ne11 + (e % ne11), t]
        ids[e,t] == -1 -> c[:,e,t] = 0
    `x` is the flat activation matrix b viewed as [K, T*ne11] (the column
    numbering used by the kernels: it*ne11 + iex % ne11).  The slot column is
    (e % ne11) -- the slot-broadcast rule of the CUDA kernels
    (ggml-cuda.cu: get_rows index i12*ne11 + iex % ne11).
    """
    W = np.asarray(W, np.float64)
    ids = np.asarray(ids, np.int32)
    x = np.asarray(x, np.float64)
    n_eu, n_tok = ids.shape
    N = W.shape[1]
    y = np.zeros((N, n_eu, n_tok), dtype=np.float64)
    for t in range(n_tok):
        for e in range(n_eu):
            eid = int(ids[e, t])
            if eid < 0:
                continue
            col = t * ne11 + (e % ne11)
            y[:, e, t] = W[eid] @ x[:, col]
    return y


def moe_ref_expert_mod(W, ids, x, ne11):
    """The other b-broadcast rule, `expert_id % ne11`, used by ggml-cpu.c
    (i11 = id % ne11).  Only differs from moe_ref when ne11 > 1."""
    W = np.asarray(W, np.float64)
    ids = np.asarray(ids, np.int32)
    x = np.asarray(x, np.float64)
    n_eu, n_tok = ids.shape
    N = W.shape[1]
    y = np.zeros((N, n_eu, n_tok), dtype=np.float64)
    for t in range(n_tok):
        for e in range(n_eu):
            eid = int(ids[e, t])
            if eid < 0:
                continue
            y[:, e, t] = W[eid] @ x[:, t * ne11 + (eid % ne11)]
    return y


def moe_kernel_model(packed, n_exp, nrows, nkb, ids_by_tok, x, ne11,
                     ksplit=1):
    """CPU model of mul_mat_vec_q4kt_moe_kernel.

    col = it*n_eu + iex; e = ids[iex, it]; y column = it*ne11 + iex%ne11;
    dst slot = (it, iex); e < 0 -> zeros.  Weights are read through the expert's
    own 2D Q4_K_T slice (expert_u4 = nb[2]/16, i.e. layout "variant A").
    `ids_by_tok` is [n_tokens][n_eu] (row-major, as the kernel's ids tensor).
    """
    ids = np.asarray(ids_by_tok, np.int32)
    n_tok, n_eu = ids.shape
    x = np.asarray(x, np.float64)
    y = np.zeros((nrows, n_eu, n_tok), dtype=np.float64)
    stride = nrows * nkb * BLK
    Wcache = {}
    for it in range(n_tok):
        for iex in range(n_eu):
            e = int(ids[it, iex])
            if e < 0:
                continue
            if e not in Wcache:
                sl = packed[e * stride:(e + 1) * stride]
                Wcache[e] = decode_packed(sl, nrows, nkb)[0]
            col = it * ne11 + (iex % ne11)
            y[:, iex, it] = Wcache[e] @ x[:, col]
    return y


# ===========================================================================
# small helpers used by the driver
# ===========================================================================
def rel_fro(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / nb) if nb else float(np.linalg.norm(a - b))


def fp16r(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)
