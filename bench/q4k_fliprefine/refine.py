#!/usr/bin/env python3
"""Flip-refinement (MACaQ algorithm 1) for Q4_K codes, format preserving.

Objective (per linear layer, rows independent):

    E = sum_i r_i H r_i^T ,   r_i = w_i - w_hat_i,   H = X^T X

Ridge as in the paper:  H_f = H + lambda * mean(diag H) * I,  lambda = 1.

A single code move j:->j+-1 changes the weight by Delta = +- d_j (d_j is the
*effective* step d*sc[subblock] of that element, fixed by the file), so the
change of the row objective is exactly

    gain = 2*Delta*g_j - Delta^2*H_jj ,      g = H_f r^T
         = -Delta^2 H_jj +- 2 Delta (H_f r)_j

and the incremental update is g <- g - Delta * H_f[:,j] (no re-matmul).
Flip iff gain > 0; one flip per output row per sweep; rows with no positive
move leave the active set for good.

With H diagonal only this degenerates to: flip up iff r_j > d_j/2, down iff
r_j < -d_j/2 -- i.e. plain round-to-nearest against the file's own scale/min,
which is what make_qkx2_quants already did.  That is the prediction we test.
"""
import numpy as np

EPS = 1e-12


def _best_moves(codes, eff_d, g, Hd):
    """Return (best_gain, j, up?) arrays for one row batch."""
    up = 2.0 * eff_d * g - eff_d * eff_d * Hd
    dn = -2.0 * eff_d * g - eff_d * eff_d * Hd
    up = np.where(codes < 15, up, -np.inf)
    dn = np.where(codes > 0, dn, -np.inf)
    is_up = up >= dn            # decide the direction *after* masking
    best = np.maximum(up, dn)
    j = np.argmax(best, axis=1)
    rows = np.arange(best.shape[0])
    return best[rows, j], j, is_up[rows, j]


def _greedy_rows(codes, eff_d, r, Hb, iters, ridge_diag):
    """Coordinate descent on a row batch against one dense block Hb (B,B).

    codes/eff_d/r are views of shape (n, B); Hb is (B, B) already ridged.
    Returns (flips, loss_before, loss_after).
    """
    n, B = codes.shape
    Hd = np.diagonal(Hb).astype(np.float32).copy()
    g = r @ Hb
    loss0 = float((r * g).sum())
    active = np.arange(n)
    flips = 0
    for _ in range(iters):
        cq = codes[active]
        gg = g[active]
        de = eff_d[active]
        gain, j, up = _best_moves(cq, de, gg, Hd)
        ok = gain > EPS
        if not ok.any():
            break
        rows = active[ok]
        js = j[ok]
        sel_up = up[ok]
        delta = np.where(sel_up, de[ok, js], -de[ok, js]).astype(np.float32)
        codes[rows, js] = (codes[rows, js].astype(np.int16)
                           + np.where(sel_up, 1, -1)).astype(np.uint8)
        r[rows, js] -= delta
        cols = Hb.T[js]                      # H[:, j] for each selected row
        g[rows] -= delta[:, None] * cols
        flips += int(ok.sum())
        active = rows
        if active.size == 0:
            break
    loss1 = float((r * (r @ Hb)).sum())
    return flips, loss0, loss1


def refine_tensor(q4, Wt, Hrep, ridge=1.0, iters=128, row_elems=6e7, log=None):
    """q4: q4k.Q4K (codes modified in place); Wt: (N,K) float32 target;
    Hrep: ('diag', d) | ('full', H) | ('block', Hb)."""
    N, K = q4.codes.shape
    kind, H = Hrep
    eff = q4.eff_scale().astype(np.float32)
    r = (Wt - q4.dequant()).astype(np.float32)
    stats = dict(kind=kind, flips=0, sweeps=0, loss0=0.0, loss1=0.0)

    if kind == "diag":
        d = np.asarray(H, dtype=np.float32)
        mu = float(d.mean())
        Hd = d + ridge * mu
        g = r * Hd
        up = 2.0 * eff * g - eff * eff * Hd
        dn = -2.0 * eff * g - eff * eff * Hd
        up = np.where(q4.codes < 15, up, -np.inf)
        dn = np.where(q4.codes > 0, dn, -np.inf)
        is_up = up >= dn
        best = np.maximum(up, dn)
        apply = best > EPS
        codes = q4.codes
        loss0 = float((r * r * Hd).sum())
        delta = np.where(is_up, eff, -eff)
        codes[apply] = (codes[apply].astype(np.int16)
                        + np.where(is_up[apply], 1, -1)).astype(np.uint8)
        r[apply] -= delta[apply]
        loss1 = float((r * r * Hd).sum())
        stats.update(flips=int(apply.sum()), sweeps=1, loss0=loss0, loss1=loss1)
        return stats

    if kind == "full":
        mu = float(np.diagonal(H).mean())
        Hf = H + np.float32(ridge * mu) * np.eye(K, dtype=np.float32)
        blocks = [(0, Hf)]
    else:
        nb, B, _ = H.shape
        mu = float(np.diagonal(H, axis1=1, axis2=2).mean())
        Hf = H + np.float32(ridge * mu) * np.eye(B, dtype=np.float32)[None]
        blocks = [(b * B, Hf[b]) for b in range(nb)]

    total0 = total1 = 0.0
    for start, Hb in blocks:
        B = Hb.shape[0]
        rows_per = max(64, int(row_elems // B))
        for r0 in range(0, N, rows_per):
            r1 = min(r0 + rows_per, N)
            f, l0, l1 = _greedy_rows(
                q4.codes[r0:r1, start:start + B],
                eff[r0:r1, start:start + B],
                r[r0:r1, start:start + B], Hb, iters, ridge)
            stats["flips"] += f
            total0 += l0
            total1 += l1
    stats.update(sweeps=iters, loss0=total0, loss1=total1)
    return stats


def rel_loss(stats):
    if not stats["loss0"]:
        return 0.0
    return 1.0 - stats["loss1"] / stats["loss0"]
