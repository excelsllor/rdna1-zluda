#!/usr/bin/env python3
"""Smoke test for ha_lib: orthogonality, quantiser parity with the old code, timing."""
import time
import numpy as np
import ha_lib as H
import fcommon as F
import qb_lib as Q

t0 = time.time()
w = H.load("q", "model.layers.10.mlp.gate_proj.weight", 256)
print("loaded", w.shape, f"{time.time()-t0:.1f}s")

# 1) rotation exactness
K = w.shape[1]
Xh = H.fwht_block(w, 128)
d = H.signs(3, K)
p = H.perm(3, K)
Y = H.rotate(Xh, d, p)
# inverse: undo perm, undo signs, H again
Z = H.fwht_block(Y[:, np.argsort(p)] * d, 128)
err = np.abs(Z - w).max() / np.abs(w).max()
print("orthogonality err", err)
assert err < 1e-5

# 2) 4-bit asym parity
t1 = time.time()
sse, rel, sd, bd, q, num, den = H.qasym(w, 4, iters=3, starts=1)
rel3 = H.qasym(w, 4, iters=4, starts=3)[1]
r_old = F.q_asym(w.reshape(-1, 32), 4)[0]
print(f"4bit none: fast1 {rel:.6f}  3start {rel3:.6f}  fcommon {r_old:.6f}  "
      f"({time.time()-t1:.2f}s)")

t1 = time.time()
Y = H.rotate(Xh, d, p)
r_rot = H.qasym(Y, 4, 3, 1)[1]
print(f"4bit rot : {r_rot:.6f}  quant time {(time.time()-t1):.3f}s")

# 3) centre parity with qb_lib.run_scheme
wg = np.ascontiguousarray(w.reshape(-1, 32))
t1 = time.time()
r1 = Q.run_scheme(wg, bits_s=6, bits_b=6, center=7.5, q_recompute=True, b_mag=False)
r2 = H.q_center(wg, mode="code6", mu_mode=7.5, s_bits=6, c_bits=6)
print(f"center 6+6: qb_lib {r1['rel']:.5e} (bpw {r1['bpw']:.4f})  "
      f"mine {r2['rel']:.5e} (bpw {r2['bpw']:.4f})  ({time.time()-t1:.2f}s)")
r3 = Q.run_scheme(wg, bits_s=6, bits_b=6, center="mean", q_recompute=True, b_mag=False)
r4 = H.q_center(wg, mode="mean", mu_mode="mean", s_bits=6, c_bits=6)
print(f"mean 6+6:   qb_lib {r3['rel']:.5e}  mine {r4['rel']:.5e}")
r5 = H.q_center(wg, mode="shared", s_bits=6)
print(f"shared c/SB: rel {r5['rel']:.5e}  bpw {r5['bpw']:.4f}")
r6 = H.q_center(wg, mode="cb", s_bits=8, tbits=4, n_weights=w.size)
print(f"cb16 s8:     rel {r6['rel']:.5e}  bpw {r6['bpw']:.4f}")
r7 = H.q_center(wg, mode="cb", s_bits=7, tbits=4, n_weights=w.size)
print(f"cb16 s7:     rel {r7['rel']:.5e}  bpw {r7['bpw']:.4f}")
print("total", f"{time.time()-t0:.1f}s")
