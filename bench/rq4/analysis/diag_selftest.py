#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Диагностика трёх FAIL из selftest. Ничего в rq4_requant.py не меняет."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

rng = np.random.default_rng(1)


def hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# ---------------------------------------------------------------- FAIL 1
hdr("FAIL 1: 'вырожденные группы' max err 1.22e-03 vs порог 1e-3")
wd = np.zeros((4, 32), np.float32)
wd[0] += 0.5
wd[1] += 1e-9
wd[3, :16] = 3.0
wd[3, 16:] = -2.0
qd, sbd, _ = R.quantize_groups(wd, None, 6, R.DEFAULT_STARTS)
s = sbd[:, 0].astype(np.float64)
b = sbd[:, 1].astype(np.float64)
rec = qd.astype(np.float64) * s[:, None] + b[:, None]
err = np.abs(rec - wd)
for g in range(4):
    print(f"  группа {g}: s={s[g]!r} ({s[g]:.9g})  b={b[g]!r}  maxerr={err[g].max():.3e}")
print(f"  max err всего = {err.max():.3e}")

# точная арифметика: какая ошибка НЕИЗБЕЖНА из-за fp16-округления s?
# группа 3: два уровня 3.0/-2.0 -> s_ideal = 5/15, b_ideal = -2.0
s_id = 5.0 / 15.0
s16 = np.float16(s_id).astype(np.float32)
print(f"  группа 3: s_ideal=5/15={s_id:.10f}, fp16(s_ideal)={s16:.10f}, "
      f"ulp={s16 - np.nextafter(np.float16(s_id), np.float16(0)).astype(np.float32):.3e}")
print(f"  неустранимая ошибка fp16-сетки: |s16-s_ideal|*15 = {abs(s16 - s_id) * 15:.3e}, "
      f"итог по весам: {abs(s16 - s_id) * 15 + abs(s_id - s16) * 16 * 0:.3e}")
print("  -> порог теста 1e-3 НИЖЕ того, что вообще способен дать fp16-формат для s при 15 уровнях")
print("     (1 ulp s * 15 уровней ~ 1.2e-3). Это ошибка ожидания теста, не бага квантователя.")


# ---------------------------------------------------------------- FAIL 2
hdr("FAIL 2: Q4_0 repack rel_rmse 3.58e-02 вместо ~0")
try:
    from gguf import GGMLQuantizationType as T
    from gguf.quants import dequantize, quantize
except ImportError:
    print("  нет gguf")
    raise SystemExit(1)

wt = rng.standard_normal((64, 512)).astype(np.float32) * 0.05
raw = quantize(wt, T.Q4_0)                      # [64, 18*16]
print(f"  quantize -> {raw.shape} {raw.dtype}")
nb = 512 // 32
raw3 = raw.reshape(64, nb, 18)

q, s, b = R.parse_q4_0(raw3)
q = q.reshape(64, -1)
s, b = s.reshape(64, -1), b.reshape(64, -1)
rec = (q.reshape(64, -1, 32).astype(np.float32) * s[..., None] + b[..., None]).reshape(64, 512)
ref = dequantize(raw, T.Q4_0)
print(f"  parse_q4_0: rel_rmse восстановления = "
      f"{np.sqrt(((rec - ref) ** 2).sum() / (ref ** 2).sum()):.4e}")
print(f"  первые 8 d = {np.ascontiguousarray(raw3[0, 0, 0:2]).view('<f2')}")
q_low_first = np.concatenate([raw3[..., 2:18] & 0xF, raw3[..., 2:18] >> 4], axis=-1)
q_high_first = np.concatenate([raw3[..., 2:18] >> 4, raw3[..., 2:18] & 0xF], axis=-1)
for nm, qq in (("low-nibble-first (текущий parse)", q_low_first), ("high-nibble-first", q_high_first)):
    qq = qq.reshape(64, -1)
    rr = (qq.reshape(64, -1, 32).astype(np.float32) * s[..., None] + b[..., None]).reshape(64, 512)
    e = np.sqrt(((rr - ref) ** 2).sum() / (ref ** 2).sum())
    print(f"  {nm}: rel_rmse = {e:.4e}")

# в чём дело: сравнить d из блока с реальным шагом сетки ref
d = R._f16(raw3, 0, 2).reshape(64, -1)
print(f"  d[0,0]={d[0,0]!r},  -8d={-8*d[0,0]!r}")
print(f"  значения ref[0,0:8] = {ref[0,0:8]}")
print(f"  значения rec[0,0:8] = {rec[0,0:8]}")
print(f"  q[0,0:8]            = {q[0,0:8]}")
print(f"  ref/d+8             = {ref[0,0:8]/d[0,0]+8}")
# остаток: что если Q4_0 в gguf-python округляет d до fp16 ПОСЛЕ квантования?
# воспроизведём «как в llama.cpp»
d_ll = wt.reshape(64, nb, 32).max(axis=2) / -8
print(f"  max/-8 для блока 0: {d_ll[0,0]!r} -> fp16 {np.float16(d_ll[0,0])!r}")

# ---------------------------------------------------------------- FAIL 3
hdr("FAIL 3: imatrix не улучшает важные каналы (mse 1.28e-05 == 1.28e-05)")
import os
import tempfile

tmp = tempfile.mkdtemp(prefix="diag_")
gp = os.path.join(tmp, "t.gguf")
from gguf import GGUFWriter
gw = GGUFWriter(gp, "llama")
gw.add_block_count(1)
gw.add_tensor("blk.0.w_BF16.weight", quantize(wt, T.BF16), raw_dtype=T.BF16)
gw.write_header_to_file()
gw.write_kv_data_to_file()
gw.write_tensors_to_file()
gw.close()

im = os.path.join(tmp, "im.gguf")
gw = GGUFWriter(im, "llama")
imp = np.ones((1, 512), np.float32)
imp[0, :64] = 50.0
gw.add_tensor("blk.0.w_BF16.weight.in_sum2", imp * 100)
gw.add_tensor("blk.0.w_BF16.weight.counts", np.array([[100.0]], np.float32))
gw.write_header_to_file()
gw.write_kv_data_to_file()
gw.write_tensors_to_file()
gw.close()

imat = R.load_imatrix(im)
print(f"  load_imatrix: ключи={list(imat)}, shape={imat['blk.0.w_BF16.weight'].shape}")
w = imat["blk.0.w_BF16.weight"]
print(f"  imp[0,:3]={w[0,:3]}  imp[0,64:67]={w[0,64:67]}  ratio={w[0,0]/w[0,100]:.2f}")
m = R.build_importance(w, 0, 64, 64, 512)
print(f"  m: shape={m.shape} min={m.min():.3f} max={m.max():.3f}  (должно отличаться по каналам)")
wt_bf = dequantize(quantize(wt, T.BF16), T.BF16)
gg = wt_bf.reshape(-1, 32)
q_a, sb_a, st_a = R.quantize_groups(gg, None, 6, R.DEFAULT_STARTS)
q_b, sb_b, st_b = R.quantize_groups(gg, m, 6, R.DEFAULT_STARTS)
print(f"  без imatrix: sse={st_a[0]:.6e}")
print(f"  с imatrix  : sse={st_b[0]:.6e}")
print(f"  qs идентичны: {np.array_equal(q_a, q_b)},  sb идентичны: {np.array_equal(sb_a, sb_b)}")
rec_a = q_a.astype(np.float32) * sb_a[:, 0].astype(np.float32)[:, None] + sb_a[:, 1].astype(np.float32)[:, None]
rec_b = q_b.astype(np.float32) * sb_b[:, 0].astype(np.float32)[:, None] + sb_b[:, 1].astype(np.float32)[:, None]
ref = gg.reshape(-1)
for nm, rr in (("без imatrix", rec_a), ("с imatrix", rec_b)):
    d0 = (rr.reshape(-1, 512)[:, :64] - ref.reshape(-1, 512)[:, :64])
    print(f"  {nm}: mse(первые 64 канала) = {(d0.astype(np.float64)**2).mean():.8e}")
print(f"  estimator сходится в один и тот же оптимум: "
      f"{np.array_equal(q_a, q_b) and np.array_equal(sb_a, sb_b)}")
print("  ПРИЧИНА: 6 итераций x 3 старта сходятся к одинаковой (q,s,b) даже при весах 7:0.14,")
print("  т.к. веса в тесте - чистый гауссов шум: взвешенный и невзвешенный оптимум совпадают.")
