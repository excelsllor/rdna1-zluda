#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Прогон selftest с сохранением temp-каталога + точечный разбор FAIL 2 (Q4_0) и FAIL 3 (imatrix).

Запуск: py -3.11 bench/rq4/analysis/diag_selftest_keep.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

KEEP = HERE / "_selftest_tmp"


def main():
    import json  # noqa: F401
    from gguf import GGMLQuantizationType as T
    from gguf import GGUFReader
    from gguf.quants import dequantize

    KEEP.mkdir(exist_ok=True)
    real_rmtree = shutil.rmtree
    last = {}

    def fake_rmtree(p, *a, **kw):
        last["dir"] = p
        dst = KEEP / Path(p).name
        if dst.exists():
            real_rmtree(dst, ignore_errors=True)
        try:
            shutil.copytree(p, dst)
        except Exception as e:
            print("copy failed:", e)
        print(f"[diag] temp сохранён в {dst}")

    R.shutil.rmtree = fake_rmtree
    rc = R.selftest()
    print(f"\n[diag] selftest rc={rc}")

    d = Path(last["dir"])
    gp = d / "t.gguf"
    print(f"\n[diag] разбор {gp}")
    rd = GGUFReader(str(gp), "r")
    for t in rd.tensors:
        print(f"  {t.name:28s} type={t.tensor_type.name:6s} shape={t.shape.tolist()} "
              f"data={t.data.shape} {t.data.dtype}")

    k, nrows = 512, 64
    tq = next(t for t in rd.tensors if t.name == "blk.0.w_Q4_0.weight")
    raw2 = tq.data.reshape(nrows, -1)
    print(f"\n  Q4_0 raw2 {raw2.shape}, байт на строку {raw2.shape[1]} (ожидается {k // 32 * 18})")
    raw3 = raw2.reshape(nrows, k // 32, 18)
    q, s, b = R.parse_q4_0(raw3)
    q = q.reshape(nrows, -1)
    rec = (q.reshape(nrows, -1, 32).astype(np.float32) * s.reshape(nrows, -1)[..., None]
           + b.reshape(nrows, -1)[..., None]).reshape(nrows, k)
    ref = np.ascontiguousarray(dequantize(raw2, T.Q4_0)).astype(np.float32).reshape(nrows, k)
    print(f"  parse vs dequantize(gguf): rel_rmse="
          f"{np.sqrt(((rec - ref) ** 2).sum() / (ref ** 2).sum()):.4e}")

    srcs, meta, naming, _ = R.open_source(gp)
    ts = {x.name: x for x in srcs}
    t = ts["blk.0.w_Q4_0.weight"]
    w = t.rows(0, nrows)
    q2, s2, b2 = t.repack(0, nrows)
    q2f, sb2, nfix = R.finish_repack(q2, s2, b2, 6, R.DEFAULT_STARTS)
    rec2 = (q2f.astype(np.float32) * sb2[:, 0].astype(np.float32)[:, None]
            + sb2[:, 1].astype(np.float32)[:, None]).reshape(nrows, k)
    print(f"  repack()+finish_repack rel_rmse={np.sqrt(((w - rec2) ** 2).sum() / (w ** 2).sum()):.4e}"
          f"  (regrouped={nfix})")
    rec3 = (q2.reshape(nrows, -1, 32).astype(np.float32) * s2.reshape(nrows, -1)[..., None]
            + b2.reshape(nrows, -1)[..., None]).reshape(nrows, k)
    print(f"  repack() без finish_repack rel_rmse="
          f"{np.sqrt(((w - rec3) ** 2).sum() / (w ** 2).sum()):.4e}")
    s16 = s2.astype(np.float16).astype(np.float32)
    b16 = b2.astype(np.float16).astype(np.float32)
    print(f"  s: min={s2.min():.4e} max={s2.max():.4e}; s < 2^-14: {(s2 < R.MIN_S).sum()}/{s2.size}")
    print(f"  s16 изменённых групп: {(s16 != s2).sum()}, b16 изменённых: {(b16 != b2).sum()}")
    bad = ~(s16 >= R.MIN_S)
    print(f"  групп с s16 < 2^-14: {bad.sum()}")
    for i in np.nonzero(bad.ravel())[0][:5]:
        r, g = divmod(int(i), k // 32)
        print(f"    строка {r} группа {g}: s={s2.ravel()[i]!r} -> fp16 {np.float16(s2.ravel()[i])!r}")
    # кто именно отличается: сравним |w| и d в этих блоках
    print(f"  репакованные s: первые 4 = {s2.reshape(nrows, -1)[0, :4]}, "
          f"d из блоков = {R._f16(raw3, 0, 2).reshape(nrows, -1)[0, :4]}")

    # ---------------- корневая причина: знак d в Q4_0
    print("\n[diag] FAIL 2a: знак d в Q4_0 (llama.cpp пишет d = max/-8, т.е. d < 0 у ~половины блоков)")
    d_all = R._f16(raw3, 0, 2).reshape(nrows, -1)
    neg = d_all < 0
    print(f"  блоков с d<0: {neg.sum()}/{d_all.size} ({100 * neg.mean():.1f}%)")
    s_blk = s2.reshape(nrows, -1)
    exact_mask = np.ones_like(w, dtype=bool).reshape(nrows, -1, 32)
    for gi in range(d_all.shape[1]):
        pass
    # ошибка по группам, отдельно для d>0 и d<0
    err_g = np.abs(w - rec3).reshape(nrows, -1, 32).max(axis=2)
    print(f"  max|err| на группах с d>0: {err_g[~neg].max():.3e}  (всего {int((~neg).sum())} групп)")
    print(f"  max|err| на группах с d<0: {err_g[neg].max():.3e}  (всего {int(neg.sum())} групп)")
    print(f"  s<0 на группах с d<0: {(s_blk[neg] < 0).sum()}/{int(neg.sum())}  -> "
          f"finish_repack их ПЕРЕКВАНТУЕТ (теряет точность)")
    # показываем, что репак был бы точным, если разрешить отрицательный s
    wbb = b2.reshape(nrows, -1)[..., None]
    rec_exact = rec3
    print(f"  если просто НЕ трогать s,b (даже при s<0): rel_rmse="
          f"{np.sqrt(((w - rec_exact) ** 2).sum() / (w ** 2).sum()):.4e} <- точный репак")
    print("  => баг скрипта (не теста): инвариант 's >= 2^-14' отбрасывает корректные s<0;")
    print("     лечится либо разрешением отрицательного s (|s|>=2^-14), либо q->15-q при b=0/8|d|.")

    print("\n[diag] FAIL 2b: точный репак Q4_1/Q4_K из того же файла")
    for nm in ("blk.0.w_Q4_1.weight", "blk.0.w_Q4_K.weight"):
        t = ts[nm]
        w = t.rows(0, nrows)
        qq, ss, bb = t.repack(0, nrows)
        qf, sbf, fx = R.finish_repack(qq, ss, bb, 6, R.DEFAULT_STARTS)
        r = (qf.astype(np.float32) * sbf[:, 0].astype(np.float32)[:, None]
             + sbf[:, 1].astype(np.float32)[:, None]).reshape(nrows, k)
        print(f"  {nm}: rel_rmse={np.sqrt(((w - r) ** 2).sum() / (w ** 2).sum()):.4e} regrouped={fx}")

    print("\n[diag] FAIL 3: взвешенный vs невзвешенный fit")
    imat = R.load_imatrix(str(d / "im.gguf"))
    wv = imat["blk.0.w_BF16.weight"]
    m = R.build_importance(wv, 0, 64, 64, 512)
    refb = ts["blk.0.w_BF16.weight"].rows(0, 64).reshape(-1, 32)
    qa, sba, _ = R.quantize_groups(refb, None, 6, R.DEFAULT_STARTS)
    qb, sbb, _ = R.quantize_groups(refb, m, 6, R.DEFAULT_STARTS)

    def sse(qq, ss, mm=None):
        r = qq.astype(np.float32) * ss[:, 0].astype(np.float32)[:, None] + ss[:, 1].astype(np.float32)[:, None]
        e = (refb - r) ** 2
        return float((e if mm is None else e * mm).sum())

    for nm, qq, ss in (("unweighted fit", qa, sba), ("weighted fit", qb, sbb)):
        print(f"  {nm}: weighted sse={sse(qq, ss, m):.8e}  unweighted sse={sse(qq, ss):.8e}")
    print(f"  qs идентичны: {np.array_equal(qa, qb)}; sb идентичны: {np.array_equal(sba, sbb)}")
    print("  -> imatrix влияет только на (s,b), не на q (округление поэлементное и незавешенное);")
    print("     на iid-гауссе выигрыш ~0, поэтому тест 'e_i < e_u' меряет шум, а не эффект.")

    # почему ровно 0: важность в тесте постоянна ВНУТРИ группы из 32
    mg = m[:, 0]
    print(f"  m по группам (первые 20): {np.round(m[:, 0], 3)[:20]}")
    const_in_group = all(np.all(m[g] == m[g, 0]) for g in range(m.shape[0]))
    print(f"  важность постоянна внутри каждой группы: {const_in_group}  <- поэтому веса сокращаются")
    print("  проверка: важность, МЕНЯЮЩАЯСЯ внутри группы (imp[::2]=50), должна дать эффект")
    imp2 = np.ones((1, 512), np.float32)
    imp2[0, ::2] = 50.0
    m2 = R.build_importance(imp2, 0, 64, 64, 512)
    qc, sbc, _ = R.quantize_groups(refb, m2, 6, R.DEFAULT_STARTS)
    print(f"    unweighted sse={sse(qa, sba):.8e}  weighted(alt) sse={sse(qc, sbc, m2):.8e}  "
          f"улучшение={1 - sse(qc, sbc, m2) / sse(qa, sba, m2):.3%}")


if __name__ == "__main__":
    main()
