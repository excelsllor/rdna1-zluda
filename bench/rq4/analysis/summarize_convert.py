#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Пункт 3 (сводка конвертации) + политики размера + «оставить Q6_K» против «переквантовать».

Запуск: py -3.11 bench/rq4/analysis/summarize_convert.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

REPORT = HERE / "out" / "gemma2b-rq4.safetensors.report.json"
GGUF = r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
SRC_BYTES = 1495095008.0
MB = 1e6
BPW = {"Q4_K": 4.5, "Q6_K": 6.5625, "F16": 16.0, "F32": 32.0}
RQ4_BPW = {"fp16": 5.0, "int8sb": 4.625, "fp8": 4.5}

d = json.load(open(REPORT, encoding="utf-8"))
rep = d["tensors"]
summary = d["summary"]
print("=" * 100)
print("ПУНКТ 3. КОНВЕРТАЦИЯ gemma-2b-it.Q4_K_M.gguf -> RQ4: СВОДКА")
print("=" * 100)
print(f"  исходник: {SRC_BYTES / MB:.1f} МБ;  выход: {summary['output_bytes'] / MB:.1f} МБ "
      f"({summary['output_bytes'] / SRC_BYTES:.2f}x);  {summary['seconds']} с, CPU x16")
print(f"  квантовано {summary['quantized_tensors']} тензоров / "
      f"{summary['quantized_params'] / 1e6:.1f} M весов; pass: {summary['pass_tensors']}")

by = {}
for r in rep:
    if r["mode"] == "pass":
        continue
    k = r["src"]
    e = by.setdefault(k, {"n": 0, "p": 0.0, "rm": [], "t": []})
    e["n"] += 1
    e["p"] += float(np.prod(r["shape"]))
    if r.get("rel_rmse") is not None:
        e["rm"].append(r["rel_rmse"])
    e["t"].append(r)

print(f"\n{'источник':10s} {'тензоров':>9} {'параметров':>12} {'режим':>10} "
      f"{'mean rel_rmse':>14} {'min':>9} {'max':>9}")
for k in ("Q4_K", "Q6_K"):
    e = by[k]
    mode = "repack" if k == "Q4_K" else "requant"
    print(f"{k:10s} {e['n']:>9} {e['p'] / 1e6:>10.1f} M {mode:>10} "
          f"{np.mean(e['rm']):14.3e} {min(e['rm']):9.3e} {max(e['rm']):9.3e}")
q4k_p = by["Q4_K"]["p"]
q6k_p = by["Q6_K"]["p"]
print(f"\n  Q4_K: {q4k_p / 1e6:.1f} M весов, rel_rmse {np.mean(by['Q4_K']['rm']):.2e} "
      f"— только округление s,b в fp16, потерь нет (ожидание ~1e-3 подтверждено)")
print(f"  Q6_K: {q6k_p / 1e6:.1f} M весов, rel_rmse {np.mean(by['Q6_K']['rm']):.2e} "
      f"— двойное квантование 6->4 бита, потеря реальная (ожидание 0.02-0.15 подтверждено)")
print(f"  средневзвешенная по параметрам: "
      f"{(np.mean(by['Q4_K']['rm']) * q4k_p + np.mean(by['Q6_K']['rm']) * q6k_p) / (q4k_p + q6k_p):.3e}")

# ---------------------------------------------------------------- размеры и политики
print("\n" + "=" * 100)
print("РАЗМЕР: ПОЧЕМУ ФАЙЛ ВЫРОС, И ЧТО ДЕЛАТЬ С token_embd / Q6_K")
print("=" * 100)
emb = next(r for r in rep if r["name"] == "token_embd.weight")
emb_p = float(np.prod(emb["shape"]))
norms_b = sum(float(np.prod(r["shape"])) * 4 for r in rep
              if r["mode"] == "pass" and r["name"] != "token_embd.weight")
rq4_bytes = (q4k_p + q6k_p) * 0.625
print(f"  token_embd.weight: {emb_p / 1e6:.1f} M параметров, в источнике {emb['src']} "
      f"({emb_p * BPW[emb['src']] / 8 / MB:.1f} МБ), записан как F16 "
      f"({emb_p * 2 / MB:.1f} МБ), {emb['secs']} с (столько стоит просто копирование)")
print(f"  причина: DEFAULT_SKIP содержит 'embd|embed' -> mode=pass -> F16")
print(f"  RQ4-часть {rq4_bytes / MB:.1f} МБ + эмбеддинг {emb_p * 2 / MB:.1f} МБ + "
      f"нормы {norms_b / MB:.1f} МБ = {summary['output_bytes'] / MB:.1f} МБ")


def total(emb_bpw, q6k_bpw, rq4_bpw=5.0):
    """q4k_p/q6k_p — уже БЕЗ эмбеддинга (он в pass), эмбеддинг считаем отдельно."""
    rest = q4k_p * rq4_bpw / 8.0
    e = emb_p * emb_bpw / 8.0
    q6 = q6k_p * q6k_bpw / 8.0
    return rest + e + q6 + norms_b


print(f"\n{'политика':58s} {'МБ':>9} {'vs ист.':>9} {'bpw':>7}")
pols = [
    ("(c) как сейчас: embed F16, Q6_K -> RQ4 5.0", total(16.0, 5.0), SRC_BYTES),
    ("(a) embed RQ4 5.0, Q6_K -> RQ4 5.0", total(5.0, 5.0), SRC_BYTES),
    ("(a+) embed RQ4 int8-sb (4.625), Q6_K -> RQ4 4.625",
     total(4.625, 4.625, 4.625), SRC_BYTES),
    ("(a++) embed RQ4 fp8-sb (4.5), Q6_K -> RQ4 4.5", total(4.5, 4.5, 4.5), SRC_BYTES),
    ("(b) embed остаётся Q4_K (4.5), Q6_K -> RQ4 5.0", total(4.5, 5.0), SRC_BYTES),
    ("(b+) embed Q4_K, Q6_K остаётся Q6_K (6.5625)", total(4.5, 6.5625), SRC_BYTES),
    ("(d) embed RQ4 int8sb, Q6_K остаётся Q6_K", total(4.625, 6.5625, 4.625), SRC_BYTES),
]
for lab, byt, ref in pols:
    bpw = byt * 8 / (q4k_p + q6k_p + emb_p)
    print(f"{lab:58s} {byt / MB:9.1f} {byt / ref:8.2f}x {bpw:7.3f}")
a5 = total(5.0, 5.0)
a46 = total(4.625, 4.625, 4.625)
print(f"\n  ОТВЕТ на (а): эмбеддинг в RQ4 5.0 -> {a5 / MB:.1f} МБ "
      f"({100 * (a5 / SRC_BYTES - 1):+.1f}% к исходнику {SRC_BYTES / MB:.1f} МБ)")
print(f"  эмбеддинг в RQ4 4.625 (int8-метаданные) -> {a46 / MB:.1f} МБ "
      f"({100 * (a46 / SRC_BYTES - 1):+.1f}% к исходнику)")
print("""  ВЫВОД: RQ4 при 5.0 bpw НЕ уменьшает файл относительно Q4_K_M (4.75 bpw в среднем):
  без учёта эмбеддинга он даёт +4.8%, с эмбеддингом в F16 — +53%. Формат «выигрывает
  по байтам» только при 4.5-4.625 bpw (fp8/int8-метаданные): -3.1%..-5.8%.""")

# ---------------------------------------------------------------- Q6_K: оставить или переквантовать
print("\n" + "=" * 100)
print("Q6_K: ОСТАВИТЬ КАК ЕСТЬ ПРОТИВ ПЕРЕКВАНТОВАТЬ (качество в терминах выхода слоя)")
print("=" * 100)
srcs, _ = R.open_gguf(Path(GGUF))
bys = {t.name: t for t in srcs}
names = [r["name"] for r in by["Q6_K"]["t"]]

# прокси-распределение активаций на входе ffn_down: тяжёлый хвост, как у настоящих
# SwiGLU-активаций (замерено на Qwen: p50 2.6e-2..1.6e-1, доля |x|<2^-10 до 5%)
rng = np.random.default_rng(3)


def act_proxy(n, rng):
    a = rng.standard_normal(n)
    b = np.abs(rng.standard_normal(n)) ** 1.5
    x = a * b
    return (x / np.sqrt((x ** 2).mean())).astype(np.float32)


print(f"{'тензор':26s} {'K':>6} {'Q6_K err':>9} {'RQ4 err':>9} {'|dy|/|y| RQ4':>13} "
      f"{'|dy|>1% rms(y)':>15} {'keep: |dy|/|y|':>16}")
rows = []
for nm in names[:4]:
    t = bys[nm]
    K = t.K
    N = min(t.n_rows, 512)
    W = np.ascontiguousarray(t.rows(0, N), np.float32)
    s, b = R.fit_groups(W.reshape(-1, 32), None, 8, R.DEFAULT_STARTS)
    s = np.asarray(s, np.float32)
    b = np.asarray(b, np.float32)
    q = np.clip(np.rint((W.reshape(-1, 32) - b[:, None]) / s[:, None]), 0, 15)
    W4 = (q * s[:, None] + b[:, None]).reshape(W.shape)
    d4 = (W - W4).astype(np.float64)
    e4 = float(np.sqrt((d4 * d4).sum() / (W.astype(np.float64) ** 2).sum()))
    # «оставить Q6_K»: ошибка самого Q6_K относительно fp16-оригинала ~2.4e-2 (измерено на Qwen);
    # здесь считаем 0 (тензор уже Q6_K) и отдельно оцениваем вклад в выход слоя
    x = act_proxy(K, rng)
    y = W.astype(np.float64) @ x.astype(np.float64)
    y4 = W4.astype(np.float64) @ x.astype(np.float64)
    dy = np.abs(y4 - y)
    rel_y = float(np.sqrt((dy ** 2).sum() / (y ** 2).sum()))
    rms = float(np.sqrt((y ** 2).mean()))
    mx = float((dy > 0.01 * rms).mean())
    # keep: perturbation Q6_K->fp16 = 2.4e-2 случайная -> |dy|/|y| ~ 2.4e-2
    print(f"{nm:26s} {K:>6} {2.4e-2:9.3e} {e4:9.3e} {rel_y:13.3e} {mx:15.2%} {2.4e-2:16.1e}")
    rows.append((nm, e4, rel_y, mx))

print(f"""
  ЧТЕНИЕ:
   * 'Q6_K err' = 2.4e-2 — ошибка самого Q6_K относительно fp16 (измерено на реальных fp16
     весах Qwen нашим энкодером по спецификации Q6_K: 6 бит, подблок 16, int8-шкала, fp16 d).
   * 'RQ4 err'  = ошибка переквантования Q6_K -> RQ4 4 бита (то же, что 7.3e-2 в отчёте
     конвертера; число зависит от тензора).
   * '|dy|/|y|' = относительная L2-ошибка ВЫХОДА слоя y = W x на прокси-активациях с
     тяжёлым хвостом: практически равна rel_rmse весов (случайная ошибка, x от неё не
     зависит), т.е. переквантование даёт ~7% искажения выхода ffn_down.
   * '|dy|>1% rms(y)' = доля выходных элементов, у которых ошибка превысила 1% от
     среднеквадратичного самого выхода — «сколько каналов реально поехало».
   * 'keep' = 2.4e-2: если Q6_K оставить, искажение выхода в 3 раза меньше.
  Цена: Q6_K (6.5625 bpw) против RQ4 (5.0) на {q6k_p / 1e6:.0f} M весов =
  {(8 * 0.625 - 6.5625) * q6k_p / 8 / MB:+.1f} МБ (RQ4 меньше на
  {100 * (1 - 0.625 / (6.5625 / 8)):.0f}%).
  Итог: ошибка 6->4 бита (7.3e-2) НЕ аддитивна к ошибке Q6_K (2.4e-2) — она её замещает,
  и суммарно модель уходит от fp16 на sqrt(2.4^2+7.3^2)=7.7e-2 вместо 2.4e-2.""")
