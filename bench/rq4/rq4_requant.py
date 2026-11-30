#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rq4_requant.py - переквантование моделей в формат RQ4 (RDNA1 / gfx1010, GEMV-ядро).

ФОРМАТ RQ4 v1. На каждый тензор весов W[N, K] (K % 32 == 0) пишутся два тензора:
  <имя>.qs  uint8   [N, K/2]       4-битные q: 16 байт на группу из 32 весов
  <имя>.sb  float16 [N, K/32, 2]   (s, b) на группу = один dword half2(s, b), s в младшей половине
  w = s*q + b,  q = 0..15,  s >= 2^-14 (нормальный fp16, без субнормалов)
Порядок ниблов внутри каждого dword (8 подряд идущих по K весов k = 0..7):
  вес k лежит в ниббле p = k//2 + 4*(k%2)  (биты 4p..4p+3 dword'а)
  => маска 0x000F000F даёт пару half2 (w[2t], w[2t+1]) после сдвига на 4t:
     (w >> 4t) & 0x000F000F | 0x64006400  ==  half2(1024+q_a, 1024+q_b)
  (ниббл 1 и 3 в варианте V2 берутся маской 0x00F000F0 -> 1024+16q, см. selftest)
Тензоры с >2 измерениями (MoE) разворачиваются в [prod(лидирующих), K], исходная форма
лежит в метаданных. Тензоры, которые не квантуются (нормы, эмбеддинги, роутеры), идут как есть.

ПОЛИТИКА ПО ИСТОЧНИКАМ:
  Q4_0, Q4_1, Q4_K          -> точный репак без повторного квантования (сетка уже 16 уровней)
  Q5_*, Q6_K, Q8_0, IQ4_*,
  MXFP4/NVFP4, fp16/bf16/fp32 -> деквантование в fp32 и квантование заново (MSE-оптимальные s, b)
                               (из int-источников это ДВОЙНОЕ квантование: ошибка чуть выше,
                               чем из оригинала в fp16)
  всё ниже Q4 (Q2_K, Q3_K, IQ1/2/3_*, TQ*, Q1_0) -> модель отклоняется; нужен fp16-оригинал
                               (--hf-repo / --fallback-repo скачивают его и квантуют из него)

КОМАНДЫ:
  python rq4_requant.py inspect  SRC
  python rq4_requant.py convert  OUT.safetensors --src SRC [--imatrix imat.gguf] [--workers 8] [--verify]
  python rq4_requant.py convert  OUT.safetensors --hf-repo org/name          # fp16 с HuggingFace
  python rq4_requant.py convert  OUT.safetensors --src m-Q3_K_M.gguf --fallback-repo org/name
  python rq4_requant.py verify   OUT.safetensors --src SRC
  python rq4_requant.py selftest
SRC: .gguf, .safetensors или каталог HF с *.safetensors. Нужны numpy; для GGUF - пакет gguf;
для скачивания - huggingface_hub.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------------------
# Константы формата
# ----------------------------------------------------------------------------------------
GROUP = 32
MIN_S = 2.0 ** -14          # минимальный нормальный fp16: s меньше не допускаем
FP16_MAX = 65504.0
# смещение (в битах) ниббла для веса k внутри dword'а: p = k//2 + 4*(k%2)
SHIFTS = np.array([0, 16, 4, 20, 8, 24, 12, 28], dtype=np.uint32)

FLOAT_TYPES = {"F16", "BF16", "F32"}
EXACT_TYPES = {"Q4_0", "Q4_1", "Q4_K"}                       # точный репак
LOSSY_TYPES = {"Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0",       # квантуем заново из fp32
               "IQ4_NL", "IQ4_XS", "MXFP4", "NVFP4"}
LOW_TYPES = {"Q1_0", "Q2_K", "Q3_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
             "IQ3_XXS", "IQ3_S", "TQ1_0", "TQ2_0"}            # ниже Q4: только из fp16
DEFAULT_SKIP = (r"(norm|bias|embd|embed|position|pos_|gate_inp|router|ssm_|conv|rope|scale"
                r"|\.gate\.weight$)")
DEFAULT_STARTS = (1.0, 0.92, 0.84)
RAW_BLOCK = {"Q4_0": (32, 18), "Q4_1": (32, 20), "Q4_K": (256, 144)}   # (весов, байт) на блок


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------
# Упаковка / распаковка RQ4 (эталонная реализация формата)
# ----------------------------------------------------------------------------------------
def pack_q(q: np.ndarray) -> np.ndarray:
    """q uint8 [..., 32] (0..15) -> uint8 [..., 16] в раскладке RQ4."""
    lead = q.shape[:-1]
    q4 = q.reshape(lead + (4, 8)).astype(np.uint32)
    words = (q4 << SHIFTS).sum(axis=-1, dtype=np.uint32)             # биты не пересекаются
    return np.ascontiguousarray(words.astype("<u4")).view(np.uint8).reshape(lead + (16,))


def unpack_q(p: np.ndarray) -> np.ndarray:
    """uint8 [..., 16] -> uint8 [..., 32]."""
    lead = p.shape[:-1]
    w = np.ascontiguousarray(p).view("<u4").reshape(lead + (4,))
    q = (w[..., None] >> SHIFTS) & np.uint32(0xF)
    return q.reshape(lead + (32,)).astype(np.uint8)


def dequant_rq4(qs: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """qs uint8 [N, K/2], sb fp16 [N, K/32, 2] -> float32 [N, K] (эталон для сверки ядра)."""
    n, ng = qs.shape[0], sb.shape[1]
    q = unpack_q(qs.reshape(n, ng, 16)).astype(np.float32)
    s = sb[..., 0].astype(np.float32)[..., None]
    b = sb[..., 1].astype(np.float32)[..., None]
    return (q * s + b).reshape(n, ng * GROUP)


def emulate_half2_decode(words: np.ndarray, high_trick: bool = False) -> np.ndarray:
    """Эмуляция распаковки в ядре на целых dword'ах: возвращает [..., 8] значений q (float32).
    high_trick=False: вариант V0/V1 - маска 0x000F000F, сдвиг 4t, вычитание 1024.
    high_trick=True : нибблы пар t=1,3 берутся без сдвига маской 0x00F000F0 (1024+16q), затем /16."""
    out = []
    words = words.astype(np.uint32)
    for t in range(4):
        if high_trick and t in (1, 3):
            sh = 0 if t == 1 else 8
            v = ((words >> np.uint32(sh)) & np.uint32(0x00F000F0)) | np.uint32(0x64006400)
            h = v.astype("<u4").view("<f2").reshape(words.shape + (2,)).astype(np.float32)
            out.append((h - 1024.0) / 16.0)
        else:
            sh = 4 * t if not high_trick else (0 if t == 0 else 8)
            v = ((words >> np.uint32(sh)) & np.uint32(0x000F000F)) | np.uint32(0x64006400)
            h = v.astype("<u4").view("<f2").reshape(words.shape + (2,)).astype(np.float32)
            out.append(h - 1024.0)
    return np.stack(out, axis=-2).reshape(words.shape + (8,))


# ----------------------------------------------------------------------------------------
# Ядро квантования: MSE-оптимальные (s, b) на группу из 32 весов
# ----------------------------------------------------------------------------------------
def _round_q(w, s, b):
    q = (w - b.astype(np.float32)[:, None]) * (1.0 / s).astype(np.float32)[:, None]
    np.rint(q, out=q)
    np.clip(q, 0, 15, out=q)
    return q


def _wsse(w, q, s, b, m):
    r = w - q * s.astype(np.float32)[:, None] - b.astype(np.float32)[:, None]
    if m is not None:
        return np.einsum("gi,gi->g", r * m, r).astype(np.float64)
    return np.einsum("gi,gi->g", r, r).astype(np.float64)


def _ls_refit(q, w, m, sw, sm, s_prev):
    """Взвешенный МНК: (s, b) при фиксированных q."""
    if m is None:
        sq = q.sum(1).astype(np.float64)
        sqq = np.einsum("gi,gi->g", q, q).astype(np.float64)
        sqw = np.einsum("gi,gi->g", q, w).astype(np.float64)
    else:
        mq = m * q
        sq = mq.sum(1).astype(np.float64)
        sqq = np.einsum("gi,gi->g", mq, q).astype(np.float64)
        sqw = np.einsum("gi,gi->g", mq, w).astype(np.float64)
    det = sm * sqq - sq * sq
    good = det > 1e-9 * sm * np.maximum(sqq, 1.0)
    s = np.where(good, (sm * sqw - sq * sw) / np.where(good, det, 1.0), s_prev)
    s = np.where(s > 1e-30, s, s_prev)
    b = (sw - s * sq) / sm
    return s, b


def fit_groups(w, m, iters, starts):
    """w float32 [g,32] -> (s, b) float64 [g]. Чередование: q = round((w-b)/s) <-> МНК по (s,b)."""
    g = w.shape[0]
    lo = w.min(1).astype(np.float64)
    hi = w.max(1).astype(np.float64)
    if m is None:
        sm = np.full(g, float(GROUP))
        sw = w.sum(1).astype(np.float64)
    else:
        sm = m.sum(1).astype(np.float64)
        sw = np.einsum("gi,gi->g", m, w).astype(np.float64)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    best_err = np.full(g, np.inf)
    best_s = np.ones(g)
    best_b = lo.copy()
    for f in starts:
        h = half * f
        s = np.maximum(2.0 * h / 15.0, 1e-30)
        b = mid - h
        for _ in range(iters):
            q = _round_q(w, s, b)
            s, b = _ls_refit(q, w, m, sw, sm, s)
        q = _round_q(w, s, b)
        err = _wsse(w, q, s, b, m)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s, best_s)
        best_b = np.where(better, b, best_b)
    return best_s, best_b


def calc_stats(w, q, sb):
    """(sse, sum_w2, max_abs_err, n_nonfinite_in_w) для группового представления."""
    rec = q.astype(np.float32) * sb[:, 0].astype(np.float32)[:, None] + sb[:, 1].astype(np.float32)[:, None]
    d = (w - rec).ravel()
    sse = float(np.einsum("i,i->", d, d, dtype=np.float64))
    sw2 = float(np.einsum("i,i->", w.ravel(), w.ravel(), dtype=np.float64))
    return sse, sw2, float(np.abs(d).max()) if d.size else 0.0, 0


def quantize_groups(w, m, iters=6, starts=DEFAULT_STARTS):
    """w float32 [g,32] -> (q uint8 [g,32], sb float16 [g,2], stats)."""
    bad = ~np.isfinite(w)
    nbad = int(bad.sum())
    if nbad:
        w = np.where(bad, 0.0, w).astype(np.float32)
    w = np.clip(w, -FP16_MAX, FP16_MAX)
    s, b = fit_groups(w, m, iters, starts)
    with np.errstate(over="ignore"):
        s16 = np.clip(np.maximum(s, MIN_S), MIN_S, FP16_MAX).astype(np.float16)
        b16 = np.clip(b, -FP16_MAX, FP16_MAX).astype(np.float16)
    # после округления до fp16 q пересчитывается уже по реальным s, b
    q = _round_q(w, s16.astype(np.float32), b16.astype(np.float32))
    sb = np.stack([s16, b16], axis=-1)
    qu = q.astype(np.uint8)
    sse, sw2, mx, _ = calc_stats(w, qu, sb)
    return qu, sb, (sse, sw2, mx, nbad)


def _job(args):
    w, m, iters, starts = args
    return quantize_groups(w, m, iters, starts)


def finish_repack(q, s, b, iters, starts):
    """Точный репак: s, b -> fp16. Группы с s < 2^-14 или нерепрезентируемые - пересчитываются."""
    with np.errstate(over="ignore"):
        s16 = s.astype(np.float16)
        b16 = b.astype(np.float16)
    bad = ~(s16.astype(np.float32) >= MIN_S) | ~np.isfinite(s16) | ~np.isfinite(b16)
    nfix = int(bad.sum())
    if nfix:
        idx = np.nonzero(bad)[0]
        wb = q[idx].astype(np.float32) * s[idx, None] + b[idx, None]
        qb, sbb, _ = quantize_groups(wb, None, iters, starts)
        q = q.copy()
        q[idx] = qb
        s16[idx] = sbb[:, 0]
        b16[idx] = sbb[:, 1]
    return q, np.stack([s16, b16], axis=-1), nfix


# ----------------------------------------------------------------------------------------
# Разбор сырых блоков GGML (точный репак)
# ----------------------------------------------------------------------------------------
def _f16(raw, a, b):
    return np.ascontiguousarray(raw[..., a:b]).view("<f2")[..., 0].astype(np.float32)


def parse_q4_0(raw):
    """raw uint8 [R, nb, 18] -> q [R,nb,32], s, b [R,nb]. w = d*(q-8)."""
    d = _f16(raw, 0, 2)
    qs = raw[..., 2:18]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=-1)
    return q, d, -8.0 * d


def parse_q4_1(raw):
    """raw [R, nb, 20]: d, m, qs[16]. w = d*q + m."""
    d = _f16(raw, 0, 2)
    m = _f16(raw, 2, 4)
    qs = raw[..., 4:20]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=-1)
    return q, d, m


def parse_q4_k(raw):
    """raw [R, nsb, 144]: d, dmin, scales[12], qs[128]. Подгруппа j: w = d*sc_j*q - dmin*m_j."""
    r, nsb = raw.shape[0], raw.shape[1]
    d = _f16(raw, 0, 2)
    dmin = _f16(raw, 2, 4)
    sc = raw[..., 4:16]
    scales = np.empty((r, nsb, 8), np.uint8)
    mins = np.empty((r, nsb, 8), np.uint8)
    scales[..., 0:4] = sc[..., 0:4] & 63
    mins[..., 0:4] = sc[..., 4:8] & 63
    scales[..., 4:8] = (sc[..., 8:12] & 0xF) | ((sc[..., 0:4] >> 6) << 4)
    mins[..., 4:8] = (sc[..., 8:12] >> 4) | ((sc[..., 4:8] >> 6) << 4)
    qs = raw[..., 16:144].reshape(r, nsb, 4, 32)
    q = np.stack([qs & 0xF, qs >> 4], axis=3).reshape(r, nsb * 8, 32)
    s = (d[..., None] * scales.astype(np.float32)).reshape(r, nsb * 8)
    b = -(dmin[..., None] * mins.astype(np.float32)).reshape(r, nsb * 8)
    return q, s, b


PARSERS = {"Q4_0": parse_q4_0, "Q4_1": parse_q4_1, "Q4_K": parse_q4_k}


# ----------------------------------------------------------------------------------------
# Источники тензоров
# ----------------------------------------------------------------------------------------
@dataclass
class SrcTensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str                                        # F16 / BF16 / F32 / Q4_K / ...
    rows: Callable[[int, int], np.ndarray]            # float32 [R, K] (деквантованные строки)
    raw: Optional[Callable[[int, int], np.ndarray]] = None   # uint8 [R, nb, bytes] для EXACT

    @property
    def K(self) -> int:
        return int(self.shape[-1])

    @property
    def n_rows(self) -> int:
        return int(np.prod(self.shape[:-1])) if len(self.shape) > 1 else 1

    @property
    def n_elems(self) -> int:
        return int(np.prod(self.shape))

    def repack(self, r0, r1):
        """-> q uint8 [R*ng,32], s, b float32 [R*ng] (точный репак из сырых блоков)."""
        bsz, nbytes = RAW_BLOCK[self.dtype]
        raw = self.raw(r0, r1)
        q, s, b = PARSERS[self.dtype](raw)
        r = r1 - r0
        return (q.reshape(r * (self.K // GROUP), GROUP).astype(np.uint8),
                s.reshape(-1).astype(np.float32), b.reshape(-1).astype(np.float32))


def _to_jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [_to_jsonable(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).decode("utf-8", "replace")
    return v


def open_gguf(path: Path):
    try:
        import gguf
        from gguf.quants import dequantize
    except ImportError:
        raise SystemExit("Для GGUF нужен пакет gguf:  pip install gguf")
    rd = gguf.GGUFReader(str(path), "r")
    out: List[SrcTensor] = []
    for t in rd.tensors:
        qt = t.tensor_type
        shape = tuple(int(x) for x in reversed(t.shape.tolist()))
        k = shape[-1]
        n_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        if qt.name in ("F32", "F16"):
            arr = t.data.reshape(n_rows, k)

            def rows(r0, r1, arr=arr):
                return np.asarray(arr[r0:r1], dtype=np.float32)

            out.append(SrcTensor(t.name, shape, qt.name, rows))
            continue
        raw2 = t.data.reshape(n_rows, -1)

        def rows(r0, r1, raw2=raw2, qt=qt, k=k):
            return np.ascontiguousarray(dequantize(raw2[r0:r1], qt), dtype=np.float32).reshape(r1 - r0, k)

        raw_fn = None
        if qt.name in RAW_BLOCK:
            bsz, nbytes = RAW_BLOCK[qt.name]
            if k % bsz == 0:
                def raw_fn(r0, r1, raw2=raw2, bsz=bsz, nbytes=nbytes, k=k):
                    return raw2[r0:r1].reshape(r1 - r0, k // bsz, nbytes)
        out.append(SrcTensor(t.name, shape, qt.name, rows, raw_fn))
    meta = {}
    for key, fld in rd.fields.items():
        try:
            v = fld.contents()
        except Exception:
            continue
        if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 64:
            continue
        try:
            meta[key] = _to_jsonable(v)
        except Exception:
            pass
    return out, meta


class STFile:
    """Минимальный читатель safetensors (без torch): поддерживает F16/BF16/F32."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n).decode("utf-8"))
        self.base = 8 + n
        self.meta = hdr.pop("__metadata__", None) or {}
        self.hdr = hdr
        self.mm = np.memmap(self.path, mode="r", dtype=np.uint8)

    def names(self):
        return list(self.hdr.keys())

    def raw(self, name):
        s, e = self.hdr[name]["data_offsets"]
        return self.mm[self.base + s: self.base + e]


def _st_rows_fn(raw, dtype, n_rows, k):
    def rows(r0, r1):
        if dtype == "F32":
            return np.asarray(raw.view("<f4").reshape(n_rows, k)[r0:r1], dtype=np.float32)
        if dtype == "F16":
            return raw.view("<f2").reshape(n_rows, k)[r0:r1].astype(np.float32)
        u = raw.view("<u2").reshape(n_rows, k)[r0:r1].astype(np.uint32) << 16   # BF16
        return u.view(np.float32)
    return rows


def open_safetensors(path: Path):
    path = Path(path)
    if path.is_dir():
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
            files = sorted({str(path / v) for v in wm.values()})
        else:
            files = sorted(glob.glob(str(path / "*.safetensors")))
    else:
        files = [str(path)]
    if not files:
        raise SystemExit(f"В {path} нет *.safetensors (нужны safetensors, не .bin)")
    out: List[SrcTensor] = []
    seen = set()
    for fp in files:
        st = STFile(fp)
        for name in st.names():
            info = st.hdr[name]
            if name in seen:
                raise SystemExit(f"Тензор {name} встречается в нескольких файлах ({fp})")
            seen.add(name)
            dt = info["dtype"]
            shape = tuple(int(x) for x in info["shape"]) or (1,)
            raw = st.raw(name)
            k = shape[-1]
            n_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
            if dt in ("F16", "BF16", "F32"):
                out.append(SrcTensor(name, shape, dt, _st_rows_fn(raw, dt, n_rows, k)))
            else:
                out.append(SrcTensor(name, shape, dt, lambda r0, r1: (_ for _ in ()).throw(
                    RuntimeError("неподдерживаемый dtype"))))
    return out, {}


def open_source(src) -> Tuple[List[SrcTensor], dict, str, Optional[Path]]:
    p = Path(src)
    if not p.exists():
        raise SystemExit(f"Нет такого пути: {p}")
    if p.is_file() and p.suffix.lower() == ".gguf":
        t, meta = open_gguf(p)
        return t, meta, "gguf", None
    t, meta = open_safetensors(p)
    return t, meta, "hf", (p if p.is_dir() else p.parent)


def download_fp16(repo: str, revision: Optional[str] = None) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("Для скачивания нужен huggingface_hub:  pip install huggingface_hub")
    log(f"Скачиваю fp16/bf16-оригинал {repo} (safetensors + конфиги)...")
    return snapshot_download(repo_id=repo, revision=revision, allow_patterns=[
        "*.safetensors", "*.safetensors.index.json", "*.json", "tokenizer*", "*.model",
        "merges.txt", "vocab*"])


# ----------------------------------------------------------------------------------------
# imatrix (GGUF-формат llama-imatrix: <имя>.in_sum2 + <имя>.counts)
# ----------------------------------------------------------------------------------------
def load_imatrix(path: str) -> Dict[str, np.ndarray]:
    try:
        import gguf
    except ImportError:
        raise SystemExit("Для imatrix нужен пакет gguf")
    rd = gguf.GGUFReader(str(path), "r")
    sums, counts = {}, {}
    for t in rd.tensors:
        if t.name.endswith(".in_sum2"):
            a = np.asarray(t.data, dtype=np.float32)
            sums[t.name[:-8]] = a.reshape(-1, a.shape[-1])
        elif t.name.endswith(".counts"):
            counts[t.name[:-7]] = np.asarray(t.data, dtype=np.float32).reshape(-1)
    out = {}
    for name, s in sums.items():
        c = counts.get(name)
        c = np.maximum(c, 1.0) if c is not None and c.shape[0] == s.shape[0] else np.ones(s.shape[0], np.float32)
        imp = s / c[:, None]
        imp = imp / np.maximum(imp.mean(axis=1, keepdims=True), 1e-30)
        out[name] = np.clip(imp, 1e-2, 1e3).astype(np.float32)
    if not out:
        log("imatrix: не нашёл пары .in_sum2/.counts - формат неожиданный, иду без imatrix")
    return out


def build_importance(imp: np.ndarray, r0: int, r1: int, n_rows: int, k: int):
    """imp [n_mat, K] -> m [R*K/32, 32] для строк r0..r1."""
    n_mat = imp.shape[0]
    if n_mat > 1 and n_rows % n_mat == 0:
        idx = np.arange(r0, r1) // (n_rows // n_mat)
        m = imp[idx]
    else:
        m = np.broadcast_to(imp.mean(axis=0) if n_mat > 1 else imp[0], (r1 - r0, k))
    return np.ascontiguousarray(m, dtype=np.float32).reshape(-1, GROUP)


# ----------------------------------------------------------------------------------------
# План конвертации
# ----------------------------------------------------------------------------------------
@dataclass
class Options:
    skip: str = DEFAULT_SKIP
    keep: Optional[str] = None
    min_elems: int = 16384
    tied_head: bool = True
    iters: int = 6
    starts: Tuple[float, ...] = DEFAULT_STARTS
    workers: int = 1
    chunk_w: int = 1 << 24
    verify: bool = False
    imatrix: Optional[str] = None


@dataclass
class Item:
    src: SrcTensor
    mode: str                 # repack | requant | pass
    out_name: str
    out_dtype: str = ""       # для pass: F16 / BF16 / F32
    tied: bool = False


def make_plan(tensors: List[SrcTensor], naming: str, opt: Options):
    skip_re = re.compile(opt.skip)
    keep_re = re.compile(opt.keep) if opt.keep else None
    low = [t for t in tensors if t.dtype in LOW_TYPES]
    unsup = [t for t in tensors if t.dtype not in LOW_TYPES and t.dtype not in FLOAT_TYPES
             and t.dtype not in EXACT_TYPES and t.dtype not in LOSSY_TYPES]
    if low or unsup:
        return None, low, unsup
    items: List[Item] = []
    for t in tensors:
        quantizable = (len(t.shape) >= 2 and t.K % GROUP == 0 and t.n_elems >= opt.min_elems
                       and not skip_re.search(t.name) and not (keep_re and keep_re.search(t.name)))
        if quantizable:
            items.append(Item(t, "repack" if t.dtype in EXACT_TYPES and t.raw else "requant", t.name))
        else:
            items.append(Item(t, "pass", t.name, t.dtype if t.dtype in FLOAT_TYPES else "F16"))
    if opt.tied_head:
        head_suffix = ("lm_head.weight", "output.weight")
        emb_suffix = ("embed_tokens.weight", "token_embd.weight")
        if not any(i.src.name.endswith(head_suffix) for i in items):
            emb = next((i.src for i in items if i.src.name.endswith(emb_suffix) and len(i.src.shape) == 2
                        and i.src.K % GROUP == 0), None)
            if emb is not None:
                prefix = emb.name.rsplit(".", 2)[0] if "." in emb.name else ""
                if naming == "gguf":
                    head = "output.weight"
                else:
                    head = emb.name.replace("model.embed_tokens.weight", "lm_head.weight") \
                        if emb.name.startswith("model.") else "lm_head.weight"
                items.append(Item(emb, "repack" if emb.dtype in EXACT_TYPES and emb.raw else "requant",
                                  head, tied=True))
    return items, [], []


def plan_bytes(items: List[Item]):
    total = 0
    for it in items:
        t = it.src
        if it.mode == "pass":
            total += t.n_elems * {"F16": 2, "BF16": 2, "F32": 4}[it.out_dtype]
        else:
            total += t.n_rows * (t.K // 2) + t.n_rows * (t.K // GROUP) * 4
    return total


# ----------------------------------------------------------------------------------------
# Запись safetensors
# ----------------------------------------------------------------------------------------
def to_out_dtype(x32: np.ndarray, dt: str) -> np.ndarray:
    if dt == "F32":
        return np.ascontiguousarray(x32, dtype="<f4")
    if dt == "F16":
        return np.clip(x32, -FP16_MAX, FP16_MAX).astype("<f2")
    u = np.ascontiguousarray(x32, dtype=np.float32).view(np.uint32)       # BF16: источник уже bf16
    return (u >> 16).astype("<u2")


def build_header(entries, metadata):
    hdr = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    off = 0
    for e in entries:
        hdr[e["name"]] = {"dtype": e["dtype"], "shape": list(e["shape"]),
                          "data_offsets": [off, off + e["nbytes"]]}
        e["start"] = off
        off += e["nbytes"]
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return raw, off


class Ctx:
    def __init__(self, opt: Options, imatrix, pool):
        self.opt, self.imatrix, self.pool = opt, imatrix, pool


def run_quant(w, m, ctx: Ctx):
    g = w.shape[0]
    o = ctx.opt
    if ctx.pool is None or g < 8192:
        return quantize_groups(w, m, o.iters, o.starts)
    n = o.workers * 2
    bounds = np.linspace(0, g, n + 1).astype(int)
    jobs = [(w[a:b], None if m is None else m[a:b], o.iters, o.starts)
            for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    res = list(ctx.pool.map(_job, jobs))
    q = np.concatenate([r[0] for r in res])
    sb = np.concatenate([r[1] for r in res])
    sse = sum(r[2][0] for r in res)
    sw2 = sum(r[2][1] for r in res)
    mx = max(r[2][2] for r in res)
    nb = sum(r[2][3] for r in res)
    return q, sb, (sse, sw2, mx, nb)


def process_quant(item: Item, fh, base: int, offs: dict, ctx: Ctx):
    src = item.src
    n, k = src.n_rows, src.K
    ng = k // GROUP
    rows_per = max(1, ctx.opt.chunk_w // k)
    sse = sw2 = mx = 0.0
    nbad = nfix = 0
    have = False
    imp = None
    if ctx.imatrix:
        imp = ctx.imatrix.get(src.name)
        if imp is not None and imp.shape[1] != k:
            imp = None
    for r0 in range(0, n, rows_per):
        r1 = min(n, r0 + rows_per)
        r = r1 - r0
        if item.mode == "repack":
            q, s, b = src.repack(r0, r1)
            q, sb, fx = finish_repack(q, s, b, ctx.opt.iters, ctx.opt.starts)
            nfix += fx
            if ctx.opt.verify:
                w = np.ascontiguousarray(src.rows(r0, r1), dtype=np.float32).reshape(r * ng, GROUP)
                st = calc_stats(w, q, sb)
                have = True
            else:
                st = (0.0, 0.0, 0.0, 0)
        else:
            w = np.ascontiguousarray(src.rows(r0, r1), dtype=np.float32).reshape(r * ng, GROUP)
            m = build_importance(imp, r0, r1, n, k) if imp is not None else None
            q, sb, st = run_quant(w, m, ctx)
            have = True
        sse += st[0]
        sw2 += st[1]
        mx = max(mx, st[2])
        nbad += st[3]
        fh.seek(base + offs["qs"] + r0 * (k // 2))
        fh.write(pack_q(q).tobytes())
        fh.seek(base + offs["sb"] + r0 * ng * 4)
        fh.write(np.ascontiguousarray(sb, dtype="<f2").tobytes())
    return {"rel_rmse": (sse / sw2) ** 0.5 if have and sw2 > 0 else None,
            "max_abs_err": mx if have else None, "nonfinite": nbad, "regrouped": nfix,
            "imatrix": imp is not None}


def process_pass(item: Item, fh, base: int, off: int, ctx: Ctx):
    src = item.src
    n, k = src.n_rows, src.K
    rows_per = max(1, ctx.opt.chunk_w // k)
    isz = {"F16": 2, "BF16": 2, "F32": 4}[item.out_dtype]
    for r0 in range(0, n, rows_per):
        r1 = min(n, r0 + rows_per)
        x = src.rows(r0, r1)
        fh.seek(base + off + r0 * k * isz)
        fh.write(to_out_dtype(x, item.out_dtype).tobytes())
    return {}


def convert(src_path: str, out_path: str, opt: Options, fallback_repo: Optional[str] = None,
            revision: Optional[str] = None, copy_config: bool = True, quiet: bool = False) -> int:
    t_start = time.time()
    tensors, meta, naming, srcdir = open_source(src_path)
    items, low, unsup = make_plan(tensors, naming, opt)
    if low or unsup:
        names = sorted({t.dtype for t in low + unsup})
        log(f"Источник содержит типы ниже Q4 или неподдерживаемые: {', '.join(names)} "
            f"({len(low) + len(unsup)} тензоров). Из них корректный RQ4 не получить.")
        if not fallback_repo:
            log("Нужен fp16/bf16-оригинал: --hf-repo org/name (или --fallback-repo org/name при --src).")
            return 3
        src_path = download_fp16(fallback_repo, revision)
        tensors, meta, naming, srcdir = open_source(src_path)
        items, low, unsup = make_plan(tensors, naming, opt)
        if low or unsup:
            log("Скачанный источник тоже не fp16/bf16/fp32 - остановка.")
            return 3
    imatrix = load_imatrix(opt.imatrix) if opt.imatrix else None
    if imatrix is not None:
        hit = sum(1 for i in items if i.mode != "pass" and i.src.name in imatrix)
        tot = sum(1 for i in items if i.mode != "pass")
        log(f"imatrix: сопоставлено {hit}/{tot} квантуемых тензоров"
            + ("  (имена должны совпадать: imatrix от GGUF-имён работает только с GGUF-источником)"
               if hit < tot else ""))
    # --- заголовок
    entries, index = [], {}
    for it in items:
        t = it.src
        if it.mode == "pass":
            entries.append({"name": it.out_name, "dtype": it.out_dtype, "shape": t.shape,
                            "nbytes": t.n_elems * {"F16": 2, "BF16": 2, "F32": 4}[it.out_dtype],
                            "item": it, "part": "pass"})
            index[it.out_name] = {"mode": "pass", "src": t.dtype, "dtype": it.out_dtype}
        else:
            n, k = t.n_rows, t.K
            entries.append({"name": it.out_name + ".qs", "dtype": "U8", "shape": (n, k // 2),
                            "nbytes": n * (k // 2), "item": it, "part": "qs"})
            entries.append({"name": it.out_name + ".sb", "dtype": "F16", "shape": (n, k // GROUP, 2),
                            "nbytes": n * (k // GROUP) * 4, "item": it, "part": "sb"})
            index[it.out_name] = {"mode": it.mode, "src": t.dtype, "src_name": t.name,
                                  "shape": list(t.shape), "tied": it.tied}
    metadata = {"format": "rq4", "rq4_version": "1", "group_size": GROUP,
                "layout": "nibble p = k//2 + 4*(k%2) in each dword of 8 weights; sb = half2(s,b); w = s*q + b",
                "naming": naming, "source": os.path.basename(str(src_path)),
                "rq4_index": json.dumps(index, separators=(",", ":"))}
    if naming == "gguf" and meta:
        metadata["gguf_kv"] = json.dumps(meta, separators=(",", ":"))
    hdr, total = build_header(entries, metadata)
    base = 8 + len(hdr)
    out_path = str(out_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=opt.workers) if opt.workers > 1 else None
    ctx = Ctx(opt, imatrix, pool)
    report = []
    done_bytes = 0
    try:
        with open(out_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr)))
            fh.write(hdr)
            fh.truncate(base + total)
            by_item = {}
            for e in entries:
                by_item.setdefault(id(e["item"]), {})[e["part"]] = e["start"]
            seen = set()
            for e in entries:
                it = e["item"]
                if id(it) in seen:
                    continue
                seen.add(id(it))
                offs = by_item[id(it)]
                t0 = time.time()
                if it.mode == "pass":
                    st = process_pass(it, fh, base, offs["pass"], ctx)
                else:
                    st = process_quant(it, fh, base, offs, ctx)
                dt = time.time() - t0
                rec = {"name": it.out_name, "src": it.src.dtype, "mode": it.mode,
                       "shape": list(it.src.shape), "secs": round(dt, 2), **st}
                report.append(rec)
                if not quiet and it.mode != "pass":
                    rm = rec.get("rel_rmse")
                    log(f"[{len(report):4d}/{len(items)}] {it.out_name}  {it.src.dtype}->{it.mode}"
                        f"  rel_rmse={'%.4f' % rm if rm is not None else 'n/a'}  {dt:.1f}s")
    finally:
        if pool:
            pool.shutdown()
    if copy_config and srcdir is not None and naming == "hf":
        outdir = Path(out_path).resolve().parent
        for pat in ("config.json", "generation_config.json", "tokenizer*", "special_tokens_map.json",
                    "*.model", "merges.txt", "vocab*"):
            for fp in srcdir.glob(pat):
                dst = outdir / fp.name
                if fp.is_file() and not dst.exists():
                    shutil.copy2(fp, dst)
    q_items = [r for r in report if r["mode"] != "pass"]
    w_params = sum(int(np.prod(r["shape"])) for r in q_items)
    rms = [r for r in q_items if r.get("rel_rmse") is not None]
    summary = {"output_bytes": base + total, "quantized_params": w_params,
               "quantized_tensors": len(q_items), "pass_tensors": len(report) - len(q_items),
               "mean_rel_rmse": float(np.mean([r["rel_rmse"] for r in rms])) if rms else None,
               "seconds": round(time.time() - t_start, 1)}
    with open(out_path + ".report.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "tensors": report}, f, ensure_ascii=False, indent=1)
    log(f"Готово: {out_path}  {(base + total) / 1e6:.1f} МБ, квантовано {len(q_items)} тензоров "
        f"({w_params / 1e6:.1f} M весов), без изменений {summary['pass_tensors']}; "
        f"{summary['seconds']} с. Отчёт: {out_path}.report.json")
    return 0


# ----------------------------------------------------------------------------------------
# inspect / verify
# ----------------------------------------------------------------------------------------
def cmd_inspect(src: str, opt: Options) -> int:
    tensors, meta, naming, _ = open_source(src)
    by = {}
    for t in tensors:
        d = by.setdefault(t.dtype, [0, 0])
        d[0] += 1
        d[1] += t.n_elems
    log(f"Источник: {src}  (имена: {naming})")
    for dt, (cnt, el) in sorted(by.items(), key=lambda x: -x[1][1]):
        tag = ("точный репак" if dt in EXACT_TYPES else "квантуется заново" if dt in LOSSY_TYPES
               else "fp -> RQ4/как есть" if dt in FLOAT_TYPES else "НИЖЕ Q4 - нужен fp16" if dt in LOW_TYPES
               else "не поддержан")
        log(f"  {dt:8s} тензоров {cnt:5d}  параметров {el / 1e6:10.1f} M   {tag}")
    items, low, unsup = make_plan(tensors, naming, opt)
    if items is None:
        log("ВЕРДИКТ: источник не годится (типы ниже Q4 / неподдержанные). Нужен fp16-оригинал "
            "(--hf-repo / --fallback-repo).")
        return 3
    modes = {}
    for it in items:
        modes[it.mode] = modes.get(it.mode, 0) + 1
    log(f"План: {modes}; tied-head: {sum(1 for i in items if i.tied)}; "
        f"размер результата ~ {plan_bytes(items) / 1e6:.1f} МБ")
    return 0


def cmd_verify(out: str, src: str, sample: int, rows: int = 256) -> int:
    st = STFile(out)
    index = json.loads(st.meta["rq4_index"])
    tensors, _, _, _ = open_source(src)
    by_name = {t.name: t for t in tensors}
    names = [n for n, v in index.items() if v["mode"] != "pass"]
    step = max(1, len(names) // max(1, sample))
    bad = 0
    for n in names[::step][:sample]:
        info = index[n]
        t = by_name[info["src_name"]]
        qs_i, sb_i = st.hdr[n + ".qs"], st.hdr[n + ".sb"]
        nrows = qs_i["shape"][0]
        r = min(rows, nrows)
        qs = st.raw(n + ".qs").reshape(nrows, -1)[:r]
        sb = st.raw(n + ".sb").view("<f2").reshape(nrows, sb_i["shape"][1], 2)[:r]
        rec = dequant_rq4(np.ascontiguousarray(qs), np.ascontiguousarray(sb))
        w = t.rows(0, r)
        rel = float(np.sqrt(((w - rec) ** 2).sum() / max((w ** 2).sum(), 1e-30)))
        sv = sb[..., 0].astype(np.float32)
        ok = bool(sv.min() >= MIN_S and np.isfinite(sb.astype(np.float32)).all())
        log(f"  {n:60s} {info['mode']:8s} rel_rmse={rel:.4f}  s>=2^-14: {ok}")
        bad += (not ok) or rel > 0.5
    log("verify: " + ("OK" if not bad else f"ПРОБЛЕМЫ: {bad}"))
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------
# selftest
# ----------------------------------------------------------------------------------------
def _write_st(path, tensors):
    """tensors: name -> (dtype_str, shape, bytes)."""
    entries = [{"name": n, "dtype": d, "shape": s, "nbytes": len(b)} for n, (d, s, b) in tensors.items()]
    hdr, total = build_header(entries, {})
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for n, (d, s, b) in tensors.items():
            f.write(b)


def selftest() -> int:
    ok_all = True

    def check(name, cond, extra=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        log(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    rng = np.random.default_rng(1)
    log("1) раскладка ниблов и магическая распаковка half2")
    q = rng.integers(0, 16, size=(5, 7, 32), dtype=np.uint8)
    p = pack_q(q)
    check("pack/unpack туда-обратно", np.array_equal(unpack_q(p), q))
    words = np.ascontiguousarray(p).view("<u4").reshape(5, 7, 4)
    exp = q.reshape(5, 7, 4, 8).astype(np.float32)
    check("V0: (w>>4t)&0x000F000F | 0x64006400 - 1024 == q (пары (2t,2t+1))",
          np.array_equal(emulate_half2_decode(words), exp))
    check("V2: маска 0x00F000F0 даёт 1024+16q без сдвига для пар t=1,3",
          np.array_equal(emulate_half2_decode(words, high_trick=True), exp))

    log("2) квантователь")
    w = rng.standard_normal((20000, 32)).astype(np.float32) * 0.02
    w[::97, 3] *= 12.0                                           # выбросы
    qq, sb, st = quantize_groups(w, None, 6, DEFAULT_STARTS)
    rel = (st[0] / st[1]) ** 0.5
    q0, sb0, st0 = quantize_groups(w, None, 0, (1.0,))           # голый min/max
    rel0 = (st0[0] / st0[1]) ** 0.5
    check("МНК лучше голого min/max", rel < rel0, f"(rel_rmse {rel:.4f} vs {rel0:.4f})")
    check("s >= 2^-14 и всё конечно", float(sb[:, 0].astype(np.float32).min()) >= MIN_S
          and np.isfinite(sb.astype(np.float32)).all())
    wd = np.zeros((4, 32), np.float32)
    wd[0] += 0.5
    wd[1] += 1e-9
    wd[3, :16] = 3.0
    wd[3, 16:] = -2.0
    qd, sbd, _ = quantize_groups(wd, None, 6, DEFAULT_STARTS)
    rec = qd.astype(np.float32) * sbd[:, 0].astype(np.float32)[:, None] + sbd[:, 1].astype(np.float32)[:, None]
    check("вырожденные группы (константа, ~0, два уровня)", np.abs(rec - wd).max() < 1e-3,
          f"(max err {np.abs(rec - wd).max():.2e})")

    tmp = tempfile.mkdtemp(prefix="rq4_selftest_")
    try:
        log("3) safetensors: bf16 / fp16 / fp32 -> RQ4")
        n_, k_ = 96, 256
        base = rng.standard_normal((n_, k_)).astype(np.float32) * 0.05
        u32 = base.view(np.uint32)
        bf = (u32 >> 16).astype("<u2")
        base_bf = (bf.astype(np.uint32) << 16).view(np.float32)
        _write_st(os.path.join(tmp, "m.safetensors"), {
            "model.layers.0.self_attn.q_proj.weight": ("BF16", (n_, k_), bf.tobytes()),
            "model.layers.0.mlp.up_proj.weight": ("F16", (n_, k_), base.astype("<f2").tobytes()),
            "model.layers.0.mlp.down_proj.weight": ("F32", (n_, k_), base.astype("<f4").tobytes()),
            "model.layers.0.input_layernorm.weight": ("F32", (k_,), np.ones(k_, "<f4").tobytes()),
            "model.embed_tokens.weight": ("BF16", (n_, k_), bf.tobytes()),
        })
        out = os.path.join(tmp, "o.safetensors")
        opt = Options(workers=1, verify=True)
        rc = convert(os.path.join(tmp, "m.safetensors"), out, opt, copy_config=False, quiet=True)
        check("convert вернул 0", rc == 0)
        o = STFile(out)
        idx = json.loads(o.meta["rq4_index"])
        check("есть .qs/.sb, норма и эмбеддинг без изменений, tied lm_head создан",
              "model.layers.0.self_attn.q_proj.weight.qs" in o.hdr and idx["model.layers.0.input_layernorm.weight"]["mode"] == "pass"
              and idx["model.embed_tokens.weight"]["mode"] == "pass" and idx["lm_head.weight"]["tied"])
        for nm, ref in (("model.layers.0.self_attn.q_proj.weight", base_bf),
                        ("model.layers.0.mlp.up_proj.weight", base.astype(np.float16).astype(np.float32)),
                        ("model.layers.0.mlp.down_proj.weight", base)):
            qs = np.ascontiguousarray(o.raw(nm + ".qs")).reshape(n_, k_ // 2)
            sbb = np.ascontiguousarray(o.raw(nm + ".sb")).view("<f2").reshape(n_, k_ // GROUP, 2)
            rec = dequant_rq4(qs, sbb)
            rel = float(np.sqrt(((rec - ref) ** 2).sum() / (ref ** 2).sum()))
            check(f"{nm.split('.', 3)[-1]} относительная ошибка разумна", 0.02 < rel < 0.15, f"(rel_rmse {rel:.4f})")
        check("verify по файлу", cmd_verify(out, os.path.join(tmp, "m.safetensors"), 5) == 0)

        log("4) параллельный режим даёт тот же результат")
        big = rng.standard_normal((512, 1024)).astype(np.float32) * 0.03
        _write_st(os.path.join(tmp, "b.safetensors"), {"w.weight": ("F32", big.shape, big.astype("<f4").tobytes())})
        outs = []
        for wk in (1, 2):
            o2 = os.path.join(tmp, f"b{wk}.safetensors")
            convert(os.path.join(tmp, "b.safetensors"), o2, Options(workers=wk, tied_head=False), copy_config=False, quiet=True)
            outs.append(open(o2, "rb").read())
        check("workers=1 и workers=2 побайтово равны", outs[0] == outs[1])

        try:
            import gguf
            from gguf import GGMLQuantizationType as T
            from gguf import GGUFWriter
            from gguf.quants import quantize, dequantize
        except ImportError:
            log("5) GGUF-тесты пропущены (нет пакета gguf)")
            return 0 if ok_all else 1
        log("5) GGUF: Q4_0 / Q4_1 / Q4_K точный репак, Q5_0 / Q8_0 / BF16 / F16 переквантование")
        wt = rng.standard_normal((64, 512)).astype(np.float32) * 0.05
        gp = os.path.join(tmp, "t.gguf")
        gw = GGUFWriter(gp, "llama")
        gw.add_block_count(1)
        for qt in (T.Q4_0, T.Q4_1, T.Q5_0, T.Q8_0, T.BF16):
            gw.add_tensor(f"blk.0.w_{qt.name}.weight", quantize(wt, qt), raw_dtype=qt)
        gw.add_tensor("blk.0.w_F16.weight", wt.astype(np.float16))
        raw = rng.integers(0, 256, size=(64, 2 * 144), dtype=np.uint8)          # 2 суперблока на строку
        for r in range(64):
            for sbk in range(2):
                o_ = sbk * 144
                raw[r, o_:o_ + 2] = np.frombuffer(np.float16(rng.uniform(0.01, 0.1)).tobytes(), np.uint8)
                raw[r, o_ + 2:o_ + 4] = np.frombuffer(np.float16(rng.uniform(0.001, 0.02)).tobytes(), np.uint8)
        gw.add_tensor("blk.0.w_Q4_K.weight", raw, raw_dtype=T.Q4_K)
        gw.add_tensor("blk.0.attn_norm.weight", np.ones(512, np.float32))
        gw.write_header_to_file()
        gw.write_kv_data_to_file()
        gw.write_tensors_to_file()
        gw.close()
        go = os.path.join(tmp, "g.safetensors")
        rc = convert(gp, go, Options(workers=1, verify=True, tied_head=False), copy_config=False, quiet=True)
        check("convert GGUF вернул 0", rc == 0)
        rep = json.load(open(go + ".report.json", encoding="utf-8"))["tensors"]
        by = {r["name"]: r for r in rep}
        o = STFile(go)
        for qt in ("Q4_0", "Q4_1", "Q4_K"):
            r = by[f"blk.0.w_{qt}.weight"]
            check(f"{qt}: режим repack", r["mode"] == "repack")
            check(f"{qt}: ошибка репака ~ 0 (только округление s,b до fp16)", r["rel_rmse"] < 2e-3,
                  f"(rel_rmse {r['rel_rmse']:.2e}, max_abs {r['max_abs_err']:.2e})")
        for qt in ("Q5_0", "Q8_0", "BF16", "F16"):
            r = by[f"blk.0.w_{qt}.weight"]
            check(f"{qt}: режим requant, ошибка 4-бит разумна", r["mode"] == "requant" and 0.02 < r["rel_rmse"] < 0.15,
                  f"(rel_rmse {r['rel_rmse']:.4f})")
        check("verify по GGUF-файлу", cmd_verify(go, gp, 6) == 0)
        # ниже Q4 -> отказ
        gp2 = os.path.join(tmp, "low.gguf")
        gw = GGUFWriter(gp2, "llama")
        gw.add_block_count(1)
        gw.add_tensor("blk.0.w.weight", rng.integers(0, 256, size=(8, 110), dtype=np.uint8), raw_dtype=T.Q3_K)
        gw.write_header_to_file()
        gw.write_kv_data_to_file()
        gw.write_tensors_to_file()
        gw.close()
        check("Q3_K источник отклоняется (код 3), если нет fp16-оригинала",
              convert(gp2, os.path.join(tmp, "x.safetensors"), Options(), copy_config=False, quiet=True) == 3)
        # imatrix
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
        gi = os.path.join(tmp, "gi.safetensors")
        convert(gp, gi, Options(workers=1, verify=True, imatrix=im, tied_head=False), copy_config=False, quiet=True)
        ri = {r["name"]: r for r in json.load(open(gi + ".report.json", encoding="utf-8"))["tensors"]}
        check("imatrix подхвачен для сопоставленного тензора", ri["blk.0.w_BF16.weight"]["imatrix"]
              and not ri["blk.0.w_F16.weight"]["imatrix"])
        oi = STFile(gi)
        nm = "blk.0.w_BF16.weight"
        rec_i = dequant_rq4(np.ascontiguousarray(oi.raw(nm + ".qs")).reshape(64, 256),
                            np.ascontiguousarray(oi.raw(nm + ".sb")).view("<f2").reshape(64, 16, 2))
        rec_u = dequant_rq4(np.ascontiguousarray(o.raw(nm + ".qs")).reshape(64, 256),
                            np.ascontiguousarray(o.raw(nm + ".sb")).view("<f2").reshape(64, 16, 2))
        ref = dequantize(quantize(wt, T.BF16), T.BF16)
        e_i = float(((rec_i[:, :64] - ref[:, :64]) ** 2).mean())
        e_u = float(((rec_u[:, :64] - ref[:, :64]) ** 2).mean())
        check("с imatrix важные каналы квантуются точнее", e_i < e_u, f"(mse {e_i:.2e} vs {e_u:.2e})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("selftest: " + ("ВСЁ OK" if ok_all else "ЕСТЬ ОШИБКИ"))
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Переквантование в RQ4 (RDNA1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--skip", default=DEFAULT_SKIP, help="regex имён, которые не квантуются")
        p.add_argument("--keep", default=None, help="regex имён, которые оставить в fp16 (например 'output|lm_head')")
        p.add_argument("--min-elems", type=int, default=16384)
        p.add_argument("--no-tied-head", action="store_true", help="не создавать RQ4-голову из эмбеддинга")

    pi = sub.add_parser("inspect")
    pi.add_argument("src")
    common(pi)
    pc = sub.add_parser("convert")
    pc.add_argument("out")
    pc.add_argument("--src")
    pc.add_argument("--hf-repo")
    pc.add_argument("--fallback-repo")
    pc.add_argument("--revision")
    pc.add_argument("--imatrix")
    pc.add_argument("--iters", type=int, default=6)
    pc.add_argument("--starts", default=",".join(str(x) for x in DEFAULT_STARTS))
    pc.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    pc.add_argument("--chunk-mw", type=float, default=16.0, help="чанк, млн весов")
    pc.add_argument("--verify", action="store_true", help="считать ошибку и для точного репака")
    pc.add_argument("--no-copy-config", action="store_true")
    common(pc)
    pv = sub.add_parser("verify")
    pv.add_argument("out")
    pv.add_argument("--src", required=True)
    pv.add_argument("--sample", type=int, default=8)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "verify":
        return cmd_verify(a.out, a.src, a.sample)
    opt = Options(skip=a.skip, keep=a.keep, min_elems=a.min_elems, tied_head=not a.no_tied_head)
    if a.cmd == "inspect":
        return cmd_inspect(a.src, opt)
    opt.iters = a.iters
    opt.starts = tuple(float(x) for x in a.starts.split(","))
    opt.workers = max(1, a.workers)
    opt.chunk_w = int(a.chunk_mw * 1e6)
    opt.verify = a.verify
    opt.imatrix = a.imatrix
    src = a.src
    if not src and a.hf_repo:
        src = download_fp16(a.hf_repo, a.revision)
    if not src:
        raise SystemExit("Нужен --src PATH или --hf-repo org/name")
    return convert(src, a.out, opt, a.fallback_repo, a.revision, copy_config=not a.no_copy_config)


if __name__ == "__main__":
    sys.exit(main())
