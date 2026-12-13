# -*- coding: utf-8 -*-
"""Parser and rendering helpers for the Obsidian vault.

Guiding rule: every source line is either copied verbatim (sections) or its
table cell text is copied verbatim (journal rows).  Only authored prose is new.

Paths are resolved from this file, so the tools work from any checkout:
    <repo>/EXPERIMENTS_RDNA1.md  ->  <repo>/vault/
"""
import hashlib
import io
import os
import re

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
VAULT = os.path.dirname(TOOLS_DIR)
REPO = os.path.dirname(VAULT)
SRC = os.path.join(REPO, "EXPERIMENTS_RDNA1.md")

RAW = io.open(SRC, encoding="utf-8", newline="").read()
assert "\r" not in RAW
LINES = RAW.split("\n")
NSRC = len(LINES)
if LINES and LINES[-1] == "":
    LINES = LINES[:-1]
    NSRC = len(LINES)


def L(a, b):
    """1-based inclusive slice of the source, verbatim."""
    return "\n".join(LINES[a - 1:b])


MATH_PIPE = re.compile(r"(?<!\\)\|([^\s|]{1,6})\|")
CODE_SPAN = re.compile(r"`[^`]*`")


def _mask(s):
    out = list(s)
    for m in list(CODE_SPAN.finditer(s)) + list(MATH_PIPE.finditer(s)):
        for k in range(m.start(), m.end()):
            out[k] = "\x01"
    return "".join(out)


def split_row(line):
    """Split a markdown table row at real cell borders (math pipes |x| stay)."""
    ms = _mask(line)
    pos = [i for i, ch in enumerate(ms) if ch == "|"]
    cells = [line[pos[i] + 1:pos[i + 1]].strip() for i in range(len(pos) - 1)]
    return cells


def journal_rows():
    """All dated journal rows, in source order."""
    rows = []
    for i, ln in enumerate(LINES):
        if re.match(r"^\|\s*2026-", ln):
            rows.append({"line": i + 1, "cells": split_row(ln)})
    return rows


NJOURNAL = len(journal_rows())
SRC_BYTES = os.path.getsize(SRC)
SRC_CHARS = len(RAW)
SRC_LINES = len(LINES)
SRC_SHA = hashlib.sha256(io.open(SRC, "rb").read()).hexdigest()


# ---------------------------------------------------------------- sections
def heading_line(prefix):
    for i, ln in enumerate(LINES):
        if ln.startswith("#") and ln.lstrip("#").strip().startswith(prefix):
            return i + 1
    raise KeyError("heading not found: %r" % prefix)


def sect(prefix):
    """(first, last) line numbers of a source section, trailing blanks trimmed."""
    a = heading_line(prefix)
    lvl = len(LINES[a - 1]) - len(LINES[a - 1].lstrip("#"))
    k = a + 1
    while k <= len(LINES):
        ln = LINES[k - 1]
        if ln.startswith("#"):
            if len(ln) - len(ln.lstrip("#")) <= lvl:
                break
        k += 1
    b = k - 1
    while b > a and LINES[b - 1].strip() == "":
        b -= 1
    return a, b


def S(prefix):
    a, b = sect(prefix)
    return L(a, b)


def S_until(prefix, pattern):
    """Section body from its heading up to (not including) the first line matching pattern."""
    a = heading_line(prefix)
    b = a + 1
    rx = re.compile(pattern)
    while b <= len(LINES) and not rx.match(LINES[b - 1]):
        b += 1
    b -= 1
    while b > a and LINES[b - 1].strip() == "":
        b -= 1
    return L(a, b)


def header_hw():
    """Stand/hardware part of the file header (before 'Протокол:')."""
    a = 3
    for i, ln in enumerate(LINES):
        if ln.startswith("Протокол:"):
            p = i + 1
            break
    b = p - 1
    while b > a and LINES[b - 1].strip() == "":
        b -= 1
    return L(a, b)


def header_proto():
    """Protocol part of the file header (from 'Протокол:' to the first section)."""
    a = None
    for i, ln in enumerate(LINES):
        if ln.startswith("Протокол:"):
            a = i + 1
            break
    b = heading_line("0. Базовый") - 1
    while b > a and LINES[b - 1].strip() == "":
        b -= 1
    return L(a, b)


def rules():
    """'Правила записи' block after the first journal table."""
    for i, ln in enumerate(LINES):
        if ln.startswith("Правила записи"):
            j = i + 1
            while j < len(LINES) and LINES[j].startswith("-"):
                j += 1
            return L(i + 1, j)
    raise KeyError("rules block")


def battle_intro():
    """§10 up to and including the backend-table header+separator."""
    a = heading_line("10. llama.cpp")
    for i in range(a, len(LINES)):
        if LINES[i].startswith("| Бэкенд"):
            return L(a, i + 2)
    raise KeyError("backend table")


def battle_rows():
    a = heading_line("10. llama.cpp")
    hdr = None
    for i in range(a, len(LINES)):
        if LINES[i].startswith("| Бэкенд"):
            hdr = i + 1
            break
    stop = None
    for i in range(hdr, len(LINES)):
        if re.match(r"^\|\s*2026-", LINES[i]):
            stop = i
            break
    return L(hdr + 2, stop)


def recheck_row():
    for i, ln in enumerate(LINES):
        if re.match(r"^\|\s*Перепроверка", ln):
            return ln
    raise KeyError("recheck row")


def recheck_fields():
    c = split_row(recheck_row())
    return ("**Что проверяли:** %s\n\n**Измерено:** %s / %s\n\n**Вывод/статус:** %s"
            % (c[0], c[1], c[2], c[3]))


TITLES = {
    104: "Базовый замер «из коробки»",
    105: "Апстрим `ee19a8a → 0121d94`",
    106: "B1: tuned rocBLAS 7.1.1 поставлен",
    107: "A1: `compiler_inputs` в ключе кэша",
    108: "A2: `ZLUDA_DUMP_DIR` и шимы `ldmatrix`",
    109: "A3: `ZLUDA_WAVE64` (CU vs WGP)",
    110: "A4: FMF contract+reassoc",
    111: "A5.1: `cp.async` 16Б → 2×i64",
    112: "Мерж апстрима `0121d94 → 1211bc2` (39 коммитов)",
    113: "Переезд на PCIe 4.0 x16",
    114: "Бенчи друга на нашем боксе: GEMV и flash-decode",
    115: "HH-замер fp16 accumulation",
    116: "Аномалия n=2048 — это троттлинг",
    117: "A5.2: `s.waitcnt(0)` — откачено",
    118: "Артефакт 68.36: проверка через временный коммит A3",
    119: "A4: FMF contract+reassoc (повтор записи)",
    120: "Проверка A4 на артефакт 68.36",
    121: "Баг установки: library поверх стока роняет bf16",
    122: "FA-база `bench/triton_flash_canon.py`",
    123: "B1 шаг 1: парсер MAC-решений",
    124: "B1 шаг 3: тулчейн и версия Tensile",
    230: "CUDA-бэкенд собран (агент `cuda-llama`)",
    231: "B1 шаг 4а: Tensile smoke на Windows — PASS",
    232: "B1: «норм прогон» двух smoke-кернелов",
    233: "B1-трансфер: разбор донорских пакетов",
    234: "B1-трансфер: серия `t1_*` запущена",
    235: "Очередь работ согласована",
    236: "Уточнение очереди: приоритет t1",
    237: "Transfer end-to-end пробит (staging)",
    238: "Transfer: NO-GO как замена tuned",
    239: "Transfer-ФИНАЛ: NO-GO, механизм доказан",
    240: "A3: допилка WGP/wave64 — вердикт",
    241: "K-loop 68.36 закрыт как баг теста",
    242: "B2 baseline: GEMV-свип",
    243: "B2: три измеримых результата",
    244: "B2: корневая причина bf16 (первая гипотеза)",
    245: "Планы E/F/G/C и ISA-факты `llvm-mc`",
    246: "Поправка: находка «E0» ложная",
    247: "B2: bf16-гипотеза опровергнута по механизму",
    248: "B2 ПОБЕДА: bf16 GEMM 1.59x правкой lazy-карты",
    249: "Сверка bf16 с тем, что уже в гите",
    250: "B2: плотное покрытие BB по 4 трансам",
    251: "B2: bf16-патч в продакшн + регресс",
    252: "B2: `cublasSgemv_v2` реализован",
    253: "B2: M=1-ядра Tensile — тупик",
    254: "Даст ли M=1-ядро прирост на gemma-2b Q4_K_M",
    255: "Поправка: `FORCE_CUBLAS` — compile-time макрос",
    256: "B2: своё GEMV-ядро внедрено в шим",
    257: "B2-GEMV: приёмка PASS",
    258: "G4: `23408` и `tokens_equal` — дефекты методики",
    259: "B6: HIP-сборка не запускалась, MMVQ-таблица не та",
    260: "G4: что именно снимают CUDA-графы",
    261: "RQ4: спека формата уточнена",
    262: "RQ4: в cuBLAS-шим нельзя, PTX не умеет mixed-FMA",
    263: "B7/RQ4: решающий замер — не окупается",
    264: "B7/RQ4: вердикт и три бага конвертера",
    265: "RGA: работает без GPU, гипотеза регистров опровергнута",
    266: "MMVQ-тюнинг закрыт: `(1,2)` уже оптимум",
    267: "RQ-варианты: 8 форматов отвергнуты, найдена RQ4-T",
    268: "Q4_K_T: +8.7% декода — первый выигрыш на llama.cpp",
    269: "Форматная ветка закрыта: 4.5 bpw только вращением",
    270: "QB-семейство закрыто: 6-битная решётка",
    271: "MMV для Q4_K_T: префилл отыгран",
    272: "Догнали апстрим и упаковали `q4kt/`",
    273: "Префилл: `rate.cu` закрыл модель, lean-сигнатура — нет",
    274: "Прорыв: префилл Q4_K_T +13.1% — дело было в occupancy",
    275: "HIP-билд доведён до рабочего бенча",
    276: "HIP-билд доведён до рабочего бенча",
    312: "MIOpen conv3d: im2col + rocBLAS в 5.7×",
    313: "ComfyUI: chunked attention вдвое снижает пик",
    314: "GGUF-деквант: кэш хостовой копии 6.8×",
    315: "Flip-Refinement: 0.07–0.4 % PPL — не шипить",
    316: "origin/main: replay-движок и tf32-MMA",
    317: "Qwen4 128k/256k: `--basinkv` и MTP-2",
}

KIND = {
    104: "info", 105: "info", 106: "success", 107: "success", 108: "success",
    109: "warning", 110: "success", 111: "success", 112: "info", 113: "info",
    114: "info", 115: "info", 116: "warning", 117: "failure", 118: "warning",
    119: "info", 120: "info", 121: "warning", 122: "info", 123: "success",
    124: "success", 230: "success", 231: "success", 232: "success",
    233: "info", 234: "question", 235: "info", 236: "info", 237: "info",
    238: "failure", 239: "failure", 240: "failure", 241: "warning",
    242: "info", 243: "failure", 244: "warning", 245: "info", 246: "warning",
    247: "failure", 248: "success", 249: "info", 250: "success",
    251: "success", 252: "success", 253: "failure", 254: "info",
    255: "warning", 256: "success", 257: "success", 258: "warning",
    259: "warning", 260: "info", 261: "info", 262: "warning", 263: "failure",
    264: "failure", 265: "info", 266: "failure", 267: "failure",
    268: "success", 269: "failure", 270: "failure", 271: "success",
    272: "success", 273: "failure", 274: "success", 275: "success", 276: "success",
    312: "success", 313: "success", 314: "success", 315: "failure",
    316: "info", 317: "info",
}

KIND_LABEL = {
    "success": "Внедрено",
    "failure": "Тупик",
    "warning": "Грабли",
    "info": "Измерено",
    "question": "Открыто",
}


def fm(tags, date, status=None, aliases=None, source=None, period=None):
    out = ["---", "tags:"]
    for t in tags:
        out.append("  - %s" % t)
    out.append("date: %s" % date)
    if period:
        out.append("period: %s" % period)
    if status:
        out.append("status: %s" % status)
    if aliases:
        out.append("aliases:")
        for a in aliases:
            out.append('  - "%s"' % a)
    if source:
        out.append("source: %s" % source)
    out.append("---")
    return "\n".join(out) + "\n"


def auto_title(s):
    t = s.replace("**", "").strip()
    m = re.match(r"^(.{6,58}?):\s", t)
    if m:
        return m.group(1)
    if len(t) <= 70:
        return t
    cut = t[:70]
    cut = cut[:cut.rfind(" ")]
    return cut + "…"


def entry(rec):
    """Render one journal row as an H3 subsection with the three fields."""
    cells = rec["cells"]
    ln = rec["line"]
    date = cells[0]
    kind = KIND.get(ln, "info")
    title = TITLES.get(ln) or auto_title(cells[1])
    body = ["### %s — %s" % (date, title), ""]
    body.append("> [!%s] %s" % (kind, KIND_LABEL[kind]))
    body.append("")
    if len(cells) == 4:
        c2, c3, c4 = cells[1], cells[2], cells[3]
    elif len(cells) == 3:
        c2, c3, c4 = cells[1], "— (в исходной записи отдельной колонки замера не было; все числа — в блоке «Что сделано»)", cells[2]
    else:
        raise SystemExit("unexpected cell count %d at line %d" % (len(cells), ln))
    body.append("**Что сделано:** %s" % c2)
    body.append("")
    body.append("**Измерено:** %s" % c3)
    body.append("")
    body.append("**Вывод/статус:** %s" % c4)
    body.append("")
    body.append("%%исходник: строка " + str(ln) + "%%")
    body.append("")
    return "\n".join(body)


# ---------------------------------------------------------------- tokens
UNIT = (r"(?:%|TFLOPS|TFLOPs|TFLOP|TF|ГБ/с|МБ/с|ГБ|МБ|КБ|ГиБ|МиБ|мс/ток|мс|мкс|нс"
        r"|ток/с|tok/s|t/s|bpw|МГц|ГГц|Вт|CU|шт\.?)")
TOKEN = re.compile(r"[+\-\u2212]?\d+(?:[.,]\d+)*(?:[eE][+\-\u2212]?\d+)?(?:\s?" + UNIT + r")?")
HEXTOK = re.compile(r"0[xX][0-9A-Fa-f]{3,}")


def tokens(text):
    """Unique numeric tokens: numbers with optional sign/unit plus hex codes."""
    out = set(HEXTOK.findall(text))
    for m in TOKEN.finditer(text):
        out.add(m.group(0).strip())
    return out


def masked_cell_count(line):
    """Number of cells in a markdown table row, counting real borders only.

    Pipes inside code spans (`type_a=(q4_K|q6_K)`) and math pipes (|x|, |ref|)
    are not cell borders -- the journal itself violates this in 5 old rows.
    """
    return len(split_row(line))
