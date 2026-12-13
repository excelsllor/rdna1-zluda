# -*- coding: utf-8 -*-
"""Rebuild the Obsidian vault from EXPERIMENTS_RDNA1.md.

One command:  vault\\tools\\rebuild.cmd

Deterministic by construction: no timestamps, no randomness, fixed file order,
and every number that has to track the journal comes from the source file.  Two
runs on an unchanged source produce byte-identical notes, apart from
tools\\.vault_state.json, which only records what was built.
"""
import io
import json
import os
import re
import shutil
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, TOOLS)

import vault_core as H          # noqa: E402
import vault_notes as N         # noqa: E402

STATE = os.path.join(TOOLS, ".vault_state.json")
ARCHIVE_REL = os.path.join("95 Архив", "Журнал (исходный).md")

FILES = {
    "00 Индекс.md": N.note00,
    "01 Как читать этот журнал.md": N.note01,
    "10 Железо и измеренные потолки.md": N.note10,
    "20 Базовые замеры (24-25.11).md": N.note20,
    "21 bf16-маршрутизация.md": N.note21,
    "22 GEMV M=1 в ZLUDA.md": N.note22,
    "23 Q4_K_T и MMV в llama.cpp.md": N.note23,
    "24 bf16-MMVQ-тюнинг и провалы.md": N.note24,
    "25 Tensile и tuned rocBLAS.md": N.note25,
    "26 MMQ в llama.cpp — Q4_K_T, прокатка тела, MoE.md": N.note26,
    "30 Исследования — перенос ядер, апстрим, API-пробелы.md": N.note30,
    "31 Аналоги и hetGPU.md": N.note31,
    "32 arXiv-обзор и Ginkgo.md": N.note32,
    "33 llama.cpp-баттл (OmniCoder-9B).md": N.note33,
    "34 Исследования декабря — VIctory, Lyra, 27 репозиториев.md": N.note34,
    "35 KV-кэш без квантования (BasinKV).md": N.note35,
    "40 Тупики и почему (сводка).md": N.note40,
    "50 Методика измерений.md": N.note50,
    "60 Треки и планы (E, F, G, B).md": N.note60,
    "70 Инструменты (RGA, llvm-mca, kd_parse).md": N.note70,
    "80 Открытые задачи.md": N.note80,
    "90 Журнал (хронология).md": N.note90,
}


def clean(t):
    """Whitespace-only fixes: blank line before headings, no 3+ blank runs."""
    t = t.replace("\r\n", "\n")
    t = re.sub(r"(?<=\S)\n(?=#{2,6} )", "\n\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip("\n") + "\n"


def substitutions():
    return {
        "@@N@@": str(H.NJOURNAL),
        "@@BYTES@@": str(H.SRC_BYTES),
        "@@LINES@@": str(H.SRC_LINES),
        "@@SHA@@": H.SRC_SHA,
        "@@TOKENS@@": str(len(H.tokens(H.RAW))),
    }


def write(path, text):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    if not os.path.isfile(H.SRC):
        print("ERROR: source not found: %s" % H.SRC)
        return 1
    subs = substitutions()
    total = 0
    for name in sorted(FILES):
        text = clean(FILES[name](H))
        for k, v in subs.items():
            text = text.replace(k, v)
        if "@@" in text:
            print("ERROR: unresolved placeholder in %s" % name)
            return 1
        p = os.path.join(H.VAULT, name)
        write(p, text)
        n = os.path.getsize(p)
        total += n

    arch = os.path.join(H.VAULT, ARCHIVE_REL)
    shutil.copyfile(H.SRC, arch)
    total += os.path.getsize(arch)

    state = {
        "format": 1,
        "builder": "vault/tools/build_vault.py",
        "source": os.path.basename(H.SRC),
        "source_sha256": H.SRC_SHA,
        "source_bytes": H.SRC_BYTES,
        "source_lines": H.SRC_LINES,
        "journal_rows": H.NJOURNAL,
        "notes": len(FILES),
        "archive": ARCHIVE_REL.replace(os.sep, "/"),
    }
    write(STATE, json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    print("built %d notes + archive from %s" % (len(FILES), os.path.basename(H.SRC)))
    print("  journal rows: %d | source: %d bytes, %d lines | sha256 %s"
          % (H.NJOURNAL, H.SRC_BYTES, H.SRC_LINES, H.SRC_SHA[:16] + "..."))
    print("  vault notes size: %d bytes" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
