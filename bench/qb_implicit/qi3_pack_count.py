#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I / 3: подсчёт инструкций в РЕАЛЬНОМ скомпилированном коде (MSVC /O2).

Парсит pd_pack.asm (листинг cl /FAs) и считает инструкции в телах функций
распаковки метаданных.  Это доказательство, а не ручная прикидка.

Запуск: py -3.11 bench/qb_implicit/qi3_pack_count.py
"""
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASM = HERE / "pd_pack.asm"

FUNCS = {
    "unpack_q4k": "?unpack_q4k@",
    "unpack_q4k_vec": "?unpack_q4k_vec@",
    "unpack_12_pair": "?unpack_12_pair",
    "unpack_12_3dw": "?unpack_12_3dw",
    "mean_q_grp": "?mean_q_grp",
    "dot4_q4": "?dot4_q4",
}
# мнемоники, которые не являются «работой» (метки, директивы, пролог/эпилог)
SKIP = {"ENDP", "ENDS", "PROC", "PUBLIC", "END", "ALIGN", "EVEN", "ORG"}
MEM = {"mov", "movzx", "movsx", "movsxd", "lea", "movups", "movaps", "movdqa",
       "movdqu", "movq", "movd", "movss", "movsd", "push", "pop", "vmovdqu",
       "vmovups", "vmovd", "vpbroadcastd"}
CTRL = {"ret", "call", "jmp", "jz", "jnz", "je", "jne", "jb", "jbe", "ja", "jae",
        "jl", "jle", "jg", "jge", "cmp", "test", "nop"}
FLOAT = set()


def parse():
    txt = ASM.read_text(encoding="utf-8", errors="replace").splitlines()
    bodies, cur, inside = {}, None, False
    for ln in txt:
        s = ln.strip()
        if not s or s.startswith(";"):
            continue
        m = re.match(r"^(\S+)\s+PROC\b", s, re.I)
        if m:
            name = m.group(1)
            cur = next((k for k, v in FUNCS.items() if name.startswith(v)), None)
            if cur:
                bodies[cur] = []
                inside = True
            else:
                inside = False
            continue
        if re.match(r"^\S+\s+ENDP\b", s, re.I):
            inside = False
            continue
        if not inside:
            continue
        if s.endswith(":"):          # метка
            continue
        m = re.match(r"^([a-z][a-z0-9]*)\s*(.*)$", s)
        if m:
            bodies[cur].append((m.group(1).lower(), m.group(2).strip()))
    return bodies


def main():
    bodies = parse()
    print("=" * 96)
    print("QB-I / 3: ИНСТРУКЦИИ РАСПАКОВКИ МЕТАДАННЫХ (MSVC 19.51 x64 /O2, реальный листинг)")
    print("=" * 96)
    tot = {}
    for name, ins in bodies.items():
        if not ins:
            print(f"\n{name}: не найдено (не встроилось?)")
            continue
        ops = Counter(o for o, _ in ins)
        n_mem = sum(c for o, c in ops.items() if o in MEM)
        n_ctrl = sum(c for o, c in ops.items() if o in CTRL)
        n_alu = len(ins) - n_mem - n_ctrl
        tot[name] = (len(ins), n_alu, n_mem, n_ctrl)
        print(f"\n{name}: всего {len(ins)} инструкций  "
              f"(ALU {n_alu}, память {n_mem}, ветвления/прочее {n_ctrl})")
        print("   " + ", ".join(f"{o}×{c}" for o, c in ops.most_common(12)))
    print("\n" + "-" * 96)
    print(f"{'функция':>18} {'всего':>8} {'ALU':>6} {'mem':>6} {'ctrl':>6}  что считает")
    note = {"unpack_q4k": "8 групп Q4_K (scales[12] -> s,m)",
            "unpack_12_pair": "8 полей 12 бит (16-бит. загруз 0/4)",
            "unpack_12_3dw": "8 полей 12 бит (3 dword)",
            "mean_q_grp": "Sum(q) по 32 нибблам (одна группа)",
            "dot4_q4": "скалярный dot4 на 256 весов"}
    for n, (a, b, c, d) in tot.items():
        print(f"{n:>18} {a:8d} {b:6d} {c:6d} {d:6d}  {note.get(n,'')}")
    if "unpack_q4k" in tot and "unpack_12_pair" in tot and "unpack_12_3dw" in tot:
        a = tot["unpack_q4k"][0]
        for k in ("unpack_12_pair", "unpack_12_3dw"):
            b = tot[k][0]
            print(f"\n  {k} vs unpack_q4k: {b} vs {a} инструкций "
                  f"({100*(b/a-1):+.0f}%)")
    print("\n  Замечание: у Q4_K группы j<4 читаются как байты с маской 63 (2 операции),")
    print("  j>=4 требуют склейки из двух байт (6 операций). 12-битная упаковка делает")
    print("  все 8 групп одинаково (4 операции), поэтому выигрыш есть, но он МАЛ:")
    print("  распаковка метаданных — это единицы процентов горячего цикла, а в")
    print("  транспонированной раскладке она вообще вынесена из цикла.")


if __name__ == "__main__":
    main()
