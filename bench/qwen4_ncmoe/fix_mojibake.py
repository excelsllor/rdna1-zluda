# fix_mojibake.py -- repair the report after a PowerShell pass read UTF-8 as cp1251.
# Each mangled sequence is the cp1251 decoding of the original UTF-8 bytes; map them back.
import collections
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "REPORT.md"
s = open(p, encoding="utf-8").read()

REPL = [
    ("\u0432\u0402\u201d", "\u2014"),   # em dash
    ("\u0432\u0402\u201c", "\u2013"),   # en dash
    ("\u0432\u0402\u00a6", "\u2026"),   # ellipsis
    ("\u0432\u2030\u20ac", "\u2248"),   # approx
    ("\u0432\u2030\u00a4", "\u2264"),   # <=
    ("\u0432\u2030\u0490", "\u2265"),   # >=
    ("\u0432\u2020\u2019", "\u2192"),   # arrow
    ("\u0413\u2014", "\u00d7"),         # times
    ("\u0412\u00b1", "\u00b1"),         # plus-minus
    ("\u0412\u00a7", "\u00a7"),
    ("\u0412\u00b7", "\u00b7"),
    ("\u0412\u00a4", "\u00a4"),
    ("\ufeff", ""),
]
for a, b in REPL:
    s = s.replace(a, b)

open(p, "w", encoding="utf-8", newline="\n").write(s)
left = collections.Counter(ch for ch in s if ord(ch) > 127)
print("remaining non-ascii:", {repr(k): v for k, v in left.most_common()})
