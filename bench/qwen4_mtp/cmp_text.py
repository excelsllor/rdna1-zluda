"""Compare generated text from several run artefacts: common prefix, first divergence, lengths.

Usage: py -3.11 cmp_text.py <dir> <prompt_file> <tag> <tag> [...]
Reads <dir>/<tag>.stdout.txt. spec-simple echoes the prompt (and a BOM, when the prompt file
had one), llama-completion does not (--no-display-prompt), so a matching prefix is stripped.
"""
import sys, os

d = sys.argv[1]
prompt_file = sys.argv[2]
tags = sys.argv[3:]
with open(prompt_file, "rb") as f:
    prompt = f.read().decode("utf-8").replace("\r\n", "\n")   # keep the BOM char if present
bom = "\ufeff"

texts = {}
for t in tags:
    with open(os.path.join(d, t + ".stdout.txt"), encoding="utf-8", errors="replace") as f:
        s = f.read().replace("\r\n", "\n").lstrip("\n")
    for cand in (bom + prompt, prompt):
        if s.startswith(cand):
            s = s[len(cand):]
            break
    s = s.lstrip("\r\n")
    texts[t] = s
    print(f"{t:16s} gen_len={len(s):5d} head={s[:70]!r}")

base = tags[0]
for t in tags[1:]:
    a, b = texts[base], texts[t]
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    print(f"\n{base} vs {t}: identical={a == b} common prefix {n} chars")
    print(f"   {base}: ...{a[max(0,n-30):n+40]!r}")
    print(f"   {t}: ...{b[max(0,n-30):n+40]!r}")
