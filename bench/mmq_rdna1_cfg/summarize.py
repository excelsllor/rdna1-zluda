"""Summarize bench/mmq_rdna1_cfg/results/*.log (quiet_gate console output) into one table."""
import re, glob, os, sys

LINE = re.compile(
    r'^(?P<test>pp\d+|tg\d+|pp\d+_tb|tg\d+_tb): base (?P<base>[\d.]+) ± (?P<berr>[\d.]+) \| '
    r'cand (?P<cand>[\d.]+) ± (?P<cerr>[\d.]+) \| '
    r'ratio (?P<ratio>n/a|[\d.]+) ± (?P<rerr>n/a|[\d.]+) \| dropped (?P<drop>\d+)/(?P<att>\d+)')

def read_text(path):
    raw = open(path, 'rb').read()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return raw.decode('utf-16', errors='replace')
    try:
        return raw.decode('utf-8', errors='replace')
    except Exception:
        return raw.decode('latin-1', errors='replace')


root = os.path.dirname(os.path.abspath(__file__))
rows = []
for path in sorted(glob.glob(os.path.join(root, 'results', '*.log'))):
    tag = os.path.basename(path)[:-4]
    for line in read_text(path).splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        d = m.groupdict()
        rows.append((tag, d['test'], d['base'], d['berr'], d['cand'], d['cerr'], d['ratio'], d['rerr'], d['drop'], d['att']))

if not rows:
    print('no quiet_gate result lines found')
    sys.exit(1)

print('| block | test | base tok/s | cand tok/s | ratio (cand/base) | dropped |')
print('|---|---|---:|---:|---|---|')
for tag, test, b, be, c, ce, r, re_, drop, att in rows:
    rat = 'n/a' if r == 'n/a' else f'{float(r):.3f} ± {re_}'
    print(f'| `{tag}` | {test} | {b} | {c} | **{rat}** | {drop}/{att} |')
