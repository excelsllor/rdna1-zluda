# split_ptx.py -- split a cuobjdump/nvcc PTX dump into (preamble, [per-entry]) and
# write one module = header + preamble + a single .entry, so a single kernel can be
# loaded through ZLUDA alone (used to time the translation of one FA-MMA kernel).
import sys

DIRECTIVE_STARTS = ['.entry', '.func', '.visible', '.weak', '.extern .func',
                    '.global', '.const', '.alias', '.module']

HEADER = '.version 9.2\n.target sm_86\n.address_size 64\n'


def is_start(line):
    for p in DIRECTIVE_STARTS:
        if line.startswith(p):
            if len(line) == len(p):
                return True
            ch = line[len(p)]
            return not (ch.isalnum() or ch == '_')
    return False


def main():
    src, out, needle = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
    lines = open(src, 'rb').read().decode('utf-8', 'replace').splitlines()
    chunks, cur = [], None
    for line in lines:
        if is_start(line):
            if cur is not None:
                chunks.append(cur)
            cur = [line]
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        chunks.append(cur)
    preamble = [l for c in chunks if not c[0].startswith('.entry') for l in c]
    entries = [c for c in chunks if c[0].startswith('.entry')]
    print('%d chunks, %d entries' % (len(chunks), len(entries)))
    picked = None
    for c in entries:
        body = '\n'.join(c)
        name = c[0].split('(')[0].split()[-1]
        if needle and needle not in body:
            continue
        if 'mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16' not in body and needle is None:
            continue
        picked = (name, body)
        break
    if not picked and entries:
        picked = (entries[0][0].split('(')[0].split()[-1], '\n'.join(entries[0]))
    if not picked:
        print('no entry found')
        sys.exit(1)
    name, body = picked
    with open(out, 'w') as f:
        f.write(HEADER)
        f.write('\n'.join(preamble))
        f.write('\n')
        f.write(body)
        f.write('\n')
    print('wrote %s with kernel %s' % (out, name))


main()
