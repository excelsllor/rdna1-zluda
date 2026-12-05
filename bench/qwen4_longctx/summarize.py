#!/usr/bin/env python3
"""Summarise one block of bench/qwen4_longctx.

    py -3.11 summarize.py b1-ctxsweep

Reads logs/<tag>.runs.csv, the per-run raw stdout/stderr (logs/<tag>__<name>.out|.err) and the
3 s sampler (logs/<tag>.sampler.csv) and prints, per run: rc, loader KV geometry, weights on
card, the GPU peaks inside that run's own time window, and the decode/prefill rates that the
tool itself printed.  Nothing is recomputed from arithmetic -- the loader's numbers win.
"""
import csv, os, re, sys, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(ROOT, 'logs')

RE_KV_SIZE   = re.compile(r'llama_kv_cache: size =\s*([\d.]+) MiB.*?K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB')
RE_KV_BUF    = re.compile(r'llama_kv_cache:\s+(\S+) KV buffer size =\s*([\d.]+) MiB')
RE_ROT       = re.compile(r'n_rot_k = (\d+), n_embd_head_k_all = (-?\d+)')
RE_ROTV      = re.compile(r'n_rot_v = (\d+), n_embd_head_k_all = (-?\d+)')
RE_ROTDIS    = re.compile(r'attention rotation force disabled')
RE_CTX       = re.compile(r'llama_context: n_ctx\s*=\s*(\d+)')
RE_MODELBUF  = re.compile(r'(\S+) model buffer size =\s*([\d.]+) MiB')
RE_COMPBUF   = re.compile(r'(\S+) compute buffer size =\s*([\d.]+) MiB')
RE_LOADTIME  = re.compile(r'load time =\s*([\d.]+) ms')
RE_EVAL      = re.compile(r'eval time =\s*([\d.]+) ms /\s*(\d+) runs\s*\(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\)')
RE_PROMPTEV  = re.compile(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens\s*\(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\)')
RE_PPL       = re.compile(r'Final estimate: PPL =\s*([\d.]+)')
RE_PPL1      = re.compile(r'\[1\](\d+\.\d+)')
RE_BENCHROW  = re.compile(r'^\|\s*[^|]+\|\s*tg128|^\|\s*[^|]+\|\s*pp512')
RE_ERR       = re.compile(r'(error|failed|ggml_abort|assert|out of memory|hipError|invalid)', re.I)


def read_lines(path):
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read().splitlines()
    except OSError:
        return []


def parse_ts(s):
    return datetime.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')


def load_sampler(tag):
    rows = []
    p = os.path.join(LOGS, f'{tag}.sampler.csv')
    if not os.path.exists(p):
        return rows
    with open(p, newline='', encoding='utf-8', errors='replace') as f:
        for r in csv.DictReader(f):
            try:
                r['_t'] = parse_ts(r['time'])
            except (ValueError, KeyError):
                continue
            rows.append(r)
    return rows


def peak(rows, key):
    vals = []
    for r in rows:
        v = r.get(key) or ''
        try:
            vals.append(float(v))
        except ValueError:
            pass
    return max(vals) if vals else None


def minimum(rows, key):
    vals = []
    for r in rows:
        v = r.get(key) or ''
        try:
            vals.append(float(v))
        except ValueError:
            pass
    return min(vals) if vals else None


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else 'b1-ctxsweep'
    runs_p = os.path.join(LOGS, f'{tag}.runs.csv')
    if not os.path.exists(runs_p):
        sys.exit(f'no runs file {runs_p}')
    runs = list(csv.DictReader(open(runs_p, newline='', encoding='utf-8', errors='replace')))
    sampler = load_sampler(tag)

    print(f'# tag {tag}  ({len(runs)} runs, {len(sampler)} sampler rows)')
    print()
    hdr = ('| run | rc | n_ctx | KV loader (K/V type, K MiB, V MiB, total) | weights on card (MiB) '
           '| peak ded | peak shared | min free RAM | decode tok/s | prompt tok/s | rot |')
    print(hdr)
    print('|' + '---|' * 12)
    details = []
    for r in runs:
        name = r['name']
        out = read_lines(os.path.join(LOGS, f'{tag}__{name}.out'))
        err = read_lines(os.path.join(LOGS, f'{tag}__{name}.err'))
        lines = out + err
        blob = '\n'.join(lines)

        kvs = RE_KV_SIZE.findall(blob)
        kv_bufs = RE_KV_BUF.findall(blob)
        kv_txt = '; '.join(f'K {t}:{k}MiB V {v}:{vv}MiB tot {tot}' if (t, v) == (t, v) else ''
                           for tot, t, k, v, vv in kvs) if kvs else ''
        kv_txt = '; '.join(f'{t}/{v} {k}+{vv}={tot}MiB' for tot, t, k, v, vv in kvs)
        if kv_bufs:
            kv_txt += ' | bufs ' + ','.join(f'{b}={s}' for b, s in kv_bufs)
        weights = ''
        mb = RE_MODELBUF.findall(blob)
        for buf, size in mb:
            if buf.startswith('ROCm'):
                weights += f'{buf}:{size} '
        weights = weights.strip()

        ctx = RE_CTX.search(blob)
        rot = 'off' if RE_ROTDIS.search(blob) else 'on'
        nrot = RE_ROT.search(blob)
        nrotv = RE_ROTV.search(blob)
        if nrot:
            rot += f' (n_rot_k={nrot.group(1)}'
            rot += f', n_rot_v={nrotv.group(1)})' if nrotv else ')'

        ev = RE_EVAL.search(blob)
        dec = f'{float(ev.group(4)):.2f} (n={ev.group(2)})' if ev else ''
        pe = RE_PROMPTEV.search(blob)
        pp = f'{float(pe.group(4)):.1f} (n={pe.group(2)})' if pe else ''
        ppl = RE_PPL.search(blob)

        try:
            t0, t1 = parse_ts(r['start']), parse_ts(r['end'])
        except ValueError:
            t0 = t1 = None
        win = [s for s in sampler if t0 and t0 <= s['_t'] <= t1]
        ded = peak(win, 'dedicated_MiB')
        shr = peak(win, 'shared_MiB')
        fr = minimum(win, 'free_RAM_MiB')
        f = lambda x: '' if x is None else f'{x:,.0f}'
        print(f"| {name} | {r['rc']} | {ctx.group(1) if ctx else ''} | {kv_txt} | {weights} "
              f"| {f(ded)} | {f(shr)} | {f(fr)} | {dec} | {pp} | {rot} |")
        if ppl:
            details.append(f'{name}: PPL = {ppl.group(1)}')
        # keep raw evidence that matters
        keep = [l for l in lines if ('llama_kv_cache:' in l or 'rotation' in l or 'model buffer size' in l
                                     or 'compute buffer size' in l or 'KV self size' in l
                                     or 'indexer' in l.lower() or 'RS buffer' in l
                                     or 'memory_recurrent' in l or 'sched_reserve' in l)]
        bench_md = [l for l in lines if l.startswith('|') and ('tg128' in l or 'pp' in l)]
        if bench_md:
            keep += ['BENCH ' + l for l in bench_md]
        details.append(f'--- {name} ({r["exe"]})\n  args: {r["args"]}\n  env: {r["env"]}\n  '
                       + '\n  '.join(keep))
        bad = [l for l in lines if RE_ERR.search(l) and 'invalid' not in l.lower()[:0]]
        bad = [l for l in bad if not l.startswith('llama_model_loader: - kv')][:6]
        if bad:
            details.append('  ERRORS: ' + ' || '.join(bad))
    print()
    print('\n'.join(details))


if __name__ == '__main__':
    main()
