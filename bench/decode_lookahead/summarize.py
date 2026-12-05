"""Summarise the decode_lookahead logs into a table + a divergence analysis."""

import glob
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def main():
    print("=== per-run table ===")
    allrows = []
    for f in sorted(glob.glob(str(HERE / "logs" / "sweep-*.json"))):
        d = load(f)
        print(f"\n# {pathlib.Path(f).name}   prompt={d['prompt']} n={d['n']} fa={d['fa']} kv={d['kv']}")
        for r in d["rows"]:
            na = r.get("n_accept") or []
            n = r.get("n_out")
            acc = (r.get("accept_pct") or [None])[0]
            la = f"{na[0]}/{n}" if na else "-"
            m = r.get("match_ref") or {}
            print(f"  {r['side']:9s} {str(pathlib.Path(r['exe']).stem if r['exe'] else '-'):22s} "
                  f"{str(r['tok_s'])[:6]:>6s} tok/s  n={n}  lookahead_acc={la:>7s} "
                  f"lookup_acc={acc}  match={m.get('prefix_frac')}  ng={r.get('ngram')}  kv={r.get('kv_mib')}  "
                  f"buf={r.get('buf_mib')}")
            allrows.append((pathlib.Path(f).stem, r))

    # do the lookahead variants agree with each other?
    print("\n=== do the lookahead variants agree with each other? (prose) ===")
    gen = {}
    for f in sorted(glob.glob(str(HERE / "logs" / "2257*-*.gen.txt"))):
        gen[pathlib.Path(f).stem] = pathlib.Path(f).read_text(encoding="utf-8", errors="replace")
    keys = [k for k in gen if "prose" in k]
    for k in keys:
        print(f"  {k:58s} {len(gen[k]):5d} chars  {gen[k][:60]!r}")
    if keys:
        base = gen[keys[0]]
        for k in keys[1:]:
            t = gen[k]
            i = 0
            for a, b in zip(base, t):
                if a != b:
                    break
                i += 1
            print(f"  vs {k[:50]:50s} common_prefix={i} chars")

    print("\n=== where does the first difference sit? (plain reference) ===")
    ref = (HERE / "logs" / "225741-plain-prose-r0.gen.txt").read_text(encoding="utf-8", errors="replace")
    for k in keys:
        t = gen[k]
        i = 0
        for a, b in zip(ref, t):
            if a != b:
                break
            i += 1
        if i >= min(len(ref.strip()), len(t.strip())):
            print(f"  {k[:52]:52s} identical to plain greedy ({len(t.strip())} chars)")
        else:
            print(f"  {k[:52]:52s} diverges at char {i}")
            print(f"    plain: ...{ref[max(0,i-40):i+30]!r}")
            print(f"    cand : ...{t[max(0,i-40):i+30]!r}")

    print("\n=== KV cache / buffer sizes seen in the logs ===")
    for f in sorted(glob.glob(str(HERE / "logs" / "*.log"))):
        txt = pathlib.Path(f).read_text(encoding="utf-8", errors="replace")
        keep = [ln.strip() for ln in txt.splitlines()
                if ("KV cache" in ln or "kv cache" in ln.lower() and "size" in ln.lower()
                    or "buffer size" in ln) and "MiB" in ln]
        if keep:
            print(f"\n# {pathlib.Path(f).name}")
            for ln in keep[:6]:
                print("   ", ln[:170])


if __name__ == "__main__":
    main()
