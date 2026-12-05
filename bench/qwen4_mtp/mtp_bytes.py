import sys, gguf
for path in sys.argv[1:]:
    r = gguf.GGUFReader(path)
    tot = 0; blk40 = 0; rows = []
    for t in r.tensors:
        nb = t.data.nbytes if hasattr(t, "data") else 0
        tot += nb
        if t.name.startswith("blk.40.") or t.name.startswith("blk.41."):
            blk40 += nb
            rows.append((t.name, t.tensor_type.name, nb, list(t.shape)))
    print(f"{path.split(chr(92))[-1]}: tensors {len(r.tensors)}, file bytes {tot/2**30:.2f} GiB, MTP block bytes {blk40/2**20:.1f} MiB")
    rows.sort(key=lambda x: -x[2])
    for n, ty, nb, sh in rows[:8]:
        print(f"   {n:44s} {ty:12s} {nb/2**20:8.1f} MiB  {sh}")
