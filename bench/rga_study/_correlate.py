# scratch: correlate kernel-descriptor words with msgpack metadata fields
import sys, struct, collections
sys.path.insert(0, r"D:\Ai_Progs\Zluda\bench\rga_study")
from kd_parse import Elf

path = sys.argv[1]
elf = Elf(path)
md = elf.amdhsa_metadata()
by_sym = {k.get(".symbol"): k for k in md["amdhsa.kernels"]}
print("target", md.get("amdhsa.target"), "kernels", len(md["amdhsa.kernels"]))

rows = []
for s in elf.symbols:
    if s["name"].endswith(".kd") and s["size"] == 64:
        sec = elf.sections[s["shndx"]]
        blob = elf.data[sec["offset"] + s["value"]:sec["offset"] + s["value"] + 64]
        k = by_sym.get(s["name"], {})
        words = struct.unpack("<16I", blob)
        rows.append((s["name"], k, words))

print("rows:", len(rows))
for wi in range(16):
    vals = collections.defaultdict(set)
    for name, k, w in rows:
        vals[w[wi]].add((k.get(".vgpr_count"), k.get(".sgpr_count"),
                         k.get(".group_segment_fixed_size"),
                         k.get(".kernarg_segment_size")))
    print("\n--- word %d (%d distinct values)" % (wi, len(vals)))
    for v in sorted(vals)[:14]:
        sample = sorted(vals[v])[:8]
        print("  0x%08x  n=%2d  (vgpr,sgpr,lds,karg): %s" % (v, len(vals[v]), sample))
