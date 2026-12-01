import sys, collections
sys.path.insert(0, r"D:\Ai_Progs\Zluda\bench\q4kt")
import q4kt_pack as P

g = P.Gguf(r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf.T-all-no-te.gguf")
c = collections.Counter()
for t in g.infos:
    c[t["type"]] += 1
print("type histogram:", dict(c))
tot = 0
for t in g.infos:
    if t["type"] == 44:
        nbytes = t["dims"][1] * (t["dims"][0] // 256) * 144
        tot += nbytes
        print(f"{t['name']:34s} K={t['dims'][0]:6d} N={t['dims'][1]:6d} nkb={t['dims'][0]//256:3d} {nbytes/1e6:8.2f} MB")
print(f"total Q4_K_T = {tot/1e6:.1f} MB")
