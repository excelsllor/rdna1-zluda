import sys, json
sys.path.insert(0, r"D:\Ai_Progs\Zluda\bench\rq4")
import rq4_requant as R
from pathlib import Path
srcs, meta = R.open_gguf(Path(r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"))
print("n tensors", len(srcs))
for t in srcs:
    if t.rows if hasattr(t,'rows') else True:
        pass
seen={}
for t in srcs:
    print(f"{t.name:34s} {t.dtype:6s} n_rows={t.n_rows:7d} K={t.K:6d}")
