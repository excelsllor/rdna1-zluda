import sys
sys.path.insert(0, r"D:\Ai_Progs\Zluda\bench\rq4")
import rq4_requant as R
from pathlib import Path
srcs,_ = R.open_safetensors(Path(r"D:\models_llm\Qwen2.5-0.5B-Instruct"))
for t in srcs:
    if t.n_rows>1 and t.dtype in ("F16","BF16","F32"):
        print(f"{t.name:45s} {t.dtype:5s} {t.n_rows:6d} x {t.K:5d}")
