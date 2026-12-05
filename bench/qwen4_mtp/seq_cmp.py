import io
d = r"D:\Ai_Progs\Zluda\bench\qwen4_mtp\logs\mtp_b3_ncmoe"
p = open(r"D:\Ai_Progs\Zluda\bench\qwen4_mtp\prompt_seq.txt", "rb").read().decode("utf-8").replace("\r\n","\n")
def load(t):
    s = open(f"{d}\\{t}.stdout.txt", "rb").read().decode("utf-8", "replace").replace("\r\n","\n").lstrip("\n")
    return s
for t in ("b3_seq_none","b3_seq_mtp1","b3_seq_mtp3"):
    s = load(t)
    if s.startswith(p):
        g = s[len(p):].lstrip("\n")
    else:
        g = s
        print(f"{t}: NO prompt prefix; starts {s[:40]!r}")
    print(f"{t}: gen {g!r}")
    print()
