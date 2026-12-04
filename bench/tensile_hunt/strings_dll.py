import re
p = r"D:\Ai_Progs\rocm-sdk\bin\rocblas.dll"
data = open(p,'rb').read()
print("dll size", len(data))
def ctx(pat, span=400, maxhits=6):
    b = pat.encode() if isinstance(pat,str) else pat
    idx = 0; n=0
    while True:
        i = data.find(b, idx)
        if i < 0: break
        n += 1
        seg = data[max(0,i-120):i+span]
        s = ''.join(chr(c) if 32 <= c < 127 else '.' for c in seg)
        print(f"--- hit {n} @0x{i:x} for {pat!r}")
        print(s)
        idx = i+1
        if n >= maxhits: break
    print(f"[total shown {n}]")
for pat in ["f16_r","TENSILE_GEMM_OVERRIDE","gemm_override","OVERRIDE_PATH"]:
    ctx(pat, maxhits=4)
