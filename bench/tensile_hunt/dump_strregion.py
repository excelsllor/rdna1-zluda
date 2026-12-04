p = r"D:\Ai_Progs\rocm-sdk\bin\rocblas.dll"
data = open(p,'rb').read()
start = 0x1073000; end = 0x1078000
seg = data[start:end]
out=[]
cur=[]
for i,c in enumerate(seg):
    if 32 <= c < 127:
        cur.append(chr(c))
    else:
        if len(cur) >= 6:
            out.append((start+i-len(cur), ''.join(cur)))
        cur=[]
if len(cur)>=6: out.append((start+len(seg)-len(cur), ''.join(cur)))
for off,s in out:
    print(f"0x{off:x}: {s}")
