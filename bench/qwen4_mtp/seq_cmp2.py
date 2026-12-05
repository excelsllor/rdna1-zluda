d = r"D:\Ai_Progs\Zluda\bench\qwen4_mtp\logs\mtp_b3_ncmoe"
def load(t):
    return open(f"{d}\\{t}.stdout.txt", "rb").read().decode("utf-8","replace").replace("\r\n","\n").strip("\n")
none = load("b3_seq_none"); m1 = load("b3_seq_mtp1"); m3 = load("b3_seq_mtp3")
print("none len", len(none)); print("none:", repr(none[:200]))
# the plain run does not echo the prompt; find its text inside the spec runs
print("\nplain gen found verbatim in mtp1:", none.split("\n\n\n")[0] in m1)
core = none.split("\n\n\n")[0]
i1 = m1.find(core); i3 = m3.find(core)
print("core len", len(core), "idx in mtp1", i1, "idx in mtp3", i3)
print("\ntail after core, mtp1:", repr(m1[i1+len(core):]))
print("tail after core, mtp3:", repr(m3[i3+len(core):]) if i3>=0 else "not found")
print("\nmtp1 vs mtp3 common prefix:", end=" ")
n=0
while n<min(len(m1),len(m3)) and m1[n]==m3[n]: n+=1
print(n, "of", len(m1), len(m3))
