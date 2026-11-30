import re, sys, collections
# scan llvm-objdump output: per kernel, max vN / sN referenced (lower bound on regs)
vn = re.compile(r'\bv\[?(\d+)(?::(\d+))?\]?')
sn = re.compile(r'\bs\[?(\d+)(?::(\d+))?\]?')
cur, out = None, collections.OrderedDict()
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = re.match(r'^[0-9a-f]{16} <(.+)>:', line)
    if m:
        cur = m.group(1); out[cur] = [0, 0]
        continue
    if cur is None or '//' in line and not line.strip().startswith(('v_','s_','ds_','global','buffer','flat')):
        pass
    code = line.split('//')[0]
    for mm in vn.finditer(code):
        a = int(mm.group(1)); b = int(mm.group(2)) if mm.group(2) else a
        out[cur][0] = max(out[cur][0], b + 1)
    for mm in sn.finditer(code):
        a = int(mm.group(1)); b = int(mm.group(2)) if mm.group(2) else a
        out[cur][1] = max(out[cur][1], b + 1)
print("%-26s %6s %6s  (max index+1 seen in ISA)" % ("kernel", "VGPR>=", "SGPR>="))
for k, (v, s) in out.items():
    print("%-26s %6d %6d" % (k, v, s))
