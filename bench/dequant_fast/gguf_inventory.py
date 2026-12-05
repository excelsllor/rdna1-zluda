#!/usr/bin/env python3
"""Exact GGUF tensor inventory: which quant types are dequantised by the
dequant+hipBLAS route, how many elements, how much fp16 traffic that implies.

Pure-python GGUF v3 reader (metadata is skipped, not interpreted).
"""
import struct, sys, json

GGML_TYPE_NAMES = {
    0:"f32",1:"f16",2:"q4_0",3:"q4_1",6:"q5_0",7:"q5_1",8:"q8_0",9:"q8_1",
    10:"q2_K",11:"q3_K",12:"q4_K",13:"q5_K",14:"q6_K",15:"q8_K",
    16:"iq2_xxs",17:"iq2_xs",18:"iq3_xxs",19:"iq1_s",20:"iq4_nl",21:"iq3_s",
    22:"iq2_s",23:"iq4_xs",24:"i8",25:"i16",26:"i32",27:"i64",28:"f64",
    29:"iq1_m",30:"bf16",34:"tq1_0",35:"tq2_0",39:"mxfp4",
}
# bytes per block / block size, for the types we care about
TYPE_SIZE = {2:(18,32),3:(20,32),6:(22,32),7:(24,32),8:(34,32),9:(36,32),
             10:(84,256),11:(110,256),12:(144,256),13:(176,256),14:(210,256),15:(292,256),
             0:(4,1),1:(2,1),30:(2,1)}

class R:
    def __init__(self, f): self.f = f
    def u32(self): return struct.unpack("<I", self.f.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.f.read(8))[0]
    def i32(self): return struct.unpack("<i", self.f.read(4))[0]
    def s(self):
        n = self.u64(); return self.f.read(n).decode("utf-8", "replace")

SKIP = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def skip_value(r, t):
    if t in SKIP:
        r.f.read(SKIP[t])
    elif t == 8:
        r.s()
    elif t == 9:
        et = r.u32(); n = r.u64()
        if et in SKIP:
            r.f.read(SKIP[et]*n)
        elif et == 8:
            for _ in range(n): r.s()
        else:
            raise ValueError("array of type %d" % et)
    else:
        raise ValueError("kv type %d" % t)

def main(path):
    with open(path, "rb") as f:
        r = R(f)
        magic = f.read(4)
        assert magic == b"GGUF", magic
        ver = r.u32(); nt = r.u64(); nkv = r.u64()
        for _ in range(nkv):
            key = r.s(); t = r.u32(); skip_value(r, t)
        tensors = []
        for _ in range(nt):
            name = r.s(); nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            t = r.u32(); off = r.u64()
            ne = 1
            for d in dims: ne *= d
            tensors.append((name, dims, t, ne))
    total = {}
    rows = []
    for name, dims, t, ne in tensors:
        tn = GGML_TYPE_NAMES.get(t, str(t))
        total[tn] = total.get(tn, 0) + ne
        rows.append((name, tn, dims, ne))
    print(f"{path}: {nt} tensors")
    print("elements by type:", json.dumps(total, indent=None))
    # fp16 copy traffic per prefill = 2 bytes per dequantised element
    nq = sum(v for k, v in total.items() if k in ("q2_K","q3_K","q4_K","q5_K","q6_K","q8_0"))
    print(f"K-quant/Q8_0 elements: {nq/1e9:.3f} G  -> fp16 copy {2*nq/1e9:.2f} GB")
    print("largest tensors:")
    for name, tn, dims, ne in sorted(rows, key=lambda x: -x[3])[:8]:
        print(f"  {name:40s} {tn:6s} {dims} {ne/1e6:.1f}M")
    print("tensors that are NOT the dominant type:")
    dom = max(total.items(), key=lambda kv: kv[1])[0]
    for name, tn, dims, ne in rows:
        if tn != dom and ne > 1e5:
            print(f"  {name:40s} {tn:6s} {dims} {ne/1e6:.2f}M")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
