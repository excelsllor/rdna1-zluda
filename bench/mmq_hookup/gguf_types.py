"""Minimal GGUF header reader: tensor name -> type id counts. No ggml, no GPU."""
import struct
import sys
from collections import Counter

GGML_TYPE = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 39: "BF16", 40: "Q4_0_4_4", 44: "Q4_K_T",
}

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rstr(f):
    n = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, t):
    if t in (T_U8, T_I8, T_BOOL):
        f.read(1)
    elif t in (T_U16, T_I16):
        f.read(2)
    elif t in (T_U32, T_I32, T_F32):
        f.read(4)
    elif t in (T_U64, T_I64, T_F64):
        f.read(8)
    elif t == T_STR:
        rstr(f)
    elif t == T_ARR:
        et = rd(f, "I")
        n = rd(f, "Q")
        for _ in range(n):
            skip_val(f, et)
    else:
        raise ValueError("bad type %d" % t)


def main(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", magic
        ver = rd(f, "I")
        n_tensors = rd(f, "Q")
        n_kv = rd(f, "Q")
        for _ in range(n_kv):
            rstr(f)
            skip_val(f, rd(f, "I"))
        types = Counter()
        names = []
        for _ in range(n_tensors):
            name = rstr(f)
            nd = rd(f, "I")
            dims = [rd(f, "Q") for _ in range(nd)]
            tt = rd(f, "I")
            rd(f, "Q")  # offset
            types[tt] += 1
            if tt not in (0, 1, 39):
                names.append((name, GGML_TYPE.get(tt, "t%d" % tt), dims))
        print("%s: v%d tensors=%d" % (path, ver, n_tensors))
        for tt, c in sorted(types.items()):
            print("  %-8s x%d" % (GGML_TYPE.get(tt, "t%d" % tt), c))
        for n, t, d in names[:6]:
            print("  e.g. %-40s %-7s %s" % (n, t, d))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
