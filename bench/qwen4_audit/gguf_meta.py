#!/usr/bin/env python3
"""Standalone GGUF header/tensor-inventory reader (no third-party libs).

Reads only the header + tensor-info table of a (possibly split) GGUF, then
reports the layout of the file: metadata, per-tensor type/shape/nbytes and
aggregate byte splits (experts vs. non-experts) that the VRAM plan needs.

Usage: python gguf_meta.py <file.gguf> [--json out.json] [--all-kv]
"""
import sys, os, struct, json, collections

# ggml type id -> (name, block_size, type_size bytes per block)
GGML_TYPES = {
    0:  ("f32",     1,   4),
    1:  ("f16",     1,   2),
    2:  ("q4_0",    32,  18),
    3:  ("q4_1",    32,  20),
    6:  ("q5_0",    32,  22),
    7:  ("q5_1",    32,  24),
    8:  ("q8_0",    32,  34),
    9:  ("q8_1",    32,  36),
    10: ("q2_K",    256, 84),
    11: ("q3_K",    256, 110),
    12: ("q4_K",    256, 144),
    13: ("q5_K",    256, 176),
    14: ("q6_K",    256, 210),
    15: ("q8_K",    256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs",  256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s",   256, 50),
    20: ("iq4_nl",  32,  18),
    21: ("iq3_s",   256, 110),
    22: ("iq2_s",   256, 82),
    23: ("iq4_xs",  256, 136),
    24: ("i8",      1,   1),
    25: ("i16",     1,   2),
    26: ("i32",     1,   4),
    27: ("i64",     1,   8),
    28: ("f64",     1,   8),
    29: ("iq1_m",   256, 56),
    30: ("bf16",    1,   2),
    34: ("tq1_0",   256, 54),
    35: ("tq2_0",   256, 66),
    39: ("mxfp4",   32,  17),
    40: ("nvfp4",   64,  36),
    41: ("q1_0",    128, 18),
    42: ("q2_0",    64,  18),
    43: ("f8_e4m3", 32,  33),
    44: ("q4_K_T",  256, 144),   # local fork: transposed q4_K, same block bytes
}

# GGUF metadata value types
GGUF_T_UINT8, GGUF_T_INT8, GGUF_T_UINT16, GGUF_T_INT16 = 0, 1, 2, 3
GGUF_T_UINT32, GGUF_T_INT32, GGUF_T_FLOAT32 = 4, 5, 6
GGUF_T_BOOL, GGUF_T_STRING, GGUF_T_ARRAY, GGUF_T_UINT64, GGUF_T_INT64, GGUF_T_FLOAT64 = 7, 8, 9, 10, 11, 12

_SCALAR = {
    GGUF_T_UINT8: ("<B", 1), GGUF_T_INT8: ("<b", 1),
    GGUF_T_UINT16: ("<H", 2), GGUF_T_INT16: ("<h", 2),
    GGUF_T_UINT32: ("<I", 4), GGUF_T_INT32: ("<i", 4),
    GGUF_T_FLOAT32: ("<f", 4), GGUF_T_BOOL: ("<?", 1),
    GGUF_T_UINT64: ("<Q", 8), GGUF_T_INT64: ("<q", 8), GGUF_T_FLOAT64: ("<d", 8),
}


class Reader:
    def __init__(self, f, limit=None):
        self.f = f
        self.limit = limit  # do not read past this many bytes (header only)

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"wanted {n} bytes, got {len(b)}")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def i64(self):
        return struct.unpack("<q", self.read(8))[0]

    def string(self):
        n = self.u64()
        if n > 1 << 30:
            raise ValueError(f"implausible string length {n}")
        return self.read(n).decode("utf-8", "replace")

    def value(self, vtype, depth=0):
        if vtype in _SCALAR:
            fmt, n = _SCALAR[vtype]
            return struct.unpack(fmt, self.read(n))[0]
        if vtype == GGUF_T_STRING:
            return self.string()
        if vtype == GGUF_T_ARRAY:
            etype = self.u32()
            n = self.u64()
            if n > 1 << 28:
                raise ValueError(f"implausible array length {n}")
            # keep huge tokenizer arrays cheap: only their shape matters
            if etype == GGUF_T_STRING and n > 32:
                for _ in range(n):
                    ln = self.u64()
                    self.read(ln)
                return {"__array__": "string", "len": n}
            if etype == GGUF_T_ARRAY:
                return [self.value(etype, depth + 1) for _ in range(n)]
            if etype in _SCALAR and n > 64 and depth == 0:
                fmt, sz = _SCALAR[etype]
                raw = self.read(sz * n)
                vals = list(struct.unpack("<" + fmt[1] * n, raw))
                return vals
            return [self.value(etype, depth + 1) for _ in range(n)]
        raise ValueError(f"unknown gguf value type {vtype}")


def tensor_nbytes(ne, tid, file_size=None):
    """Exact nbytes from ggml block math; returns (nbytes, name)."""
    name, bs, ts = GGML_TYPES.get(tid, (f"type{tid}", 1, 1))
    n = 1
    for d in ne:
        n *= d
    if n % bs:
        return None, name
    return n // bs * ts, name


def main():
    path = sys.argv[1]
    as_json = None
    show_all_kv = False
    args = sys.argv[2:]
    for i, a in enumerate(args):
        if a == "--json":
            as_json = args[i + 1]
        if a == "--all-kv":
            show_all_kv = True

    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise SystemExit(f"not a GGUF file: {magic!r}")
        r = Reader(f)
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()

        print(f"file      : {path}")
        print(f"size      : {fsize:,} bytes ({fsize/2**30:.2f} GiB)")
        print(f"gguf ver  : {version}")
        print(f"n_tensors : {n_tensors}")
        print(f"n_kv      : {n_kv}")

        kv = {}
        order = []
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            val = r.value(vtype)
            kv[key] = val
            order.append(key)

        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            ne = [r.u64() for _ in range(n_dims)]
            tid = r.u32()
            off = r.u64()
            tensors.append({"name": name, "ne": ne, "type": tid, "offset": off})

        data_start = f.tell()
        # pad to the 32-byte alignment the writer uses
        pad = (-data_start) % 32
        data_start += pad

    # ---- metadata printout -------------------------------------------------
    keys_of_interest = [k for k in kv
                        if not k.startswith("tokenizer.")
                        or k.endswith(".tokens") is False and False]
    print("\n=== metadata (non-tokenizer) ===")
    for k in order:
        if k.startswith("tokenizer.") and not show_all_kv:
            v = kv[k]
            if isinstance(v, dict) and v.get("__array__") == "string":
                print(f"{k} = <{v['len']} strings>")
            elif isinstance(v, list) and len(v) > 32:
                print(f"{k} = <{len(v)} values>")
            else:
                print(f"{k} = {v}")
            continue
        v = kv[k]
        if isinstance(v, list) and len(v) > 64:
            print(f"{k} = <{len(v)} values, head {v[:8]}>")
        else:
            print(f"{k} = {v}")

    # ---- tensor inventory -------------------------------------------------
    by_type = collections.Counter()
    bytes_by_type = collections.Counter()
    tot = 0
    mismatches = []
    for t in tensors:
        nb, tname = tensor_nbytes(t["ne"], t["type"])
        t["nbytes"] = nb
        t["tname"] = tname
        if nb is None:
            mismatches.append((t["name"], t["ne"], t["type"]))
            continue
        by_type[tname] += 1
        bytes_by_type[tname] += nb
        tot += nb

    print("\n=== type histogram ===")
    print(f"{'type':10s} {'count':>6s} {'bytes':>16s} {'GiB':>8s}")
    for tname, c in by_type.most_common():
        b = bytes_by_type[tname]
        print(f"{tname:10s} {c:6d} {b:16,d} {b/2**30:8.3f}")
    print(f"{'TOTAL':10s} {sum(by_type.values()):6d} {tot:16,d} {tot/2**30:8.3f}")

    # offset sanity: sizes from the offset table vs. block math
    by_off = sorted(tensors, key=lambda t: t["offset"])
    for i, t in enumerate(by_off):
        nxt = by_off[i + 1]["offset"] if i + 1 < len(by_off) else (fsize - data_start)
        delta = nxt - t["offset"]
        if t["nbytes"] is not None and abs(delta - t["nbytes"]) > 64:
            mismatches.append((t["name"], t["ne"], t["type"],
                               f"offset-delta {delta} vs blockmath {t['nbytes']}"))

    def is_expert(t):
        return "_exps" in t["name"]

    exp = [t for t in tensors if is_expert(t)]
    nex = [t for t in tensors if not is_expert(t)]
    e_bytes = sum(t["nbytes"] or 0 for t in exp)
    n_bytes = sum(t["nbytes"] or 0 for t in nex)
    print("\n=== expert / non-expert split ===")
    print(f"expert tensors    : {len(exp):5d} {e_bytes:16,d} {e_bytes/2**30:8.3f} GiB")
    print(f"non-expert tensors: {len(nex):5d} {n_bytes:16,d} {n_bytes/2**30:8.3f} GiB")
    print(f"total             : {len(tensors):5d} {e_bytes+n_bytes:16,d} {(e_bytes+n_bytes)/2**30:8.3f} GiB")

    # biggest non-expert tensors
    print("\n=== largest non-expert tensors ===")
    for t in sorted(nex, key=lambda t: -(t["nbytes"] or 0))[:20]:
        print(f"{t['name']:64s} {t['tname']:8s} {str(t['ne']):32s} {(t['nbytes'] or 0)/2**20:10.2f} MiB")

    print("\n=== largest expert tensors ===")
    for t in sorted(exp, key=lambda t: -(t["nbytes"] or 0))[:8]:
        print(f"{t['name']:64s} {t['tname']:8s} {str(t['ne']):32s} {(t['nbytes'] or 0)/2**20:10.2f} MiB")

    if mismatches:
        print("\n=== size mismatches / unknown types (first 20) ===")
        for m in mismatches[:20]:
            print("  ", m)

    if as_json:
        with open(as_json, "w", encoding="utf-8") as out:
            json.dump({"path": path, "size": fsize, "version": version,
                       "kv": {k: (v if not isinstance(v, dict) else v) for k, v in kv.items()},
                       "tensors": tensors,
                       "type_histogram": dict(by_type),
                       "bytes_by_type": dict(bytes_by_type),
                       "expert_bytes": e_bytes, "non_expert_bytes": n_bytes,
                       "mismatches": [list(map(str, m)) for m in mismatches]},
                      out, ensure_ascii=False, indent=1)
        print(f"\njson written: {as_json}")


if __name__ == "__main__":
    main()
