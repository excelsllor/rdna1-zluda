"""Per-tensor byte inventory of a GGUF, grouped into decode components.

Reads only the header / metadata / tensor table. No GPU, no model load.
"""
import struct, sys, collections

# type id -> (block_size_elems, bytes_per_block)
BLK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (34, 34), 9: (1, 4), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66),
}
TNAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
         8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
         14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
         24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
         30: "BF16", 34: "TQ1_0", 35: "TQ2_0"}


class R:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def i32(self):
        return struct.unpack("<i", self.f.read(4))[0]

    def s(self):
        n = self.u64()
        return self.f.read(n).decode("utf-8", "replace")

    def val(self, t):
        if t in (0, 1, 2, 3, 4, 5, 6, 7):
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                   6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.s()
        if t == 9:
            at = self.u32()
            n = self.u64()
            return [self.val(at) for _ in range(n)]
        raise ValueError(t)


def main(path):
    f = open(path, "rb")
    sz = f.seek(0, 2)
    f.seek(0)
    magic = f.read(4)
    assert magic == b"GGUF", magic
    r = R(f)
    ver = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    md = {}
    for _ in range(n_kv):
        k = r.s()
        t = r.u32()
        v = r.val(t)
        md[k] = v
    tensors = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        ne = [r.u64() for _ in range(nd)]
        tt = r.u32()
        off = r.u64()
        tensors.append((name, ne, tt, off))

    by = []
    for name, ne, tt, off in tensors:
        n = 1
        for d in ne:
            n *= d
        bs, bb = BLK[tt]
        assert n % bs == 0, (name, n, bs)
        nbytes = n // bs * bb
        by.append((name, ne, tt, nbytes))

    tot = sum(b[3] for b in by)

    def comp(name):
        if "token_embd" in name or "output.weight" in name:
            return "output_proj / lm_head (tied tok_embd)"
        if name in ("output_norm.weight",):
            return "output_norm (2048)"
        if "attn_norm" in name or "ffn_norm" in name:
            return "norms (2048 each)"
        if "attn_q" in name or "attn_k" in name or "attn_v" in name:
            return "attn qkv matvecs"
        if "attn_output" in name:
            return "attn out matvec"
        if "ffn_gate" in name or "ffn_up" in name:
            return "ffn gate+up matvecs"
        if "ffn_down" in name:
            return "ffn down matvec"
        return "other:" + name

    agg = collections.defaultdict(lambda: [0, 0])
    for name, ne, tt, nbytes in by:
        c = comp(name)
        agg[c][0] += nbytes
        agg[c][1] += 1

    print(f"file {path}  size {sz/1e9:.4f} GB  tensors {n_tensors}  kv {n_kv}")
    print(f"n_vocab={md.get('tokenizer.ggml.tokens') and len(md['tokenizer.ggml.tokens'])}"
          f" n_embd={md.get('gemma.embedding_length')} n_layer={md.get('gemma.block_count')}"
          f" n_ff={md.get('gemma.feed_forward_length')} n_head={md.get('gemma.attention.head_count')}"
          f" n_head_kv={md.get('gemma.attention.head_count_kv')}")
    print(f"sum tensor bytes {tot/1e9:.4f} GB")
    print()
    print(f"{'component':46s} {'bytes (MB)':>12s} {'% of weights':>13s} {'ntensors':>9s}  types")
    for c in sorted(agg, key=lambda k: -agg[k][0]):
        nb, cnt = agg[c]
        types = sorted({TNAME[t] for n, ne, t, x in by if comp(n) == c})
        print(f"{c:46s} {nb/1e6:12.3f} {100*nb/tot:12.2f}% {cnt:9d}  {','.join(types)}")
    print()
    print("per-tensor detail:")
    for name, ne, tt, nbytes in by:
        print(f"  {name:40s} {str(ne):28s} {TNAME[tt]:6s} {nbytes/1e6:9.3f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
