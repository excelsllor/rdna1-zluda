#!/usr/bin/env python3
"""Q4_K -> Q4_K_T (transposed physical layout) GGUF repacker, 2D and 3D.

Copy of q4kt/tools/q4kt_pack.py with MoE expert tensors (3D [K, N, E]) enabled.

3D layout ("variant A"): every expert is an independent 2D Q4_K_T matrix, the
experts are stored back to back with a constant stride:

    expert e   : [ qs plane (8*N*nkb*16 B) ][ meta plane (N*nkb*16 B) ]
    expert stride = N*nkb*144 B  (= the GGUF nb[2] of a [K,N,E] tensor)

That is exactly the byte range the GGUF already gives to one expert, so the
permutation is a per-expert application of the 2D one and nothing crosses an
expert boundary.  --reverse restores the original file byte for byte and
patches the type back to 12.

Usage:
  python q4kt_pack3d.py --in M.gguf --out M.T.gguf --mode all
  python q4kt_pack3d.py --in M.T.gguf --out M.back.gguf --reverse
  python q4kt_pack3d.py --in M.gguf --list
"""
import argparse
import os
import struct
import sys

import numpy as np

Q4_K = 12
Q4_K_T = 44
META = 16
QS = 128
BLK = META + QS

SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STR = 8
ARR = 9
BOOL = 7


class Gguf:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        assert self.f.read(4) == b"GGUF", "not a GGUF file"
        self.version = self._u32()
        assert self.version == 3, f"unsupported gguf version {self.version}"
        self.n_tensors = self._u64()
        self.n_kv = self._u64()
        self.alignment = 32
        for _ in range(self.n_kv):
            key = self._str().decode("utf-8", "replace")
            vtype = self._u32()
            val = self._value(vtype)
            if key == "general.alignment":
                self.alignment = int(val)
        self.infos = []
        for _ in range(self.n_tensors):
            name = self._str().decode("utf-8", "replace")
            n_dims = self._u32()
            dims = [self._u64() for _ in range(n_dims)]
            type_pos = self.f.tell()
            ttype = self._u32()
            off = self._u64()
            self.infos.append(dict(name=name, dims=dims, type=ttype, offset=off,
                                   type_pos=type_pos))
        self.data_start = (self.f.tell() + self.alignment - 1) // self.alignment * self.alignment
        self.f.close()

    # --- primitive readers -------------------------------------------------
    def _u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def _str(self):
        n = self._u64()
        return self.f.read(n)

    def _value(self, vtype):
        if vtype in SCALAR_SIZE:
            fmt = {1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q", 11: "q", 12: "d"}.get(vtype, "B")
            return struct.unpack("<" + fmt, self.f.read(SCALAR_SIZE[vtype]))[0]
        if vtype == STR:
            return self._str()
        if vtype == ARR:
            atype = self._u32()
            alen = self._u64()
            if atype == STR:
                for _ in range(alen):
                    self._str()
                return None
            if atype in SCALAR_SIZE:
                self.f.seek(SCALAR_SIZE[atype] * alen, 1)
                return None
            raise ValueError(f"bad array element type {atype}")
        raise ValueError(f"bad value type {vtype}")


def nb_of(dims):
    n = 1
    for d in dims:
        n *= d
    return n


# ---------------------------------------------------------------------------
# 2D layout (identical to q4kt/tools/q4kt_pack.py)
# ---------------------------------------------------------------------------

def pack_tensor(raw, nrows, nkb):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nkb, BLK)
    qs = b[:, :, META:].reshape(nrows, nkb, 8, META)
    qs_t = np.ascontiguousarray(qs.transpose(1, 2, 0, 3))          # [kb][g][row][16]
    meta_t = np.ascontiguousarray(b[:, :, :META].transpose(1, 0, 2))  # [kb][row][16]
    return qs_t.tobytes() + meta_t.tobytes()


def unpack_tensor(raw, nrows, nkb):
    qs_sz = nrows * nkb * 8 * META
    qs_t = np.frombuffer(raw, dtype=np.uint8, count=qs_sz).reshape(nkb, 8, nrows, META)
    meta_t = np.frombuffer(raw, dtype=np.uint8, offset=qs_sz,
                           count=nrows * nkb * META).reshape(nkb, nrows, META)
    out = np.empty((nrows, nkb, BLK), dtype=np.uint8)
    out[:, :, :META] = meta_t.transpose(1, 0, 2)
    out[:, :, META:] = qs_t.transpose(2, 0, 1, 3).reshape(nrows, nkb, QS)
    return out.tobytes()


# ---------------------------------------------------------------------------
# 3D layout (variant A: one independent 2D matrix per expert, back to back)
# ---------------------------------------------------------------------------

def pack_tensor3(raw, n_expert, nrows, nkb):
    """[E][N][nkb][144] row-major Q4_K -> per-expert independent transposed 2D blocks."""
    stride = nrows * nkb * BLK
    assert len(raw) == n_expert * stride, (len(raw), n_expert, stride)
    out = bytearray()
    for e in range(n_expert):
        out += pack_tensor(raw[e * stride:(e + 1) * stride], nrows, nkb)
    return bytes(out)


def unpack_tensor3(raw, n_expert, nrows, nkb):
    stride = nrows * nkb * BLK
    assert len(raw) == n_expert * stride, (len(raw), n_expert, stride)
    out = bytearray()
    for e in range(n_expert):
        out += unpack_tensor(raw[e * stride:(e + 1) * stride], nrows, nkb)
    return bytes(out)


def tensor_geom(t):
    """-> (kind, E, N, nkb, nbytes) or None when unsupported."""
    dims = t["dims"]
    if len(dims) not in (2, 3) or dims[0] % 256 != 0:
        return None
    n_expert = dims[2] if len(dims) == 3 else 1
    nrows, nkb = dims[1], dims[0] // 256
    return (len(dims), n_expert, nrows, nkb, n_expert * nrows * nkb * BLK)


def repack(raw, geom, reverse):
    kind, E, N, nkb, _ = geom
    if kind == 2:
        return unpack_tensor(raw, N, nkb) if reverse else pack_tensor(raw, N, nkb)
    return unpack_tensor3(raw, E, N, nkb) if reverse else pack_tensor3(raw, E, N, nkb)


def select(names, mode):
    if mode == "all":
        return [n for n in names if True]
    if mode == "lmhead_gu":
        return [n for n in names
                if n == "token_embd.weight" or n.endswith(".ffn_gate.weight")
                or n.endswith(".ffn_up.weight")]
    if mode == "lmhead":
        return [n for n in names if n == "token_embd.weight"]
    if mode == "gateup":
        return [n for n in names if n.endswith(".ffn_gate.weight") or n.endswith(".ffn_up.weight")]
    if mode == "experts":
        return [n for n in names if "_exps" in n]
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst")
    ap.add_argument("--mode", default="all")
    ap.add_argument("--only", default=None, help="comma-separated tensor-name substrings")
    ap.add_argument("--exclude", default=None, help="drop tensors whose name contains this")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-dims", type=int, default=3,
                    help="skip tensors with more than N dims (2 = 2D only, 3 = MoE experts too)")
    args = ap.parse_args()

    g = Gguf(args.src)
    if args.list:
        for t in g.infos:
            print(f"{t['name']:40s} type={t['type']:3d} dims={t['dims']}")
        return

    src_type, dst_type = (Q4_K_T, Q4_K) if args.reverse else (Q4_K, Q4_K_T)
    picks = select([t["name"] for t in g.infos], args.mode) if not args.reverse else None
    if args.only:
        subs = [s for s in args.only.split(",") if s]
        allnames = [t["name"] for t in g.infos]
        picks = [n for n in allnames if any(s in n for s in subs)]
    if args.exclude:
        picks = [n for n in picks if args.exclude not in n]
    by_name = {t["name"]: t for t in g.infos}
    if args.reverse:
        targets = [t for t in g.infos if t["type"] == Q4_K_T]
    else:
        targets = [by_name[n] for n in picks if by_name[n]["type"] == src_type
                   and len(by_name[n]["dims"]) <= args.max_dims]
        skipped = [by_name[n]["name"] for n in picks if by_name[n]["type"] == src_type
                   and len(by_name[n]["dims"]) > args.max_dims]
        if skipped:
            print(f"skip {len(skipped)} tensor(s) with >{args.max_dims} dims, e.g. {skipped[:3]}")
    if not targets:
        sys.exit("no tensors selected")

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    with open(args.src, "rb") as fi, open(args.dst, "wb") as fo:
        fo.write(fi.read())
    # patch payload in place
    with open(args.dst, "r+b") as f:
        f.seek(0, 2)
        fsize = f.tell()
        total = 0
        for t in targets:
            geom = tensor_geom(t)
            if geom is None:
                sys.exit(f"unsupported tensor {t['name']} dims={t['dims']}")
            kind, n_expert, nrows, nkb, nbytes = geom
            pos = g.data_start + t["offset"]
            assert pos + nbytes <= fsize, (t["name"], pos, nbytes, fsize)
            f.seek(pos)
            raw = f.read(nbytes)
            new = repack(raw, geom, args.reverse)
            assert len(new) == nbytes
            f.seek(pos)
            f.write(new)
            f.seek(t["type_pos"])
            f.write(struct.pack("<I", dst_type))
            total += nbytes
            tag = f"E={n_expert:4d} " if kind == 3 else "        "
            print(f"  {t['name']:34s} {tag}N={nrows:6d} K={nkb*256:5d} nkb={nkb:3d} {nbytes/1e6:8.2f} MB")
    print(f"packed {len(targets)} tensors, {total/1e6:.1f} MB, type {src_type}->{dst_type}")


if __name__ == "__main__":
    main()
