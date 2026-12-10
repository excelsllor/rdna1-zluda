#!/usr/bin/env python3
"""Minimal read/patch GGUF layer (no re-serialisation, no offset changes).

Only what a byte-preserving post-pass needs: parse the header + KV + tensor
infos, give absolute file offsets of every tensor payload, and patch bytes at
those offsets in place.  Nothing here can change the header, the metadata or
the file size -- that is the whole point of flip-refinement.
"""
import struct

MAGIC = b"GGUF"

# ggml type -> (type_size in bytes, block_size in elements).  Only the types
# this tool understands; anything else is left alone (and reported as such).
TYPE_INFO = {
    0:  (4, 1),      # F32
    1:  (2, 1),      # F16
    2:  (18, 32),    # Q4_0
    3:  (20, 32),    # Q4_1
    8:  (34, 32),    # Q8_0
    12: (144, 256),  # Q4_K
    14: (210, 256),  # Q6_K
    44: (144, 256),  # Q4_K_T (our transposed repack of Q4_K)
    30: (2, 1),      # BF16
}
TYPE_NAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0",
             12: "Q4_K", 14: "Q6_K", 44: "Q4_K_T", 30: "BF16"}

_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B",
        10: "Q", 11: "q", 12: "d"}
_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Tensor:
    __slots__ = ("name", "dims", "type", "offset", "abs_offset", "nbytes", "type_pos")

    def __init__(self, name, dims, ttype, offset, abs_offset, nbytes, type_pos):
        self.name = name
        self.dims = dims
        self.type = ttype
        self.offset = offset
        self.abs_offset = abs_offset
        self.nbytes = nbytes
        self.type_pos = type_pos

    @property
    def type_name(self):
        return TYPE_NAME.get(self.type, f"type{self.type}")

    @property
    def ne0(self):
        return self.dims[0] if self.dims else 1

    @property
    def ne1(self):
        return self.dims[1] if len(self.dims) > 1 else 1

    def __repr__(self):
        return f"<Tensor {self.name} {self.type_name} {self.dims} @{self.abs_offset}>"


def _nbytes(dims, ttype):
    n = 1
    for d in dims:
        n *= d
    if ttype not in TYPE_INFO:
        return None
    tsz, blk = TYPE_INFO[ttype]
    if n % blk:
        return None
    return n // blk * tsz


class GGUF:
    def __init__(self, path):
        self.path = path
        self.kv = {}
        self._kv_raw = []          # (name, type, value) for reference
        with open(path, "rb") as f:
            self.f = f
            if f.read(4) != MAGIC:
                raise ValueError(f"{path}: not a GGUF file")
            self.version = self._u32()
            if self.version != 3:
                raise ValueError(f"{path}: gguf version {self.version} unsupported")
            self.n_tensors = self._u64()
            n_kv = self._u64()
            for _ in range(n_kv):
                key = self._str().decode("utf-8", "replace")
                vt = self._u32()
                val = self._value(vt)
                self.kv[key] = val
                self._kv_raw.append((key, vt, val))
            self.alignment = int(self.kv.get("general.alignment", 32) or 32)
            self.tensors = []
            for _ in range(self.n_tensors):
                name = self._str().decode("utf-8", "replace")
                nd = self._u32()
                dims = [self._u64() for _ in range(nd)]
                type_pos = f.tell()
                ttype = self._u32()
                off = self._u64()
                nb = _nbytes(dims, ttype)
                self.tensors.append(Tensor(name, dims, ttype, off, None, nb, type_pos))
            end = f.tell()
            self.data_start = (end + self.alignment - 1) // self.alignment * self.alignment
            import os
            self.file_size = os.path.getsize(path)
            for t in self.tensors:
                t.abs_offset = self.data_start + t.offset
                if t.nbytes is not None and t.abs_offset + t.nbytes > self.file_size:
                    raise ValueError(f"{path}: tensor {t.name} runs past EOF")
        self.by_name = {t.name: t for t in self.tensors}

    # -- primitive readers ---------------------------------------------------
    def _u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def _str(self):
        n = self._u64()
        return self.f.read(n)

    def _value(self, vt):
        if vt in _SIZE:
            return struct.unpack("<" + _FMT[vt], self.f.read(_SIZE[vt]))[0]
        if vt == 8:  # string
            return self._str()
        if vt == 9:  # array
            at = self._u32()
            n = self._u64()
            if at == 8:
                return [self._str() for _ in range(n)]
            if at in _SIZE:
                self.f.seek(_SIZE[at] * n, 1)
                return None
            raise ValueError(f"bad array element type {at}")
        raise ValueError(f"bad value type {vt}")

    # -- payload access ------------------------------------------------------
    def read_tensor(self, name):
        t = self.by_name[name]
        if t.nbytes is None:
            raise ValueError(f"{name}: unsupported type {t.type}")
        with open(self.path, "rb") as f:
            f.seek(t.abs_offset)
            b = f.read(t.nbytes)
        if len(b) != t.nbytes:
            raise IOError(f"{name}: short read")
        return b

    def hparams(self):
        """Flatten the model hparams we need (architecture-prefixed keys)."""
        arch = self.kv.get("general.architecture", b"")
        if isinstance(arch, bytes):
            arch = arch.decode("utf-8", "replace")
        p = arch + "."
        grab = lambda k, d=None: self.kv.get(p + k, d)
        return dict(
            arch=arch,
            n_embd=grab("embedding_length"),
            n_layer=grab("block_count"),
            n_head=grab("attention.head_count"),
            n_head_kv=grab("attention.head_count_kv", 1),
            n_ff=grab("feed_forward_length"),
            n_vocab=self.kv.get(p + "vocab_size") or None,
            eps=grab("attention.layer_norm_rms_epsilon", 1e-6),
            head_dim=grab("attention.key_length"),
            rope_theta=self.kv.get("gemma.rope.freq_base", 10000.0),
        )


class Patcher:
    """Copy-on-write file patcher: writes a byte range at an absolute offset of
    an already-copied output file."""

    def __init__(self, out_path):
        self.path = out_path

    def write_at(self, offset, data):
        with open(self.path, "r+b") as f:
            f.seek(offset)
            f.write(data)
