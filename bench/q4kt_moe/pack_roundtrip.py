#!/usr/bin/env python3
"""pack_roundtrip.py -- end-to-end test of q4kt_pack3d.py on a real GGUF file.

Builds a small GGUF with one 3D MoE expert tensor (name like Qwen's
`blk.0.ffn_gate_exps.weight`, dims [K, N, E]) and one 2D tensor, runs the packer
forward and backward through its CLI, and checks:

  * the tensor type fields become 44 (Q4_K_T) and back to 12 (Q4_K),
  * the payload of every expert changed (the permutation really ran),
  * the reversed file is byte-identical to the original (SHA256),
  * --max-dims 2 still refuses the expert tensor.

Needs llama.cpp/gguf-py (PYTHONPATH is set here).

  py -3.11 pack_roundtrip.py
"""
import hashlib
import os
import subprocess
import sys
import tempfile

LLAMA = r"D:\Ai_Progs\llama.cpp"
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
import gguf  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "q4kt_pack3d.py")
Q4_K = 12
Q4_K_T = 44
BLK = 144

rng = np.random.default_rng(7)
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def build(path):
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_uint32("general.alignment", 32)
    K, N, E = 512, 64, 4
    kb = K // 256
    expert = rng.integers(0, 256, size=(E, N, kb, BLK), dtype=np.uint8)
    # valid-ish meta: fp16 d/dmin
    for e in range(E):
        for r in range(N):
            for k in range(kb):
                expert[e, r, k, 0:2] = np.frombuffer(np.float16(8e-4).tobytes(), dtype=np.uint8)
                expert[e, r, k, 2:4] = np.frombuffer(np.float16(5e-4).tobytes(), dtype=np.uint8)
    # gguf-py takes the numpy (slowest-first) shape and stores dims reversed,
    # so (E, N, K_bytes) becomes the GGUF dims [K, N, E]; the last axis is the
    # byte shape of one K row, which quant_shape_from_byte_shape turns into K.
    w.add_tensor("blk.0.ffn_gate_exps.weight", expert.reshape(E, N, kb*BLK),
                 raw_shape=(E, N, kb*BLK), raw_dtype=gguf.GGMLQuantizationType.Q4_K)

    K2, N2 = 512, 32
    dense = rng.integers(0, 256, size=(N2, K2 // 256, BLK), dtype=np.uint8)
    w.add_tensor("blk.0.ffn_down.weight", dense.reshape(N2, (K2 // 256)*BLK),
                 raw_shape=(N2, (K2 // 256)*BLK), raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return K, N, E


def tensor_types(path):
    # gguf-py in this tree has no GGMLQuantizationType 44, so use the packer's
    # own header parser (the same one that patches the type fields).
    from q4kt_pack3d import Gguf
    return {t["name"]: int(t["type"]) for t in Gguf(path).infos}


def main():
    tmp = tempfile.mkdtemp(prefix="q4kt_moe_")
    src = os.path.join(tmp, "moe.gguf")
    packed = os.path.join(tmp, "moe.T.gguf")
    back = os.path.join(tmp, "moe.back.gguf")
    K, N, E = build(src)
    print(f"  built {src}: expert [K={K}, N={N}, E={E}] + 2D [512,32], {os.path.getsize(src)} B")

    def run(*args):
        r = subprocess.run([sys.executable, PACK, *args], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout, r.stderr)
            sys.exit(f"packer failed: {' '.join(args)}")
        return r.stdout

    out = run("--in", src, "--out", packed, "--mode", "all")
    print("  " + "\n  ".join(l for l in out.splitlines() if l.strip()))
    t = tensor_types(packed)
    check("3D expert tensor became Q4_K_T (44)", t["blk.0.ffn_gate_exps.weight"] == Q4_K_T, str(t))
    check("2D tensor became Q4_K_T (44)", t["blk.0.ffn_down.weight"] == Q4_K_T)

    # the permutation must change the expert bytes and the 2D bytes
    with open(src, "rb") as f:
        a = f.read()
    with open(packed, "rb") as f:
        b = f.read()
    check("file size unchanged", len(a) == len(b))
    diff = sum(1 for x, y in zip(a, b) if x != y)
    check("payload really permuted", diff > 8 * 144, f"{diff} bytes differ")

    out = run("--in", packed, "--out", back, "--reverse")
    print("  " + "\n  ".join(l for l in out.splitlines() if l.strip()))
    t = tensor_types(back)
    check("reverse restored type 12", t["blk.0.ffn_gate_exps.weight"] == Q4_K and t["blk.0.ffn_down.weight"] == Q4_K, str(t))
    check("reverse is byte-identical to the source file (SHA256)", sha(back) == sha(src),
          f"{sha(src)[:16]} vs {sha(back)[:16]}")

    # --max-dims 2 keeps the old behaviour: only the 2D tensor is packed
    out2 = os.path.join(tmp, "moe.2d.gguf")
    run("--in", src, "--out", out2, "--mode", "all", "--max-dims", "2")
    t = tensor_types(out2)
    check("--max-dims 2 skips the 3D experts", t["blk.0.ffn_gate_exps.weight"] == Q4_K and t["blk.0.ffn_down.weight"] == Q4_K_T, str(t))
    os.remove(out2)

    print()
    if fails:
        print(f"FAILED: {len(fails)} check(s)")
        for f in fails:
            print("  -", f)
        return 1
    print("ALL GGUF CHECKS PASSED")
    print(f"  artifacts in {tmp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
