#!/usr/bin/env python3
"""Rebuild mmvq-q4kt.cu (bench copy) from the *current* llama.cpp tree file plus
exactly the three MoE edits, so the generated patch contains nothing else.

The working tree is shared with other agents: the copy this directory was first
taken from also carried a temporary CUDA/ZLUDA branch.  Re-syncing from the tree
keeps the patch reviewable and independent of that.

  py -3.11 sync_kernel.py [--llama D:/Ai_Progs/llama.cpp]
"""
import argparse
import os
import shutil

A_START = "// --------------------------------------------------------------------------\n" \
          "// MUL_MAT_ID (MoE): one CUDA block per (token, expert-slot) column"
A_END = "static __global__ void reduce_q4kt_kernel("
C_START = "// --------------------------------------------------------------------------\n" \
          "// MUL_MAT_ID (MoE) launcher"
C_END = "// --------------------------------------------------------------------------\n" \
        "// MMV launcher"
FUNC = "void ggml_cuda_dequant_q4kt_f16(ggml_backend_cuda_context & ctx,"


def cut(text, start, end, include_end=False):
    i = text.index(start)
    j = text.index(end, i)
    if include_end:
        j += len(end)
    return text[i:j]


def cut_func(text, sig):
    i = text.index(sig)
    k = text.index("{", i)
    depth = 0
    for j in range(k, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    raise RuntimeError("unbalanced braces")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", default=r"D:\Ai_Progs\llama.cpp")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    tree = os.path.join(args.llama, "ggml", "src", "ggml-cuda", "mmvq-q4kt.cu")
    bench = os.path.join(here, "mmvq-q4kt.cu")

    cur = open(bench, encoding="utf-8").read()
    blocks = cut(cur, A_START, A_END)
    func = cut_func(cur, FUNC)
    launch = cut(cur, C_START, C_END)

    base = open(tree, encoding="utf-8").read()
    if A_START in base or C_START in base:
        raise SystemExit("tree already contains the MoE edits")
    if func.split("\n", 1)[0] in base and "for (int64_t i3 = 0" in base:
        raise SystemExit("tree already contains the 3D dequant")

    old_func = cut_func(base, FUNC)
    out = base.replace(old_func, func, 1)
    out = out.replace(A_END, blocks + A_END, 1)
    out = out.replace(C_END, launch + C_END, 1)

    shutil.copyfile(bench, os.path.join(here, "mmvq-q4kt.cu.pre-sync"))
    with open(bench, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print(f"synced: base {len(base)} -> {len(out)} bytes "
          f"(+{len(blocks)} kernel block, +{len(launch)} launcher block, "
          f"dequant {len(old_func)} -> {len(func)})")


if __name__ == "__main__":
    main()
