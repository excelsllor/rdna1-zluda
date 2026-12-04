#!/usr/bin/env python3
"""Generate the Q4_K_T MoE patch against the llama.cpp checkout.

Compares the edited copies in this directory with the checkout and writes a
unified diff with a/ b/ prefixes, so `git apply` in the llama.cpp root takes it.

  py -3.11 mkpatch.py [--llama D:/Ai_Progs/llama.cpp] [-o llama-cpp-q4kt-moe.patch]
"""
import argparse
import difflib
import os
import sys

FILES = [
    ("ggml/src/ggml-cuda/mmvq-q4kt.cu",  "mmvq-q4kt.cu"),
    ("ggml/src/ggml-cuda/mmvq-q4kt.cuh", "mmvq-q4kt.cuh"),
    ("ggml/src/ggml-cuda/ggml-cuda.cu",  "ggml-cuda-moe.cu"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", default=r"D:\Ai_Progs\llama.cpp")
    ap.add_argument("-o", "--out", default="llama-cpp-q4kt-moe.patch")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    chunks = []
    for rel, local in FILES:
        base_path = os.path.join(args.llama, rel.replace("/", os.sep))
        new_path = os.path.join(here, local)
        with open(base_path, encoding="utf-8", errors="replace") as f:
            base = f.read().splitlines(keepends=True)
        with open(new_path, encoding="utf-8", errors="replace") as f:
            new = f.read().splitlines(keepends=True)
        if base == new:
            print(f"  (no change) {rel}")
            continue
        diff = list(difflib.unified_diff(base, new, fromfile="a/" + rel, tofile="b/" + rel, n=3))
        if not diff:
            continue
        # the source files may not end with a newline; a patch line must
        diff = [l if l.endswith("\n") else l + "\n" for l in diff]
        chunks.extend(diff)
        print(f"  {rel}: +{sum(1 for l in diff if l.startswith('+') and not l.startswith('+++'))} "
              f"-{sum(1 for l in diff if l.startswith('-') and not l.startswith('---'))}")
    if not chunks:
        sys.exit("nothing to do")
    with open(os.path.join(here, args.out), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(chunks)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
