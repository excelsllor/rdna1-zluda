"""patch_gen.py -- builds bench/mmq_icache/mmq-icache.patch.

The update is a diff of ONE file against the tree *after* llama-cpp-q4kt-mmq.patch
has been applied: ggml/src/ggml-cuda/mmq-q4kt-common.h.  mmq-q4kt.cu and
mmq-q4kt.cuh are unchanged, ggml-cuda.cu is unchanged, so the user applies the
mmq_hookup patch first and then this one.
"""
import difflib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "baseline-common.h")          # == patch-src/mmq-q4kt-common.h
NEW = os.path.join(HERE, "mmq-q4kt-common.h")          # the rolled-loop version
OUT = os.path.join(HERE, "mmq-icache.patch")
REL = "ggml/src/ggml-cuda/mmq-q4kt-common.h"


def read(p):
    with io.open(p, "r", encoding="utf-8", newline="") as f:
        s = f.read().replace("\r\n", "\n")
    return s


def main():
    a, b = read(OLD), read(NEW)
    al, bl = a.split("\n"), b.split("\n")
    diff = list(difflib.unified_diff(al, bl, fromfile="a/" + REL, tofile="b/" + REL, n=3, lineterm=""))
    # difflib emits the ---/+++ header without the git line; add it, and drop the
    # trailing empty element caused by the final newline
    body = "\n".join(diff)
    if not body.endswith("\n"):
        body += "\n"
    head = "diff --git a/%s b/%s\n" % (REL, REL)
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + body)
    adds = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    dels = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
    print("wrote %s  (+%d/-%d, %d bytes)" % (OUT, adds, dels, os.path.getsize(OUT)))


if __name__ == "__main__":
    main()
