"""Builds bench/mmq_hookup/llama-cpp-q4kt-mmq.patch.

Three new files (added whole) plus two hunks in ggml-cuda.cu.  The hunks are
built by hand at explicit anchors so that their context never contains a line
that bench/cuda_port_fix/llama-cpp-q4kt-cuda.patch changes -- difflib happily
anchors an insertion inside the `if (ne11 == 1)` body, which makes the two
patches mutually exclusive.  The tree itself is never touched.

Verification (run test_apply.py): the patched result is compared byte-for-byte
with patch-src/ggml-cuda.cu.new, which is what this script intends to produce.
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "patch-src")
TREE = os.path.normpath(os.path.join(HERE, "..", "..", "..", "llama.cpp"))
GGML_CUDA = os.path.join(TREE, "ggml", "src", "ggml-cuda", "ggml-cuda.cu")
OUT = os.path.join(HERE, "llama-cpp-q4kt-mmq.patch")
NEW_GM = os.path.join(SRC, "ggml-cuda.cu.new")

REL = "ggml/src/ggml-cuda/"

INCLUDE_ANCHOR = '#include "ggml-cuda/mmvq-q4kt.cuh"'
INCLUDE_NEW = ['#include "ggml-cuda/mmq-q4kt.cuh"']

DISPATCH_ANCHOR = "        if (mmv_ok) {"

DISPATCH_NEW = """        // MMQ (GGML_Q4KT_MMQ=1) takes over the prompt.  From 17 columns up the
        // MMV kernel re-reads the weights once per T tokens, which is why prompt
        // processing costs ~2.4x the decode bandwidth on this layout; MMQ keeps
        // the weights in the kernel and stages the activations in LDS once per
        // K-tile instead.  This sits in front of the MMV branch on purpose: with
        // the default GGML_Q4KT_MMV_MAX_M the MMV test accepts every ncols, so a
        // check placed after it could never run for a prompt.  If the kernel
        // refuses the shape (it returns false instead of asserting) the MMV
        // branch right below still takes it, so nothing regresses.
        // With GGML_Q4KT_MMQ unset (the default) mmq_ok is false, nothing below
        // changes and the flow is exactly what it was.
        const bool mmq_ok = ggml_cuda_q4kt_mmq_enabled() != 0
                         && ne11 >= ggml_cuda_q4kt_mmq_min_m()
                         && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
                         && src1->nb[0] == sizeof(float)
                         && src1->ne[2] == 1 && src1->ne[3] == 1
                         && src0->ne[2] == 1 && src0->ne[3] == 1;
        if (mmq_ok && ggml_cuda_mul_mat_q4kt_mmq(ctx, src0, src1, dst)) {
            return;
        }"""


def read(p):
    with io.open(p, "r", encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def add_file(path, content):
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    out = ["diff --git a/%s b/%s" % (path, path),
           "new file mode 100644",
           "--- /dev/null",
           "+++ b/%s" % path,
           "@@ -0,0 +1,%d @@" % len(lines)]
    out += ["+" + l for l in lines]
    return "\n".join(out) + "\n"


def hunk(ctx_before, added, ctx_after, old_start):
    """Standard unified hunk: 3 context lines, `added` inserted between them."""
    old_count = len(ctx_before) + len(ctx_after)
    new_count = old_count + len(added)
    out = ["@@ -%d,%d +%d,%d @@" % (old_start, old_count, old_start, new_count)]
    out += [" " + l for l in ctx_before]
    out += ["+" + l for l in added]
    out += [" " + l for l in ctx_after]
    return "\n".join(out)


def main():
    names = ["mmq-q4kt-common.h", "mmq-q4kt.cu", "mmq-q4kt.cuh"]

    gm = read(GGML_CUDA)
    lines = gm.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]

    # ---- hunk 1: the include ------------------------------------------------
    idx = [i for i, l in enumerate(lines) if l == INCLUDE_ANCHOR]
    assert len(idx) == 1, "include anchor: %d hits" % len(idx)
    i = idx[0]
    h_include = hunk(lines[i - 2:i + 1], INCLUDE_NEW, lines[i + 1:i + 4], old_start=i - 1)

    # ---- hunk 2: the dispatcher --------------------------------------------
    idx = [i for i, l in enumerate(lines) if l == DISPATCH_ANCHOR]
    assert len(idx) == 1, "dispatch anchor: %d hits" % len(idx)
    i = idx[0]
    added = DISPATCH_NEW.split("\n")
    h_dispatch = hunk(lines[i - 3:i], added, lines[i:i + 3], old_start=i - 2)

    # ---- intended result (for the byte-for-byte check) ----------------------
    new_lines = lines[:i] + added + lines[i:]
    i2 = [k for k, l in enumerate(new_lines) if l == INCLUDE_ANCHOR][0]
    new_lines = new_lines[:i2 + 1] + INCLUDE_NEW + new_lines[i2 + 1:]
    intended = "\n".join(new_lines) + "\n"
    with io.open(NEW_GM, "w", encoding="utf-8", newline="\n") as f:
        f.write(intended)

    header = "".join([
        "# llama.cpp: hook the Q4_K_T MMQ (prompt) kernel into the dispatcher\n",
        "#\n",
        "#   3 new files in ggml/src/ggml-cuda/ (picked up by the existing CMake\n",
        "#   globs of both the CUDA and the HIP backend, so no CMake edit):\n",
        "#     mmq-q4kt-common.h  the verified block body (copy of\n",
        "#                        bench/q4kt_mmq_impl/mmq_q4kt_common.h, AMD/CUDA split)\n",
        "#     mmq-q4kt.cu        kernel + launcher + ggml_cuda_mul_mat_q4kt_mmq()\n",
        "#     mmq-q4kt.cuh       the three declarations\n",
        "#   1 hunk in ggml-cuda.cu: the include, and the branch that runs the kernel\n",
        "#   for ncols > 16 when GGML_Q4KT_MMQ=1 (default off -> old flow untouched).\n",
        "#\n",
        "#   git apply llama-cpp-q4kt-mmq.patch        (from the repo root)\n",
        "#   git apply -R llama-cpp-q4kt-mmq.patch     (rollback)\n",
    ])

    parts = [header]
    for rel, name in zip([REL + n for n in names], names):
        parts.append(add_file(rel, read(os.path.join(SRC, name))))
    parts.append("diff --git a/%sggml-cuda.cu b/%sggml-cuda.cu\n--- a/%sggml-cuda.cu\n+++ b/%sggml-cuda.cu\n"
                 % (REL, REL, REL, REL) + h_include + "\n" + h_dispatch + "\n")

    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(parts))

    print("wrote %s" % OUT)
    for p in parts[1:]:
        body = p.split("\n")
        adds = sum(1 for l in body if l.startswith("+") and not l.startswith("+++"))
        dels = sum(1 for l in body if l.startswith("-") and not l.startswith("---"))
        head = body[0].replace("diff --git ", "") if body else "?"
        if head.startswith("a/"):
            head = head.split(" b/")[-1]
        print("  %-46s +%d/-%d" % (head, adds, dels))
    print("intended result: %s" % NEW_GM)


if __name__ == "__main__":
    main()
