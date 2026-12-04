"""Static applicability checks for llama-cpp-q4kt-mmq.patch.

Works on scratch copies of the files the patch shares with the Q4_K_T work; the
real tree is only ever read (`git apply --check`, never `git apply`).

  py -3.11 test_apply.py

Layout of the checks follows the *state of the tree*, which is not under my
control (another agent is editing ggml-cuda.cu / mmvq-q4kt.cu in parallel):

  [1] the patch applies to the current tree (that is the check that matters);
  [2] byte-for-byte: the result equals patch-src/ggml-cuda.cu.new;
  [3] the three new files land in ggml/src/ggml-cuda/;
  [4] the CUDA-port relationship, detected from the tree instead of assumed:
      if mmvq-q4kt.cu already carries Q4KT_MINW/Q4KT_STATIC the port is in place
      and cuda_port_fix's own patch is expected to be unapplicable (it was
      already applied) - my patch has to apply on top of it, which is [1].
"""
import io
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, "..", "..", "..", "llama.cpp"))
SCRATCH = os.path.join(HERE, "scratch")
MMQ = os.path.join(HERE, "llama-cpp-q4kt-mmq.patch")
CUDA = os.path.normpath(os.path.join(HERE, "..", "cuda_port_fix", "llama-cpp-q4kt-cuda.patch"))
GGML_CUDA_DIR = os.path.join(TREE, "ggml", "src", "ggml-cuda")

FILES = ["ggml-cuda.cu", "mmvq-q4kt.cu", "mmvq-q4kt.cuh", "mmvq.cu"]
NEW_FILES = ["mmq-q4kt-common.h", "mmq-q4kt.cu", "mmq-q4kt.cuh"]


def sh(cwd, *args):
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def rmtree(p):
    def onerr(fn, path, exc):
        try:
            os.chmod(path, 0o666)
            fn(path)
        except Exception:
            pass
    shutil.rmtree(p, onerror=onerr)


def fresh(name):
    d = os.path.join(SCRATCH, name)
    if os.path.isdir(d):
        rmtree(d)
    sub = os.path.join(d, "ggml", "src", "ggml-cuda")
    os.makedirs(sub)
    for f in FILES:
        src = os.path.join(GGML_CUDA_DIR, f)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(sub, f))
    sh(d, "git", "init", "-q")
    sh(d, "git", "config", "core.autocrlf", "true")
    sh(d, "git", "add", "-A")
    sh(d, "git", "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "base")
    return d


def check(d, patch, label, extra=()):
    rc, out = sh(d, "git", "apply", "--check", *extra, patch)
    print("  %-50s exit=%d %s" % (label, rc, "" if rc == 0 else "\n    " + out.replace("\n", "\n    ")))
    return rc


def read(p):
    with io.open(p, "r", encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def main():
    with io.open(os.path.join(GGML_CUDA_DIR, "mmvq-q4kt.cu"), "r", encoding="utf-8", newline="") as f:
        mmv = f.read()
    ported = ("Q4KT_MINW" in mmv) and ("Q4KT_STATIC" in mmv)

    print("tree      : %s" % TREE)
    print("MMQ patch : %s" % MMQ)
    print("CUDA port : %s" % CUDA)
    print("state     : mmvq-q4kt.cu %s the CUDA port (Q4KT_MINW/Q4KT_STATIC %s)"
          % ("carries" if ported else "does NOT carry", "found" if ported else "absent"))

    print("\n[1] current tree, MMQ patch")
    d = fresh("mmq")
    rc = check(d, MMQ, "git apply --check llama-cpp-q4kt-mmq.patch")

    print("\n[2] byte-for-byte: patched ggml-cuda.cu == patch-src/ggml-cuda.cu.new")
    d2 = fresh("verify")
    rc2, out = sh(d2, "git", "apply", MMQ)
    if rc2 != 0:
        print("  apply failed: " + out)
    else:
        got = read(os.path.join(d2, "ggml", "src", "ggml-cuda", "ggml-cuda.cu"))
        want = read(os.path.join(HERE, "patch-src", "ggml-cuda.cu.new"))
        if got == want:
            print("  identical (%d bytes, %d lines)" % (len(got), got.count("\n")))
        else:
            gl, wl = got.split("\n"), want.split("\n")
            for k in range(min(len(gl), len(wl))):
                if gl[k] != wl[k]:
                    print("  first difference at line %d:\n    got : %r\n    want: %r" % (k + 1, gl[k], wl[k]))
                    break

    print("\n[3] the three new files land in ggml/src/ggml-cuda/")
    for n in NEW_FILES:
        p = os.path.join(d2, "ggml", "src", "ggml-cuda", n)
        print("  %-24s %s" % (n, "ok" if os.path.isfile(p) else "MISSING"))

    print("\n[4] relation to cuda_port_fix (the dispatcher hunk must not collide)")
    if ported:
        print("  the tree already has the CUDA port, so its patch is expected to be")
        print("  unapplicable (nothing left to apply) - and [1] proves the MMQ patch")
        print("  lands on top of the ported tree:")
        check(d, CUDA, "git apply --check llama-cpp-q4kt-cuda.patch (moot)", ("--ignore-whitespace",))
    else:
        check(d, CUDA, "git apply --check llama-cpp-q4kt-cuda.patch (into scratch)")
        rc, _ = sh(d, "git", "apply", CUDA)
        print("  apply cuda port into scratch: exit=%d" % rc)
        check(d, MMQ, "git apply --check llama-cpp-q4kt-mmq.patch (on top)")

    if os.path.isdir(SCRATCH):
        rmtree(SCRATCH)


if __name__ == "__main__":
    main()
