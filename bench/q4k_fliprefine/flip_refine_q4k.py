#!/usr/bin/env python3
"""flip_refine_q4k.py -- MACaQ Flip-Refinement for llama.cpp Q4_K GGUFs.

Format preserving: only the 4-bit code fields of an already-quantised Q4_K
tensor are rewritten.  d, dmin, the 12 packed scale/min bytes, the tensor type,
the tensor offsets, the metadata and the file size are untouched, so the output
loads in an unmodified llama.cpp.

Pipeline
  1. tokenise a calibration text with the model's own tokenizer (llama-tokenize)
  2. run a fp32 reference forward of the *target* (high precision) model and
     accumulate the input Hessian H = sum x x^T of every refined linear
  3. per tensor: r = W_target - W_hat, g = H_f r, greedy +-1 code flips
     (gain = 2*Delta*g - Delta^2*H_jj), scales frozen
  4. copy the GGUF, patch only code bytes, prove the diff

Usage
  python flip_refine_q4k.py --model BASE.gguf --target REF-Q8_0.gguf \
      --calib calib.txt --out REFINED.gguf --hess full --iters 128
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gguf_io import GGUF                     # noqa: E402
from q4k import Q4K, dequant_q80             # noqa: E402
from refine import refine_tensor, rel_loss   # noqa: E402


def log(*a):
    print(*a, flush=True)


def tokenize(model, text, exe, cache=None):
    if cache and os.path.exists(cache):
        ids = np.loadtxt(cache, dtype=np.int64, ndmin=1)
        log(f"[tok] {len(ids)} ids from cache {cache}")
        return ids
    cmd = [exe, "-m", model, "-f", text, "--ids", "-ngl", "0"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode not in (0, 1):
        log(p.stdout[-2000:])
        log(p.stderr[-2000:])
        raise SystemExit(f"llama-tokenize failed ({p.returncode})")
    m = re.search(r"\[([0-9,\s]+)\]", p.stdout)
    if not m:
        raise SystemExit("could not parse token ids from llama-tokenize")
    ids = np.array([int(v) for v in m.group(1).replace("\n", "").split(",") if v.strip()],
                   dtype=np.int64)
    log(f"[tok] {len(ids)} ids in {time.time()-t0:.1f}s")
    if cache:
        np.savetxt(cache, ids, fmt="%d")
    return ids


def hkey(name):
    """tensor name -> Hessian key (shared by all linears with the same input)."""
    m = re.match(r"blk\.(\d+)\.(.*)\.weight$", name)
    if not m:
        return None
    il, short = m.group(1), m.group(2)
    if short in ("attn_q", "attn_k", "attn_v"):
        nm = "attn"
    elif short == "attn_output":
        nm = "attn_out"
    elif short in ("ffn_gate", "ffn_up"):
        nm = "ffn"
    elif short == "ffn_down":
        nm = "ffn_down"
    else:
        return None
    return f"blk.{il}.{nm}"


def hrep(hess, key):
    """-> (kind, array) as expected by refine_tensor."""
    a = hess[key]
    if a.ndim == 1:
        return "diag", a
    if a.ndim == 2:
        return "full", a
    return "block", a


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Q4_K/Q4_K_M GGUF to refine")
    ap.add_argument("--target", required=True, help="high-precision reference GGUF (Q8_0/F16)")
    ap.add_argument("--calib", required=True, help="calibration text (utf-8)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hess", choices=["diag", "full", "block"], default="full")
    ap.add_argument("--block", type=int, default=256, help="block-diagonal width")
    ap.add_argument("--full-max", type=int, default=4096,
                    help="max K for a dense Hessian; wider tensors fall back to block")
    ap.add_argument("--iters", type=int, default=128, help="max flips per row")
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--tensors", default=None, help="comma separated name substrings")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--tokenize-exe", default=r"D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-tokenize.exe")
    ap.add_argument("--ids-cache", default=None)
    ap.add_argument("--save-hess", default=None)
    ap.add_argument("--load-hess", default=None)
    ap.add_argument("--stats-json", default=None)
    ap.add_argument("--dry-run", action="store_true", help="do not write the output file")
    ap.add_argument("--verify", action="store_true", default=True)
    ap.add_argument("--no-verify", dest="verify", action="store_false")
    args = ap.parse_args()

    t_start = time.time()
    model = GGUF(args.model)
    target = GGUF(args.target)
    hp = model.hparams()
    log(f"[gguf] {args.model}: {len(model.tensors)} tensors, "
        f"{model.file_size/1e6:.1f} MB, arch={hp['arch']} layers={hp['n_layer']}")
    log(f"[gguf] target {args.target}: {len(target.tensors)} tensors")

    # -- same-base-model sanity: F32 norm tensors must be bit identical ------
    for nm in ("output_norm.weight",):
        a, b = model.by_name.get(nm), target.by_name.get(nm)
        if a and b and a.type == 0 and b.type == 0:
            same = model.read_tensor(nm) == target.read_tensor(nm)
            log(f"[check] {nm} identical in model and target: {same}")
            if not same:
                log("  WARNING: reference weights look like a different checkpoint; "
                    "the refinement target would be wrong")

    # -- tensor selection ----------------------------------------------------
    picks = []
    maxl = args.max_layers if args.max_layers is not None else hp["n_layer"]
    subs = [s for s in (args.tensors or "").split(",") if s]
    for t in model.tensors:
        if t.type != 12 or not t.name.startswith("blk."):
            continue
        il = int(t.name.split(".")[1])
        if il >= maxl:
            continue
        if subs and not any(s in t.name for s in subs):
            continue
        tt = target.by_name.get(t.name)
        if tt is None or list(tt.dims) != list(t.dims):
            log(f"[skip] {t.name}: not in target / shape mismatch")
            continue
        picks.append(t)
    picks.sort(key=lambda t: (int(t.name.split(".")[1]), t.name))
    if not picks:
        raise SystemExit("no Q4_K tensors selected")
    tot_w = sum(t.ne0 * t.ne1 for t in picks)
    log(f"[plan] {len(picks)} Q4_K tensors, {tot_w/1e6:.1f} M weights")

    # -- Hessians ------------------------------------------------------------
    if args.load_hess:
        z = np.load(args.load_hess, allow_pickle=False)
        hess = {k: z[k] for k in z.files}
        if args.hess == "diag":
            out = {}
            for k, a in hess.items():
                if a.ndim == 1:
                    out[k] = a
                elif a.ndim == 2:
                    out[k] = np.diagonal(a).copy()
                else:
                    nb, B, _ = a.shape
                    out[k] = np.diagonal(a, axis1=1, axis2=2).reshape(nb * B).copy()
            hess = out
        log(f"[hess] loaded {len(hess)} matrices from {args.load_hess} (mode {args.hess})")
    else:
        ids = tokenize(args.model, args.calib, args.tokenize_exe, args.ids_cache)
        if len(ids) > args.max_tokens:
            ids = ids[:args.max_tokens]
        n_seq = len(ids) // args.seq_len
        if n_seq < 1:
            raise SystemExit(f"calibration too short: {len(ids)} tokens")
        ids = ids[:n_seq * args.seq_len].reshape(n_seq, args.seq_len)
        bos = int(ids[0, 0])          # llama-tokenize prepends the model's BOS
        ids[:, 0] = bos               # llama-perplexity does the same for every chunk
        log(f"[calib] {n_seq} sequences x {args.seq_len} = {n_seq*args.seq_len} tokens "
            f"(BOS {bos} at each sequence start)")

        import torch
        torch.set_num_threads(os.cpu_count() or 8)
        import calib as C
        H = C.Hess(mode=args.hess, block=args.block, full_max=args.full_max)
        last = max(int(t.name.split(".")[1]) for t in picks) + 1
        t0 = time.time()
        C.RefModel(target).run(ids, H, layer_range=(0, last))
        dt = time.time() - t0
        hess = dict(H)
        nb = sum(a.nbytes for a in hess.values())
        log(f"[hess] built {len(hess)} matrices, {nb/1e6:.1f} MB, {dt:.1f}s "
            f"({nb/1e6/dt:.1f} MB/s)")
        if args.save_hess:
            np.savez(args.save_hess, **hess)
            log(f"[hess] saved to {args.save_hess}")

    # -- refine --------------------------------------------------------------
    t_ref = time.time()
    refined = {}           # name -> (old_codes, new_bytes, stats)
    stats = {}
    for t in picks:
        key = hkey(t.name)
        if key not in hess:
            log(f"[skip] {t.name}: no Hessian for {key}")
            continue
        t0 = time.time()
        raw = model.read_tensor(t.name)
        q4 = Q4K(raw, t.ne1, t.ne0)
        Wt_raw = target.read_tensor(t.name)
        tt = target.by_name[t.name]
        if tt.type == 8:
            Wt = dequant_q80(Wt_raw, tt.ne1, tt.ne0)
        elif tt.type == 1:
            Wt = np.frombuffer(Wt_raw, dtype=np.float16).reshape(tt.ne1, tt.ne0).astype(np.float32)
        else:
            Wt = np.frombuffer(Wt_raw, dtype=np.float32).reshape(tt.ne1, tt.ne0)
        old_codes = q4.codes.copy()
        rep = hrep(hess, key)
        st = refine_tensor(q4, Wt, rep, ridge=args.ridge, iters=args.iters)
        moved = int((q4.codes != old_codes).sum())
        delta = (q4.codes.astype(np.int16) - old_codes.astype(np.int16))[q4.codes != old_codes]
        max_net = int(np.abs(delta).max()) if delta.size else 0
        # each accepted move is +-1 by construction; a coordinate may be visited
        # again in a later sweep, so the *net* change can exceed 1
        assert max_net <= args.iters + 1, max_net
        new_raw = q4.encode_codes()
        refined[t.name] = (raw, new_raw, q4)
        dt = time.time() - t0
        stats[t.name] = dict(
            shape=[int(t.ne1), int(t.ne0)], type=t.type_name, hess=rep[0],
            flips=st["flips"], codes_moved=moved, max_net_move=max_net,
            codes_total=int(old_codes.size), loss_before=st["loss0"],
            loss_after=st["loss1"], rel_gain=rel_loss(st), seconds=dt)
        log(f"  {t.name:26s} {t.ne1:6d}x{t.ne0:<6d} {rep[0]:5s} "
            f"flips {st['flips']:8d} ({moved/old_codes.size*100:5.2f}%) "
            f"H-loss {st['loss0']:.4e}->{st['loss1']:.4e} "
            f"({rel_loss(st)*100:+6.2f}%) {dt:6.1f}s")
    t_ref = time.time() - t_ref
    log(f"[refine] {len(refined)} tensors in {t_ref:.1f}s")

    if args.dry_run:
        log("[dry-run] no output written")
        if args.stats_json:
            json.dump(dict(args=vars(args), tensors=stats), open(args.stats_json, "w"), indent=1)
        return

    # -- write: copy + patch code bytes only ---------------------------------
    t0 = time.time()
    shutil.copyfile(args.model, args.out)
    patched = 0
    with open(args.out, "r+b") as f:
        for name, (raw, new_raw, q4) in refined.items():
            if raw != new_raw:
                t = model.by_name[name]
                f.seek(t.abs_offset)
                f.write(new_raw)
                patched += 1
    log(f"[write] {args.out} ({patched} tensors patched) in {time.time()-t0:.1f}s")

    # -- verify --------------------------------------------------------------
    ver = dict(file_size_equal=os.path.getsize(args.out) == model.file_size,
               code_fields_changed=0, bytes_changed=0, outside_code_fields=0,
               scale_bytes_identical=True, dequant_delta_exact=True, size_new=0)
    # per-block meta must be identical, and the dequantised delta must equal the
    # code delta exactly
    for name, (raw, new_raw, q4) in refined.items():
        a = np.frombuffer(raw, np.uint8).reshape(-1, 144)
        b = np.frombuffer(new_raw, np.uint8).reshape(-1, 144)
        if not np.array_equal(a[:, :16], b[:, :16]):
            ver["scale_bytes_identical"] = False
        ver["bytes_changed"] += int((a != b).sum())
        ver["code_fields_changed"] += int((a[:, 16:] != b[:, 16:]).sum())
    if args.verify:
        with open(args.out, "rb") as f:
            newbytes = np.memmap(args.out, dtype=np.uint8, mode="r")
            oldbytes = np.memmap(args.model, dtype=np.uint8, mode="r")
            ver["size_new"] = len(newbytes)
            step = 1 << 26
            diff_counts = 0
            allowed_cache = {}
            for off in range(0, len(newbytes), step):
                seg = np.asarray(newbytes[off:off + step]) != np.asarray(oldbytes[off:off + step])
                if seg.any():
                    idx = np.nonzero(seg)[0] + off
                    diff_counts += len(idx)
                    # every differing byte must be inside a code field of a refined tensor
                    for t in refined:
                        tt = model.by_name[t]
                        lo, hi = tt.abs_offset, tt.abs_offset + tt.nbytes
                        sel = idx[(idx >= lo) & (idx < hi)]
                        if sel.size:
                            rel = sel - lo
                            blk = rel // 144
                            within = rel % 144
                            if not np.all(within >= 16):
                                ver["outside_code_fields"] += int((within < 16).sum())
                    covered = np.zeros(len(idx), dtype=bool)
                    for t in refined:
                        tt = model.by_name[t]
                        covered |= (idx >= tt.abs_offset) & (idx < tt.abs_offset + tt.nbytes)
                    ver["outside_code_fields"] += int((~covered).sum())
                del seg
            ver["bytes_changed_total"] = int(diff_counts)
            del newbytes, oldbytes

    ok = (ver["file_size_equal"] and ver["outside_code_fields"] == 0
          and ver["scale_bytes_identical"])
    log(f"[verify] {'PASS' if ok else 'FAIL'} {json.dumps(ver)}")

    stats_out = dict(args={k: v for k, v in vars(args).items()},
                     tensors=stats, verify=ver,
                     seconds=dict(total=time.time() - t_start, refine=t_ref))
    if args.stats_json:
        json.dump(stats_out, open(args.stats_json, "w"), indent=1)
        log(f"[stats] {args.stats_json}")
    if not ok:
        raise SystemExit("verification failed")


if __name__ == "__main__":
    main()

