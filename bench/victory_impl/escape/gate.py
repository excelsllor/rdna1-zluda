#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prototype of the per-program escape hatch: refuse one known-bad module.

Idea by motif of VIctory (GPL-3.0) `VICTORY_*_SKIP` (skip lists of content hashes
per program); algorithm rewritten, no code taken.

The production hook is small and already has the key material: in
`zluda/src/impl/module.rs::get_best_ptx_and_compile` the PTX text is available
(`text: Option<Cow<str>>`) and is already hashed with blake3 for the module cache
(`get_cache_key`, module.rs:347-366).  A gate is ~20 lines before that call:

    static SKIP: OnceLock<HashSet<String>> = OnceLock::new();
    let skip = SKIP.get_or_init(|| read env ZLUDA_SKIP_LIST, one blake3 hex per line);
    if let Some(t) = &text {
        let h = blake3::hash(t.as_bytes()).to_hex().to_string();
        if skip.contains(&h) {
            eprintln!("zluda: module {h} refused by ZLUDA_SKIP_LIST: this kernel is known bad");
            return Err(CUerror::UNKNOWN);      // one cuModuleLoad fails, the process survives
        }
    }

This script is the offline half: given a module dump it answers allow/deny with
the same message shape, so the list can be built and tested without rebuilding
ZLUDA.

  python gate.py --skip-list skip.txt --module zluda_0000_opt.ll [--kind optll|ptx]
Exit: 0 allowed, 1 refused, 2 bad usage.
"""
import argparse
import hashlib
import sys
from pathlib import Path


def key_of(path, kind):
    data = Path(path).read_bytes()
    if kind == "ptx":
        try:
            import blake3  # type: ignore
            return "blake3:" + blake3.blake3(data).hexdigest()
        except ImportError:
            return "sha256:" + hashlib.sha256(data).hexdigest()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def load_list(path):
    entries = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, reason = line.partition("|")
        entries[key.strip()] = reason.strip() or "known bad"
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-list", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--kind", choices=["optll", "ptx"], default="optll")
    args = ap.parse_args()
    skip = load_list(args.skip_list)
    k = key_of(args.module, args.kind)
    if k in skip:
        print(f"zluda: module {k} refused by ZLUDA_SKIP_LIST: {skip[k]}")
        print("  scope: this module load / operation fails; the CUDA context and process stay alive")
        return 1
    print(f"zluda: module {k} allowed ({len(skip)} entries in the skip list)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
