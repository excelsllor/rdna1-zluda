"""Read GGUF metadata + tensor names without loading tensors (header only)."""
import sys, gguf

for path in sys.argv[1:]:
    print("=" * 100)
    print(path)
    r = gguf.GGUFReader(path)
    print("tensors:", len(r.tensors))
    keys = ["general.architecture", "general.size_label", "split.count", "split.no"]
    for k in r.fields:
        for probe in ("nextn", "block_count", "expert_count", "expert_used", "context_length",
                      "embedding_length", "size_label", "architecture", "name", "file_type"):
            if probe in k:
                f = r.fields[k]
                try:
                    v = f.contents()
                except Exception:
                    v = "?"
                keys.append(f"{k} = {v}")
                break
    for k in sorted(set(keys)):
        print("  ", k)
    mtp = [t.name for t in r.tensors if "nextn" in t.name or t.name.startswith("blk.40.") or t.name.startswith("blk.41.")]
    print("   MTP-ish tensors:", len(mtp))
    for n in sorted(mtp)[:40]:
        print("     ", n)
