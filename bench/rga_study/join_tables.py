# joining measured GB/s (from bench/rq4/kernel/results.md) with the occupancy table
import json, re, sys

d = json.load(open("rq4_kernels.json", encoding="utf-8-sig"))
by = {}
for k in d["kernels"]:
    m = re.match(r"_ZL(\w+?)_?(\d*)ILi(\d+)ELi(\d+)E", k["name"])
    raw = k["name"]
    if "mul_mat_vec_q4_K_1" in raw:
        fam = "Q4K"
    elif "mul_mat_vec_lite_1" in raw:
        fam = "LITE"
    elif "rq4_mmvq" in raw:
        fam = "RQ4"
    elif "qb_mmvq" in raw:
        fam = "QB"
    elif "probe_mmvq" in raw:
        fam = "PROBE"
    else:
        continue
    nums = [int(x) for x in re.findall(r"Li(\d+)E", raw)]
    by[(fam, tuple(nums))] = k

# measured, best-per-variant-per-shape (bench/rq4/kernel/results.md, sec.2)
meas = {
    ("Q4K", (1, 1)): (279, 315, 291), ("Q4K", (2, 1)): (256, 279, 318),
    ("Q4K", (4, 1)): (225, 242, 320), ("Q4K", (8, 1)): (184, 189, 320),
    ("Q4K", (1, 2)): (321, 318, 297), ("Q4K", (1, 4)): (323, 300, 239),
    ("Q4K", (4, 4)): (324, 306, 284),
}
PEAK = 421.0
print("## Q4_K replica (mul_mat_vec_q4_K_1<NWARPS,ROWS>) — n=%d\n" % len(by))
hdr = "| %-16s %5s %4s %6s %7s %7s %8s %7s %8s | %6s %6s %6s |" % (
    "kernel", "VGPR", "thr", "wv/blk", "blk/CU", "wv/CU", "%ceil(CU)", "vgprAlloc",
    "LDS", "lmhead", "ffn_g", "ffn_d")
print(hdr)
print("|" + "-" * (len(hdr) - 2) + "|")
for (fam, nums), k in sorted(by.items()):
    if fam != "Q4K":
        continue
    nw, rw = nums[0], nums[1]
    o = k["occupancy"][str(nw * 32)]
    v = k["md_vgpr_count"]; m = meas.get((fam, (nw, rw)), (None,) * 3)
    print("| %-16s %5d %4d %6d %7d %7d %7.0f%% %7d %8d | %6s %6s %6s |" % (
        "<%d,%d>" % (nw, rw), v, nw * 32, o["waves_per_block"], o["blocks_per_cu"],
        o["waves_per_cu"], o["pct_of_cu_ceiling"], o["vgpr_alloc"],
        k["md_group_segment_fixed_size"],
        m[0] or "-", m[1] or "-", m[2] or "-"))
print("\n(pct of CU wave ceiling = %d waves; GB/s = %% of %d GB/s peak)\n" % (
    d["arch"]["max_waves_per_simd"] * d["arch"]["simds_per_cu"], PEAK))

for fam in ("PROBE", "RQ4", "LITE", "QB"):
    print("## %s variants\n" % fam)
    print("| %-16s %5s %4s %5s %5s %7s %7s %8s |" % (
        "kernel", "VGPR", "thr", "wv/b", "blk/CU", "wv/CU", "%ceil", "LDS"))
    print("|---|---|---|---|---|---|---|---|")
    for (f, nums), k in sorted(by.items()):
        if f != fam:
            continue
        nw = nums[0]
        o = k["occupancy"][str(nw * 32)]
        print("| %-16s %5d %4d %5d %5d %7d %6.0f%% %8d |" % (
            str(tuple(nums)), k["md_vgpr_count"], nw * 32, o["waves_per_block"],
            o["blocks_per_cu"], o["waves_per_cu"], o["pct_of_cu_ceiling"],
            k["md_group_segment_fixed_size"]))
    print()
