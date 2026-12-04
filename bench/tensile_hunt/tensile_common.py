"""Shared helpers: read the gfx1010 Tensile libraries that rocBLAS ships in this runtime.

Everything here is static: we only read the .dat msgpack libraries that
D:\\Ai_Progs\\rocm-sdk\\bin\\rocblas\\library ships, and re-implement the
selection rules that Tensile's own source uses (see
D:\\Ai_Progs\\TensileLab\\Tensile\\Tensile\\Source\\lib\\...).

Facts taken from Tensile source (version pinned by rocBLAS 7.1.1, TENSILE_VERSION 4.44.0):

  * ContractionProblem::getIndexNames() assigns
        D = "ij" + batch->'k',  sum/bound index -> 'l'
    so for a GEMM:
        transA=false -> A names "ilk"  -> library  ..._l_Ailk_...
        transA=true  -> A names "lik"  -> library  ..._l_Alik_...
        transB=false -> B names "ljk"  -> library  ..._Bljk_...
        transB=true  -> B names "jlk"  -> library  ..._Bjlk_...
  * rocBLAS builds the problem in tensile_host.cpp ConstructTensileProblem():
        row_stride = 1, col_stride = lda  (always), batch stride = stride_a
        transA=true  -> A dims {k, m, batch}, freeIndex.i = 1, bound.a = 0
        transA=false -> A dims {m, k, batch}, freeIndex.i = 0, bound.a = 1
        transB=false -> B dims {k, n, batch}, freeIndex.i = 1, bound.b = 0
        transB=true  -> B dims {n, k, batch}, freeIndex.i = 0, bound.b = 1
  * ProblemMatchingLibrary (MatchingLibrary.hpp) is "distance based matching":
    the shipped .dat tables are *exact benchmark points* keyed by
        (FreeSizeA, FreeSizeB, BoundSize) == (M, N, K)
    and at runtime Tensile picks the benchmark point with the smallest
    Distance, which for every gfx1010 HH/HH_HPA file is "Euclidean"
    (Distance.hpp: sum of squared raw size deltas, NOT normalised),
    ties broken by the higher recorded speed.
"""

import glob
import os
import re

LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"

TYPE_NAMES = ("HH", "HH_HPA")

FAMILIES = {
    # (transA, transB, HPA) -> file
    ("T", "N", False): "TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat",
    ("T", "T", False): "TensileLibrary_Type_HH_Contraction_l_Alik_Bjlk_Cijk_Dijk_gfx1010.dat",
    ("N", "N", False): "TensileLibrary_Type_HH_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1010.dat",
    ("N", "T", False): "TensileLibrary_Type_HH_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1010.dat",
    ("T", "N", True): "TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat",
    ("T", "T", True): "TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bjlk_Cijk_Dijk_gfx1010.dat",
    ("N", "N", True): "TensileLibrary_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1010.dat",
    ("N", "T", True): "TensileLibrary_Type_HH_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1010.dat",
}

# rocBLAS datatype strings understood by Tensile's override parser
# (UserDrivenTuningParser.cpp convertToDataType)
KNOWN_TYPES = {
    "f16_r", "f32_r", "f64_r", "bf16_r", "i8_r", "i32_r", "f32_c", "f64_c",
}
TYPE_SIZE = {"f16_r": 2, "bf16_r": 2, "f32_r": 4, "f64_r": 8, "i8_r": 1, "i32_r": 4,
             "f32_c": 8, "f64_c": 16}

_cache = {}


def load_tsl(fname):
    """-> (solutions_by_index, table_entries, distance_type)"""
    if fname in _cache:
        return _cache[fname]
    import msgpack

    path = os.path.join(LIB, fname) if not os.path.isabs(fname) else fname
    obj = msgpack.unpackb(open(path, "rb").read(), raw=False, strict_map_key=False)
    sols = {s["index"]: s for s in obj["solutions"]}
    lib = obj["library"]["rows"][0]["library"]
    tbl = lib["table"]
    dist = lib.get("distance", "?")
    _cache[fname] = (sols, tbl, dist)
    return _cache[fname]


def euclid2(key, q):
    return (key[0] - q[0]) ** 2 + (key[1] - q[1]) ** 2 + (key[2] - q[2]) ** 2


def nearest(tbl, q):
    """Re-implement MatchingTable::findBestMatch (Euclidean, tie -> max speed)."""
    best = None
    bestd = None
    for e in tbl:
        d = euclid2(e["key"], q)
        if best is None or d < bestd or (d == bestd and e["speed"] > best["speed"]):
            best, bestd = e, d
    return best, bestd


def winner_exact(tbl, q):
    hits = [e for e in tbl if e["key"] == list(q)]
    if not hits:
        return None
    return max(hits, key=lambda e: e["speed"])


def macros(name):
    """Pull the interesting tuning macros out of a Tensile kernel name."""
    d = {}
    for t in name.split("_"):
        if t.startswith("MT"):
            d["MT"] = t[2:]
        m = re.match(r"^(DU|GSU|WGM|GLVWA|GLVWB|GRVW|VW|VWB|TT|WG|SU|SUS|SVW|WS|ISA|PGR|PLR|EPS|BL|BS|KLA|LDL|LRVW)(\d.*)$", t)
        if m and m.group(1) not in d:
            d[m.group(1)] = m.group(2)
    toks = name.split("_")
    d["BUFFER"] = "SB" if "SB" in toks else ("GB" if "GB" in toks else "base")
    return d


def mt_of(name):
    m = re.search(r"_MT(\d+)x(\d+)x(\d+)_", name)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def size_mapping(sol):
    return sol.get("sizeMapping") or {}


def describe(sol):
    sm = size_mapping(sol)
    mac = macros(sol["name"])
    return {
        "MT": sm.get("macroTile") or list(mt_of(sol["name"])[:2]) + [1],
        "DU": sm.get("depthU"),
        "TT": sm.get("threadTile"),
        "WG": sm.get("workGroup"),
        "GSU": sm.get("globalSplitU"),
        "WGM": sm.get("workGroupMapping"),
        "GLVWA": mac.get("GLVWA"),
        "GLVWB": mac.get("GLVWB"),
        "SB/GB": mac["BUFFER"],
    }


def can_solve_512x512x256(sol):
    """Cheap static subset of ContractionSolution::canSolve() for our shape."""
    sm = size_mapping(sol)
    mt = sm.get("macroTile") or [0, 0, 1]
    du = sm.get("depthU") or 0
    ok = True
    why = []
    if mt[0] > 512 or mt[1] > 512:
        ok = False
        why.append(f"MT {mt[0]}x{mt[1]} > 512")
    if du > 256:
        ok = False
        why.append(f"depthU {du} > K 256")
    if 512 % du and du:
        why.append(f"warning: 512%depthU={512 % du}")
    if 512 % mt[0] or 512 % mt[1]:
        why.append(f"warning: tail tiles ({512 % mt[0]},{512 % mt[1]})")
    return ok, why
