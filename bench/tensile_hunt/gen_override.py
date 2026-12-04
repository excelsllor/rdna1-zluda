"""Generate and statically validate a ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH CSV
for the gfx1010 GEMM  M=512 N=512 K=256, batch=8, A broadcast, fp16 in.

The file format is decoded from Tensile's own parser:
  Tensile/Source/lib/source/UserDrivenTuningParser.cpp  (getContractionProblemsFromFile)
  15 fields: transA,transB,M,N,batch_count,K,alpha,beta,lda,ldb,ldc,a_type,b_type,compute_type,solution_index
  18 fields: transA,transB,M,N,batch_count,K,alpha,beta,lda,ldb,ldc,stride_a,stride_b,stride_c,a_type,b_type,compute_type,solution_index
  (anything else -> line ignored)
and from  MasterSolutionLibrary.hpp :: setOverridesFromFile():
    int sol_idx = csv_solution_index - 1;   // NOTE: one-based!
    getSolutionByIndex(sol_idx)             // measured index from the .dat msgpack
Therefore the value written in the CSV must be  dat_index + 1.

Matching of an override against a live call (UserDrivenTuningParser.hpp Comparison<>)
is an *exact* compare of: transA, transB, a_type, c_type, HPA, M, N, K, batch,
beta, lda, stride_a, ldb, stride_b, ldc, stride_c.
  * lda/ldb/ldc here are the BLAS leading dimensions (rocBLAS always builds the
    Tensile descriptor as strides = {1, ld, batch_stride}).
  * HPA is derived, not written: HPA = sizeof(compute_type) > sizeof(a_type).
    f16 in / f32 compute -> HH_HPA libraries, f16 in / f16 compute -> HH libraries.
  * stride_a = 0 encodes the broadcast (one A for all batches).

Usage:
    python gen_override.py            # write gfx1010_512x512x256_b8.csv + validate
    python gen_override.py --check x.csv
"""

import itertools
import os
import sys

from tensile_common import (FAMILIES, KNOWN_TYPES, TYPE_SIZE, describe,
                            can_solve_512x512x256, load_tsl, nearest, macros)

M, N, K, BATCH = 512, 512, 256, 8
LDC = M
STRIDE_C = M * N            # 262144
STRIDE_B = K * N            # 131072 for transB=N, same byte-count either way

# Champion solutions chosen from the *same* family that the live problem loads.
# Rationale for each: "won at" = the exact-key benchmark point that the tuned
# library recorded as fastest, on this exact gfx1010 build.
CHAMPION = {
    # (transA, transB, HPA): (dat_index, note)
    ("T", "N", False): (1077939066, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024x1024x1024 (59.0) and 1024x1024x256 (46.8)"),
    ("T", "T", False): (1077938556, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM8, winner at 1024^3 (28212)"),
    ("N", "N", False): (1077937136, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024^3 (63.7)"),
    ("N", "T", False): (1077936166, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024^3 (30229)"),
    ("T", "N", True):  (1077939293, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024x1024x256 (47.2)"),
    ("T", "T", True):  (1077938673, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024^3 (25675)"),
    ("N", "N", True):  (1077937429, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024^3 (58.4)"),
    ("N", "T", True):  (1077936332, "MT128x128x16 TT8_8 WG16x16 GLVW8 WGM4, winner at 1024^3 (27688)"),
}

ALT = {  # secondary candidates worth an A/B on the card
    ("T", "N", False): [1077939066, 1077937136],
    ("T", "N", True): [1077939293, 1077939297, 1077939258],
}


def ld_for(trans, dim):
    """BLAS leading dimension of A (dim = K if transA=T else M) / B."""
    return dim


def line(transA, transB, hpa, beta, stride_a, idx, nfields=18):
    a_t = "f16_r"
    c_t = "f16_r"
    comp_t = "f32_r" if hpa else "f16_r"
    lda = K if transA == "T" else M      # A is KxM (T) or MxK (N), K contiguous -> ld=K / M
    ldb = K if transB == "N" else N      # B is KxN (N) or NxK (T)
    head = [transA, transB, str(M), str(N), str(BATCH), str(K), "1", str(beta),
            str(lda), str(ldb), str(LDC)]
    tail = [a_t, a_t, comp_t, str(idx + 1)]   # +1: parser subtracts one
    if nfields == 18:
        return ",".join(head + [str(stride_a), str(STRIDE_B), str(STRIDE_C)] + tail)
    return ",".join(head + tail)


def validate(path, verbose=True):
    """Re-implement UserDrivenTuningParser + MasterSolutionLibrary checks."""
    problems = []
    errs = []
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            s = raw.strip()
            if not s or "," not in s:
                continue
            if "transA" in s:
                continue
            e = [x.strip() for x in s.split(",")]
            if len(e) not in (15, 18):
                errs.append(f"{path}:{ln}: {len(e)} fields (need 15 or 18) -> line DROPPED by rocBLAS")
                continue
            try:
                m, n, b, k = int(e[2]), int(e[3]), int(e[4]), int(e[5])
                beta = float(e[7])
                lda, ldb, ldc = int(e[8]), int(e[9]), int(e[10])
                if len(e) == 18:
                    sa, sb, sc = int(e[11]), int(e[12]), int(e[13])
                    a_t, c_t, comp_t, sidx = e[14], e[15], e[16], int(e[17])
                else:
                    sa = sb = sc = 1 if b <= 1 else 0   # parser default (b>1: ld*dim)
                    if b > 1:
                        sa = lda * (m if e[0] != "N" else k)
                        sb = ldb * (k if e[1] != "N" else n)
                        sc = ldc * n
                    a_t, c_t, comp_t, sidx = e[11], e[12], e[13], int(e[14])
            except Exception as ex:
                errs.append(f"{path}:{ln}: unparsable ({ex}) -> line DROPPED")
                continue
            if a_t not in KNOWN_TYPES or c_t not in KNOWN_TYPES or comp_t not in KNOWN_TYPES:
                errs.append(f"{path}:{ln}: unknown datatype -> line DROPPED")
                continue
            hpa = TYPE_SIZE[comp_t] > TYPE_SIZE[a_t]
            key = (e[0], e[1], hpa)
            if key not in FAMILIES:
                errs.append(f"{path}:{ln}: trans/type combo {key} has no gfx1010 library")
                continue
            fname = FAMILIES[key]
            sols, tbl, dist = load_tsl(fname)
            dat_idx = sidx - 1
            sol = sols.get(dat_idx)
            if sol is None:
                errs.append(f"{path}:{ln}: index {sidx} -> dat index {dat_idx} NOT in {fname}")
                continue
            pt = sol["problemType"]
            want_ident = "Contraction_l_%s_%s_Cijk_Dijk" % (
                "Alik" if e[0] != "N" else "Ailk", "Bljk" if e[1] == "N" else "Bjlk")
            checks = [
                (pt["operationIdentifier"] == want_ident, f"identifier {pt['operationIdentifier']} != {want_ident}"),
                (pt["highPrecisionAccumulate"] == hpa, "HPA mismatch"),
                (pt["aType"] == "Half" and pt["cType"] == "Half", "types not Half"),
                (pt["stridedBatched"] is True, "solution not stridedBatched"),
            ]
            for ok, msg in checks:
                if not ok:
                    errs.append(f"{path}:{ln}: {msg} -> canSolve() would fail")
            ok, why = can_solve_512x512x256(sol)
            if not ok:
                errs.append(f"{path}:{ln}: cannot solve 512x512x256: {why}")
            d = describe(sol)
            problems.append(dict(line=ln, key=key, m=m, n=n, k=k, batch=b, beta=beta,
                                 lda=lda, ldb=ldb, ldc=ldc, sa=sa, sb=sb, sc=sc,
                                 a_t=a_t, c_t=c_t, comp_t=comp_t, hpa=hpa,
                                 csv=sidx, dat=dat_idx, name=sol["name"], d=d,
                                 library=fname))
    if verbose:
        for p in problems:
            print(f"  line {p['line']}: {p['key']} M{p['m']} N{p['n']} K{p['k']} b{p['batch']} "
                  f"beta={p['beta']} ld=({p['lda']},{p['ldb']},{p['ldc']}) strides=({p['sa']},{p['sb']},{p['sc']}) "
                  f"csv_idx={p['csv']} -> dat_idx={p['dat']}")
            print(f"     {p['d']['MT']} DU{p['d']['DU']} TT{p['d']['TT']} WG{p['d']['WG']} "
                  f"GLVW{p['d']['GLVWA']}/{p['d']['GLVWB']} GSU{p['d']['GSU']} WGM{p['d']['WGM']} {p['d']['SB/GB']}")
            print(f"     {p['name'][:110]}")
        print(f"\n  {len(problems)} usable lines, {len(errs)} problems")
        for e in errs:
            print("  !!", e)
    return problems, errs


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "gfx1010_512x512x256_b8.csv")
    lines = ["# transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,stride_a,stride_b,stride_c,a_type,b_type,compute_type,solution_index"]
    # transA=T is what llama.cpp emits for this call (A = weight [M][K], K contiguous
    # -> concolumn-major KxM, lda=K). Cover transB=N and transB=T because the trace
    # is the only way to know for sure; a non-matching line is inert.
    for (tA, tB, hpa), (idx, note) in sorted(CHAMPION.items()):
        if tA != "T":
            continue
        for beta in (0, 1):
            for sa in (0, K * M):        # broadcast A, and materialised A
                lines.append(line(tA, tB, hpa, beta, sa, idx))
    with open(out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}\n")
    probs, errs = validate(out)
    return 0 if not errs else 1


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--check":
        p, e = validate(sys.argv[2])
        sys.exit(0 if not e else 1)
    sys.exit(main())
