"""Which Tensile predicate/schema names does each rocBLAS DLL know?

If a DLL does not know a predicate type that a lazy .dat uses, the corresponding
row of the Hardware tree cannot be resolved and the library is silently skipped.
"""
import os

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
DLLS = {
    "tuned 5.1.1": os.path.join(SDK, "rocblas.dll"),
    "stock 5.7.0": os.path.join(SDK, "rocblas.stock", "rocblas.dll"),
}
TAGS = ["AMDGPU", "Processor", "TruePred", "And", "Or", "Not", "TypesEqual",
        "HighPrecisionAccumulate", "StochasticRounding", "F32XdlMathOp",
        "OperationIdentifier", "Hardware", "ProblemMap", "Placeholder", "Problem",
        "TypesUnequal", "TypeEqual", "FreeSize", "BufferLoadOffsetLimitCheck",
        "AMDGPU", "gfx1010", "gfx1011", "gfx1012", "TENSILE_TAM_SELECTION_ENABLE",
        "ROCBLAS_TENSILE_LIBPATH", "TensileLibrary_lazy_", "library"]

for label, p in DLLS.items():
    data = open(p, "rb").read()
    print("=" * 80)
    print(label, os.path.basename(p), "%.1f MB" % (len(data) / 1048576))
    for tag in TAGS:
        b = tag.encode()
        n = data.count(b)
        print("  %-32s %s (%d)" % (tag, "yes" if n else "NO ", n))
