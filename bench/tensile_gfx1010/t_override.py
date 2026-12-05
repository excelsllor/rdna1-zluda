"""Build a ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH CSV pinning one solution for one exact problem.

Format (rocBLAS UserDrivenTuningParser, 18-field form):
  transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,stride_a,stride_b,stride_c,
  a_type,b_type,compute_type,solution_index
The parser decrements solution_index, i.e. the value written must be <dat index> + 1.
"""

HEADER = ("transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,stride_a,stride_b,stride_c,"
          "a_type,b_type,compute_type,solution_index")


def line(M, N, K, dat_index, transA="T", transB="N", batch=1,
         a_type="f16_r", b_type="f16_r", compute="f16_r", lda=None, ldb=None, ldc=None,
         sa=0, sb=0, sc=0, beta=0):
    lda = K if lda is None else lda
    ldb = K if ldb is None else ldb
    ldc = M if ldc is None else ldc
    return "%s,%s,%d,%d,%d,%d,1,%d,%d,%d,%d,%d,%d,%d,%s,%s,%s,%d" % (
        transA, transB, M, N, batch, K, beta, lda, ldb, ldc, sa, sb, sc,
        a_type, b_type, compute, dat_index + 1)


if __name__ == "__main__":
    import sys
    # (M, N, K, dat index) taken from the static report of the tuned HH library
    rows = [
        (512, 2048, 2048, 1077939066),   # MT128x128x16, the kernel the 5.1.1 DLL picks
        (512, 8192, 2048, 1077939049),   # MT128x256x16
    ]
    out = sys.argv[1] if len(sys.argv) > 1 else "override_hh.csv"
    with open(out, "w", newline="\r\n") as f:
        f.write(HEADER + "\n")
        for M, N, K, idx in rows:
            f.write(line(M, N, K, idx) + "\n")
    print(open(out).read())
