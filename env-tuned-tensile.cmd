@echo off
rem Point rocBLAS at the TUNED gfx1010 Tensile kernel set.
rem
rem Why: our PATH puts D:\Ai_Progs\rocm-sdk\bin\rocblas.stock first, and that DLL resolves its
rem library directory to <dll_dir>\library, where every per-type gfx1010 .dat is a *_fallback_*
rem (generic) kernel -- zero tuned kernels. The tuned pack (207 fp16 / 464 fp16-f32acc / 559 fp32
rem solutions) sits in D:\Ai_Progs\rocm-sdk\bin\rocblas\library and is copied to F: for speed.
rem
rem Measured 2026-12-05 on gemma-2b, pp512, pure Q4_K:
rem   fallback pack :  633 tok/s
rem   tuned pack    : 2040 tok/s   (3.22x)
rem   MMQ route     : 1008 tok/s
rem and end-to-end on gemma-2b-it.Q4_K_M (the shipped policy switches K-quants to hipBLAS above
rem batch 128 when this variable is set): pp512 993 -> 2049 tok/s, tg128 unchanged 143.
rem
rem Use it as:  call env-tuned-tensile.cmd  &&  llama-bench.exe ...
rem Rollback is `set ROCBLAS_TENSILE_LIBPATH=` in a fresh shell.

if not exist "F:\rocm\tensile-tuned\TensileLibrary_lazy_gfx1010.dat" (
    echo [tuned-tensile] pack not found at F:\rocm\tensile-tuned, falling back to the SDK copy
    set "ROCBLAS_TENSILE_LIBPATH=D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
) else (
    set "ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned"
)
echo [tuned-tensile] ROCBLAS_TENSILE_LIBPATH=%ROCBLAS_TENSILE_LIBPATH%
