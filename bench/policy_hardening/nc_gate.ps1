# Task 2 -- non-contiguous K-quant on the hipBLAS route: abort before, pass after.
# "before" = a frozen pre-fix binary tree, "after" = the tree with the K-quant cases in
# ggml_get_to_fp16/bf16/fp32_nc_cuda().  Needs the GPU lock (it runs kernels).
param(
    [string]$BeforeBin = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-ref",
    [string]$AfterBin  = "D:\Ai_Progs\llama.cpp\build-policy\bin",
    [string]$OutDir    = "D:\Ai_Progs\Zluda\bench\policy_hardening",
    [string]$Mode      = "narrow",   # narrow | full | fullcublas
    # k_v > k makes src0 rows strided (non-contiguous view) -> the convert_nc branch
    [string]$Params    = 'type_a=q2_K.*k_v=[1-9]'
)

$ErrorActionPreference = "Continue"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
# each test-backend-ops runs from its own bin dir, so it finds its own DLLs
# every K-quant that the shipped RDNA1 policy can send to hipBLAS
$allK = "Q2_K=cublas,Q3_K=cublas,Q4_K=cublas,Q5_K=cublas,Q6_K=cublas"

function Run-One([string]$bin, [string]$tag, [string]$ovr, [string]$extra) {
    $exe = Join-Path $bin "test-backend-ops.exe"
    $log = Join-Path $OutDir "tbo_$tag.log"
    $env:GGML_CUDA_MMQ_TYPE_OVERRIDE = $ovr
    Push-Location $bin
    $argv = "test -o MUL_MAT $extra"
    "=== $tag  exe=$exe  override='$ovr'  args='$argv'  start=$(Get-Date -Format o)" | Out-File $log -Encoding utf8
    cmd /c "`"$exe`" $argv > `"$log.out`" 2>&1"
    $rc = $LASTEXITCODE
    "=== $tag rc=$rc end=$(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
    $tail = Get-Content "$log.out" -ErrorAction SilentlyContinue | Select-Object -Last 12
    Pop-Location
    $env:GGML_CUDA_MMQ_TYPE_OVERRIDE = $null
    return [pscustomobject]@{ tag = $tag; rc = $rc; tail = ($tail -join "`n") }
}

$results = @()
switch ($Mode) {
    "narrow" {
        $results += Run-One $BeforeBin "before_nc"  $allK "-p $Params"
        $results += Run-One $AfterBin  "after_nc"   $allK "-p $Params"
    }
    "full" {
        $results += Run-One $AfterBin "after_full" "" "-j 1"
    }
    "fullcublas" {
        $results += Run-One $AfterBin "after_fullcublas" $allK "-j 1"
    }
}

foreach ($r in $results) {
    "----- $($r.tag) rc=$($r.rc) -----"
    $r.tail
    ""
}
