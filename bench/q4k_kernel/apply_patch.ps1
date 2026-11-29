# B6 / q4k: apply an RDNA1 mmvq-table config to llama.cpp and rebuild ggml-hip.
# Always restores mmvq.cu from mmvq.cu.orig first, so runs are reproducible.
#   powershell -File apply_patch.ps1 -Nwarps 4 -Rows 2 -SmallK $true
#   powershell -File apply_patch.ps1 -Revert
param(
  [int]$Nwarps = 0,
  [int]$Rows = 0,
  [bool]$SmallK = $false,
  [switch]$Revert,
  [switch]$NoBuild,
  [string]$TypesExpr = "type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K"
)
$ErrorActionPreference = 'Stop'
$src  = 'D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu'
$orig = 'D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu.orig'
$ninja = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$logdir = 'D:\Ai_Progs\Zluda\bench\q4k_kernel\logs'

if (-not (Test-Path $orig)) { throw "missing backup $orig" }
Copy-Item $orig $src -Force
if ($Revert) { "reverted mmvq.cu from .orig" }
else {
  $txt = (Get-Content $src -Raw) -replace "`r`n", "`n"

  # ---- 1. calc_nwarps: RDNA1 ncols_dst==1 ----
  $old1 = @"
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
"@
  $new1 = @"
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                // B6/q4k (RX 5700 XT): was 1. Tuned in bench/q4k_kernel, see results.md.
                return $Nwarps;
"@
  if (-not $txt.Contains($old1)) { throw "calc_nwarps RDNA1 anchor not found" }
  $txt = $txt.Replace($old1, $new1)

  # ---- 2. calc_rows_per_block: dedicated RDNA1 branch, before the shared one ----
  $anchor = "static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {"
  if (-not $txt.Contains($anchor)) { throw "calc_rows_per_block anchor not found" }
  $branch = $anchor + @"

    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        // B6/q4k: gfx1010 re-reads the whole q8_1 x row for every weight row when
        // rows_per_block == 1; $Rows rows share those loads. Measured on gemma-2b shapes.
        if (ncols_dst == 1) {
            if (small_k) {
                return nwarps;
            }
            return ($TypesExpr) ? $Rows : 1;
        }
        switch (ncols_dst) {
            case 2: case 3: case 4: case 5: case 6: case 7: case 8:
                return 2;
            default:
                return 1;
        }
    }
"@
  $txt = $txt.Replace($anchor, $branch)
  # drop RDNA1 from the shared GENERIC/GCN/TURING/GB10 branch so the new branch wins
  $txt = $txt.Replace(
    "if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {",
    "if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10) {")

  # ---- 3. should_use_small_k: allow it on RDNA1 (upstream disables it for all RDNA) ----
  if ($SmallK) {
    $old3 = "GGML_CUDA_CC_IS_RDNA(cc)) {"
    $new3 = "(GGML_CUDA_CC_IS_RDNA(cc) && !GGML_CUDA_CC_IS_RDNA1(cc))) {"
    if (-not $txt.Contains($old3)) { throw "small_k anchor not found" }
    $txt = $txt.Replace($old3, $new3)
  }

  $txt = $txt -replace "`n", "`r`n"
  Set-Content -Path $src -Value $txt -NoNewline
  "patched mmvq.cu: nwarps=$Nwarps rows=$Rows small_k=$SmallK"
}

if (-not $NoBuild) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul && `"$ninja`" -C D:\Ai_Progs\llama.cpp\build-scratch ggml-hip > `"$logdir\rebuild_patch.log`" 2>&1"
  $rc = $LASTEXITCODE
  $sw.Stop()
  "rebuild rc=$rc seconds=$([math]::Round($sw.Elapsed.TotalSeconds,1))"
  if ($rc -ne 0) { Get-Content "$logdir\rebuild_patch.log" -Tail 25 }
}
