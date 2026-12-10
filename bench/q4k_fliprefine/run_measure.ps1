<#
  run_measure.ps1 -- one command: refine + measure, for the Q4_K flip-refinement study.

  1. refine gemma-2b-it.Q4_K_M with the full (block-diagonal fallback) Hessian
     -> gemma-2b-it.Q4_K_M.flip-full.gguf   (+ cached Hessians _hess_full.npz)
  2. refine the same file with the diagonal-only Hessian (derived from the same
     calibration pass, so both arms share one Hessian build)
     -> gemma-2b-it.Q4_K_M.flip-diag.gguf
  3. PPL for base / diag / full on the canonical harness (bench\q4k_kernel\ppl_text.txt,
     -c 512 -b 512 --chunks 16 -> 4 chunks, the 8.3105 anchor) and on a held-out
     Shakespeare tail (disjoint from the calibration prefix, 8 chunks = 4096 tokens).

  Every PPL run takes the GPU lock (12 min lease, released right after) and runs with
  the *fallback* rocBLAS Tensile pack, i.e. K-quants stay on MMQ: that is the route
  the 8.3105 anchor was measured on.  Set -Tuned to measure with the tuned pack
  (K-quants route to hipBLAS, PPL shifts +0.5% by route alone).

  Usage:
    powershell -File run_measure.ps1              # full pipeline (~25 min CPU + 6 PPL runs)
    powershell -File run_measure.ps1 -SkipRefine  # only the PPL table
#>
param(
    [switch]$SkipRefine,
    [switch]$Tuned,
    [string]$Model  = "D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf",
    [string]$Target = "D:\models_llm\tmp_q\gemma-2b-pure-Q8_0.gguf",
    [string]$Work   = "D:\Ai_Progs\Zluda\bench\q4k_fliprefine",
    [int]$Tokens    = 4096,
    [int]$Iters     = 128
)

$ErrorActionPreference = "Stop"
$python  = "python"
$bin     = "D:\Ai_Progs\llama.cpp\build-scratch\bin"
$lockf   = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$owner   = "q4k-fliprefine"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$bin;" + $env:PATH
if ($Tuned) { $env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned" } else { $env:ROCBLAS_TENSILE_LIBPATH = $null }

$full = Join-Path $Work "gemma-2b-it.Q4_K_M.flip-full.gguf"
$diag = Join-Path $Work "gemma-2b-it.Q4_K_M.flip-diag.gguf"
$hess = Join-Path $Work "_hess_full.npz"

if (-not $SkipRefine) {
    Write-Host "=== refine: full / block-diagonal Hessian"
    & $python (Join-Path $Work "flip_refine_q4k.py") --model $Model --target $Target `
        --calib (Join-Path $Work "calib_shakespeare.txt") --out $full `
        --hess full --seq-len 512 --max-tokens $Tokens --iters $Iters `
        --ids-cache (Join-Path $Work "_ids_calib_$Tokens.txt") --save-hess $hess `
        --stats-json (Join-Path $Work "stats_full.json")
    if ($LASTEXITCODE -ne 0) { throw "full refinement failed" }

    Write-Host "=== refine: diagonal Hessian (same calibration pass)"
    & $python (Join-Path $Work "flip_refine_q4k.py") --model $Model --target $Target `
        --calib (Join-Path $Work "calib_shakespeare.txt") --out $diag `
        --hess diag --load-hess $hess --iters $Iters `
        --stats-json (Join-Path $Work "stats_diag.json")
    if ($LASTEXITCODE -ne 0) { throw "diagonal refinement failed" }
}

# ---------------------------------------------------------------- PPL (GPU lock)
function Invoke-Ppl([string]$model, [string]$text, [int]$chunks, [string]$tag) {
    # acquire
    $deadline = (Get-Date).AddMinutes(20)
    while (Test-Path $lockf) {
        $line = (Get-Content $lockf -Raw).Trim() -split '\s+'
        if ($line[0] -eq $owner) { break }
        $age = ((Get-Date) - [datetime]::ParseExact($line[1], "HH:mm:ss", $null)).TotalMinutes
        if ($age -gt [double]$line[2]) { Write-Host "  stale lock ($($line[0])), taking over"; break }
        if ((Get-Date) -gt $deadline) { throw "GPU lock busy: $line" }
        Write-Host "  GPU lock held by $($line[0]) ($($line[1])), waiting 60 s"
        Start-Sleep -Seconds 60
    }
    "$owner $((Get-Date).ToString('HH:mm:ss')) 12" | Set-Content $lockf
    try {
        $out = & (Join-Path $bin "llama-perplexity.exe") -m $model -f $text `
                 -c 512 -b 512 --chunks $chunks -ngl 99 2>&1
        $ppl  = ($out | Select-String -Pattern "Final estimate: PPL = ([\d.]+)") | ForEach-Object { $_.Matches[0].Groups[1].Value }
        $est  = ($out | Select-String -Pattern "Final estimate: PPL = .*") | ForEach-Object { $_.Line.Trim() }
        Write-Host ("  {0,-28} chunks={1,-5} {2}" -f $tag, $chunks, $est)
        return $ppl
    } finally {
        if (Test-Path $lockf) { Remove-Item $lockf -Force }
    }
}

$texts = @(
    @{ path = "D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt"; chunks = 16; name = "ppl_text (2369 tok)" },
    @{ path = (Join-Path $Work "eval_shakespeare_tail.txt"); chunks = 16; name = "held-out shakespeare (8192 tok)" }
)

$rows = @()
foreach ($t in $texts) {
    Write-Host "=== PPL on $($t.name)"
    foreach ($m in @(@{ p = $Model; n = "base" }, @{ p = $diag; n = "diag" }, @{ p = $full; n = "full" })) {
        $p = Invoke-Ppl $m.p $t.path $t.chunks "$($t.name)/$($m.n)"
        $rows += [pscustomobject]@{ text = $t.name; arm = $m.n; ppl = [double]$p }
    }
    Start-Sleep -Seconds 2
}

$rows | Format-Table -AutoSize
$rows | Export-Csv (Join-Path $Work "ppl_table.csv") -NoTypeInformation
Write-Host "wrote $(Join-Path $Work 'ppl_table.csv')"
