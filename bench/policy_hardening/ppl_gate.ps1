# PPL sanity: gemma-2b Q4_K_M, before vs after the convert.cu nc-converter patch.
# "before" = build-scratch/bin (last build of the tree before this task's edits, 13:22),
# "after"  = build-policy/bin (this task, 16:47 with the K-quant nc cases).
# A contiguous Q4_K_M weight never takes the nc path, so the two must agree exactly; a different
# number would mean the patch disturbed a path that works today.
param(
    [string]$BeforeBin = "D:\Ai_Progs\llama.cpp\build-scratch\bin",
    [string]$AfterBin  = "D:\Ai_Progs\llama.cpp\build-policy\bin",
    [string]$OutDir    = "D:\Ai_Progs\Zluda\bench\policy_hardening",
    [string]$Model     = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf",
    [string]$Corpus    = "D:\Ai_Progs\Zluda\bench\dequant_fast\ppl_corpus.txt",
    [int]$Chunks       = 16
)

$ErrorActionPreference = "Continue"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$pplArgs = "-m `"$Model`" -f `"$Corpus`" -b 512 -c 512 --chunks $Chunks -ngl 99 -fa 0"

function Run-Ppl([string]$bin, [string]$tag) {
    $exe = Join-Path $bin "llama-perplexity.exe"
    $out = Join-Path $OutDir "ppl_$tag.log"
    "=== $tag  $exe  args=$pplArgs  start=$(Get-Date -Format o)" | Out-File $out -Encoding utf8
    Push-Location $bin
    cmd /c "`"$exe`" $pplArgs > `"$out.txt`" 2>&1"
    $rc = $LASTEXITCODE
    Pop-Location
    $txt = Get-Content "$out.txt" -ErrorAction SilentlyContinue
    $final = $txt | Select-String -Pattern 'Final estimate: PPL' | Select-Object -Last 1
    $err = $txt | Select-String -Pattern 'CUDA error|GGML_ASSERT|abort' | Select-Object -Last 2
    "=== $tag rc=$rc end=$(Get-Date -Format o)" | Out-File $out -Append -Encoding utf8
    [pscustomobject]@{
        tag   = $tag
        rc    = $rc
        ppl   = if ($final) { ($final.Line -replace '\s+', ' ').Trim() } else { "n/a" }
        error = ($err | ForEach-Object { $_.Line }) -join ' | '
    }
}

$b = Run-Ppl $BeforeBin "before"
$a = Run-Ppl $AfterBin  "after"
"BEFORE ($($b.tag)) rc=$($b.rc) : $($b.ppl)"
"AFTER  ($($a.tag)) rc=$($a.rc) : $($a.ppl)"
if ($b.error -or $a.error) { "errors: before=[$($b.error)] after=[$($a.error)]" }
$nb = [regex]::Match($b.ppl, '= ([\d.]+)').Groups[1].Value
$na = [regex]::Match($a.ppl, '= ([\d.]+)').Groups[1].Value
if ($nb -and $na) {
    $d = [double]$na - [double]$nb
    "delta = {0:N6}  ({1:N4} %)" -f $d, (100.0 * $d / [double]$nb)
}

