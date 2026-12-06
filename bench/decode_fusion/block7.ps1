# block7.ps1 -- isolate the one place where the fusion is not bit-exact:
# is it the rocBLAS GEMM route (K-quants switch to hipBLAS above batch 128 when the
# tuned Tensile pack is visible) or the batched kernel itself?
$ErrorActionPreference = "Continue"
$BENCH = "D:\Ai_Progs\llama.cpp\build-fusion\bin"
$D     = "D:\Ai_Progs\Zluda\bench\decode_fusion"
$out   = Join-Path $D "logs"
$model = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"

$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
if (Test-Path $lock) {
    $parts = ((Get-Content $lock -Raw).Trim()) -split '\s+'
    $age   = ([datetime]::Now - [datetime]::ParseExact($parts[1], "HH:mm:ss", $null)).TotalMinutes
    if ($parts[0] -ne "decode-fusion" -and $age -lt [int]$parts[2]) { Write-Host "[lock] busy"; exit 3 }
}
"decode-fusion $((Get-Date).ToString('HH:mm:ss')) 12" | Set-Content -Path $lock -Encoding ascii
Write-Host "[lock] acquired $((Get-Date).ToString('HH:mm:ss'))"

$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BENCH;" + $env:PATH

$p137 = "In the beginning the Universe was created. This has made a lot of people very angry and been widely regarded as a bad move. Many races believe that it was created by some sort of God, though the Jatravartid people of Viltvodle VI believe that the entire Universe was in fact sneezed out of the nose of a being called the Great Green Arkleseizure. The Jatravartids, who live in perpetual fear of the time they call The Coming of the Great White Handkerchief, are small blue creatures with more than fifty arms each, and are therefore unique in being the only race in history to have invented the aerosol deodorant before the wheel."
$p545 = $p137 + " " + $p137 + " " + $p137 + " " + $p137

function Run([string]$tag, [string]$prompt, [bool]$fuse, [bool]$tuned) {
    if ($fuse) { $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1" }
    else { Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue }
    if ($tuned) { $env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned" }
    else { Remove-Item Env:\ROCBLAS_TENSILE_LIBPATH -ErrorAction SilentlyContinue }
    & "$D\tokid.exe" $model 8 "$out\lg5_$tag.bin" $prompt 2>&1 | Out-File -Encoding utf8 "$out\tokid_$tag.txt"
    Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue
}

try {
    # tuned pack visible: K-quants >= 128 columns go to hipBLAS
    Run "t137_base" $p137 $false $true
    Run "t137_both" $p137 $true  $true
    Run "t545_base" $p545 $false $true
    Run "t545_both" $p545 $true  $true
    # no tuned pack: the routing policy keeps K-quants on MMQ at every batch
    Run "n137_base" $p137 $false $false
    Run "n137_both" $p137 $true  $false
    Run "n545_base" $p545 $false $false
    Run "n545_both" $p545 $true  $false

    foreach ($c in @(
        @("t137_base","t137_both","137 tokens, tuned pack (hipBLAS above 128)"),
        @("t545_base","t545_both","545 tokens, tuned pack (hipBLAS)"),
        @("n137_base","n137_both","137 tokens, no tuned pack (MMQ only)"),
        @("n545_base","n545_both","545 tokens, no tuned pack (MMQ only)")
    )) {
        Write-Host "=== $($c[2]) ==="
        & py -3.11 "$D\cmp_tokid.py" "$out\tokid_$($c[0]).txt" "$out\tokid_$($c[1]).txt" "$out\lg5_$($c[0]).bin" "$out\lg5_$($c[1]).bin"
    }
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
