# block6.ps1 -- where the arithmetic stops being bit-identical.
# The 115-token prompt (MMQ, ubatch <= 128) was bit-exact under fusion; a 137-token
# prompt was not.  This block separates the two candidate causes (rocBLAS GEMM route
# above 128 tokens vs the batched kernel itself) and adds a base-vs-base control.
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
$env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned"

$p137 = "In the beginning the Universe was created. This has made a lot of people very angry and been widely regarded as a bad move. Many races believe that it was created by some sort of God, though the Jatravartid people of Viltvodle VI believe that the entire Universe was in fact sneezed out of the nose of a being called the Great Green Arkleseizure. The Jatravartids, who live in perpetual fear of the time they call The Coming of the Great White Handkerchief, are small blue creatures with more than fifty arms each, and are therefore unique in being the only race in history to have invented the aerosol deodorant before the wheel."
$p545 = $p137 + " " + $p137 + " " + $p137 + " " + $p137

function Run([string]$tag, [string]$prompt, [bool]$fuse, [string]$extra) {
    if ($fuse) { $env:LLAMA_FUSION_QKV = "1"; $env:LLAMA_FUSION_FFN = "1" }
    else { Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN -ErrorAction SilentlyContinue }
    if ($extra) { Set-Item "Env:\$extra" "1" } else { Remove-Item Env:\GGML_CUDA_FORCE_MMQ -ErrorAction SilentlyContinue }
    & "$D\tokid.exe" $model 8 "$out\lg4_$tag.bin" $prompt 2>&1 | Out-File -Encoding utf8 "$out\tokid_$tag.txt"
    Remove-Item Env:\LLAMA_FUSION_QKV,Env:\LLAMA_FUSION_FFN,Env:\GGML_CUDA_FORCE_MMQ -ErrorAction SilentlyContinue
}

try {
    Run "m137_base_a"  $p137 $false ""
    Run "m137_base_b"  $p137 $false ""
    Run "m137_both"    $p137 $true  ""
    Run "m137_base_mmq_a" $p137 $false "GGML_CUDA_FORCE_MMQ"
    Run "m137_both_mmq"   $p137 $true  "GGML_CUDA_FORCE_MMQ"
    Run "m545_base_a"  $p545 $false ""
    Run "m545_both"    $p545 $true  ""

    foreach ($c in @(
        @("m137_base_a","m137_base_b","control: base vs base, 137 tokens"),
        @("m137_base_a","m137_both","fusion, 137 tokens (hipBLAS route)"),
        @("m137_base_mmq_a","m137_both_mmq","fusion, 137 tokens, GGML_CUDA_FORCE_MMQ=1"),
        @("m545_base_a","m545_both","fusion, 545 tokens (ubatch 512 -> hipBLAS)")
    )) {
        Write-Host "=== $($c[2]) ==="
        & py -3.11 "$D\cmp_tokid.py" "$out\tokid_$($c[0]).txt" "$out\tokid_$($c[1]).txt" "$out\lg4_$($c[0]).bin" "$out\lg4_$($c[1]).bin"
    }
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
