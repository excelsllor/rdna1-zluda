# Paired A/B: MMQ vs dequant+hipBLAS per quant type, RDNA1 (gfx1010), pure-quant gemma-2b.
# Every run goes through quiet_gate.py so contamination is rejected, not averaged in.
param(
    [string]$BinDir = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-ref",
    [string]$Tag    = "dense"
)
$ErrorActionPreference = "Continue"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$gate = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$out  = "D:\Ai_Progs\Zluda\bench\mmq_cfg"
$bench = Join-Path $BinDir "llama-bench.exe"

$types = @("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
foreach ($t in $types) {
    $model = "D:\models_llm\tmp_q\gemma-2b-pure-$t.gguf"
    if (-not (Test-Path $model)) { "MISSING $model" | Tee-Object -FilePath "$out\run_$Tag.log" -Append; continue }
    $rep = "$out\rep_${Tag}_$t.json"
    $log = "$out\run_${Tag}_$t.log"
    "=== $t  $(Get-Date -Format o) ===" | Out-File $log -Encoding utf8
    cmd /c ('py -3.11 "' + $gate + '" --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 --progress stderr --report "' + $rep + '" --base-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=' + $t + '=mmq" --cand-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=' + $t + '=cublas" -- "' + $bench + '" -m "' + $model + '" -ngl 99 -fa 0 -p 128,512,1024 -n 128 -r 2 >> "' + $log + '" 2>&1')
    "rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Get-Content $log | Select-String -Pattern '^(pp|tg)' | ForEach-Object { "$t  $($_.Line)" } | Tee-Object -FilePath "$out\summary_$Tag.txt" -Append
}
"=== $Tag done $(Get-Date -Format o) ===" | Out-File "$out\run_$Tag.log" -Append -Encoding utf8


