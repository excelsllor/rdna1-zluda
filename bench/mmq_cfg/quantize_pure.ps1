# Build "pure" single-type gemma-2b models for the RDNA1 MMQ-vs-hipBLAS per-type table.
# Source is gemma-2b-it.Q4_K_M.gguf (requantised, quality is irrelevant for a speed table).
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$q     = "D:\Ai_Progs\Zluda\bench\mmq_cfg\bin-ref\llama-quantize.exe"
$src   = "D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
$out   = "D:\models_llm\tmp_q"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log   = "D:\Ai_Progs\Zluda\bench\mmq_cfg\quantize.log"
"=== quantize pure gemma-2b models $(Get-Date -Format o) ===" | Out-File $log -Encoding utf8

foreach ($t in @("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")) {
    $dst = Join-Path $out ("gemma-2b-pure-" + $t + ".gguf")
    if (Test-Path $dst) { "SKIP $t (exists)" | Out-File $log -Append -Encoding utf8; continue }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    # --allow-requantize: source is already quantised; --pure: every tensor gets the same type
    cmd /c ('"' + $q + '" --allow-requantize --pure "' + $src + '" "' + $dst + '" ' + $t + ' >> "' + $log + '" 2>&1')
    $rc = $LASTEXITCODE
    $sw.Stop()
    "$t rc=$rc  $([math]::Round($sw.Elapsed.TotalSeconds,1))s  size=$((Get-Item $dst -ErrorAction SilentlyContinue).Length)" | Out-File $log -Append -Encoding utf8
}
"=== done ===" | Out-File $log -Append -Encoding utf8

