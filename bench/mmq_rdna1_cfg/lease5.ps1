# lease5.ps1 -- final GPU lease: clean pure-Q6_K block, J-knob verification, two J A/B blocks.
$ErrorActionPreference = 'Continue'
Set-Location 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;$env:PATH"
& .\lock.ps1 acquire -Ttl 12 -WaitSec 1800
if ($LASTEXITCODE -ne 0) { 'LOCK NOT ACQUIRED'; exit 1 }
$t0 = Get-Date
"=== lease start $(Get-Date -Format HH:mm:ss)"
try {
    & .\ab.ps1 -Tag pureq6k_pp512 -CandTag pascal_dp4a -P 512 -N 0 -Model 'F:\models_llm\gemma-2b-pure-Q6_K.gguf'

    # does GGML_CUDA_MMQ_J actually reach the config call site? one run, capture stderr
    "--- J knob check"
    $env:GGML_CUDA_MMQ_J = '16'
    & .\bin\rdna2\llama-bench.exe -m D:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 128 -n 0 -r 1 *> results\j_knob_check.log
    Remove-Item Env:\GGML_CUDA_MMQ_J
    (Select-String -Path results\j_knob_check.log -Pattern 'MMQ_J|pp128' | Select-Object -First 3 | ForEach-Object { $_.Line })

    & .\ab.ps1 -Tag j_pp512_j16 -BaseTag rdna2 -CandTag rdna2j -P 512 -N 0 -Rounds 1 -Pairs 2 -CandEnv 'GGML_CUDA_MMQ_J=16'
    & .\ab.ps1 -Tag j_pp128_j16 -BaseTag rdna2 -CandTag rdna2j -P 128 -N 0 -Rounds 1 -Pairs 2 -CandEnv 'GGML_CUDA_MMQ_J=16'
} finally {
    & .\lock.ps1 release
    "=== lease end $(Get-Date -Format HH:mm:ss)  elapsed $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}
