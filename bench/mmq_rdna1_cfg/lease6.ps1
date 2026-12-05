# lease6.ps1 -- last GPU lease: the winning family *and* the winning J together, vs today's default.
$ErrorActionPreference = 'Continue'
Set-Location 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
& .\lock.ps1 acquire -Ttl 12 -WaitSec 1800
if ($LASTEXITCODE -ne 0) { 'LOCK NOT ACQUIRED'; exit 1 }
$t0 = Get-Date
"=== lease start $(Get-Date -Format HH:mm:ss)"
try {
    & .\ab.ps1 -Tag combo_dp4a_j16_pp512 -BaseTag rdna2 -CandTag pascal_dp4a -P 512 -N 0 -CandEnv 'GGML_CUDA_MMQ_J=16'
    & .\ab.ps1 -Tag combo_dp4a_j16_pp128 -BaseTag rdna2 -CandTag pascal_dp4a -P 128 -N 0 -CandEnv 'GGML_CUDA_MMQ_J=16'
    & .\ab.ps1 -Tag combo_dp4a_j16_pp2048 -BaseTag rdna2 -CandTag pascal_dp4a -P 2048 -N 0 -CandEnv 'GGML_CUDA_MMQ_J=16'
} finally {
    & .\lock.ps1 release
    "=== lease end $(Get-Date -Format HH:mm:ss)  elapsed $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}
