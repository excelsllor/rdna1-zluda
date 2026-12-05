# leaseC.ps1 -- correctness rdna3, pp512 A/B for rdna3, plus two J-forcing sanity blocks on rdna2.
# J=8 must be clearly *slower* than the automatic J=64 at pp512 if GGML_CUDA_MMQ_J really applies.
$ErrorActionPreference = 'Continue'
Set-Location 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
& .\lock.ps1 acquire -Ttl 12 -WaitSec 1800
if ($LASTEXITCODE -ne 0) { 'LOCK NOT ACQUIRED'; exit 1 }
$t0 = Get-Date
"=== lease start $(Get-Date -Format HH:mm:ss)"
try {
    & .\correct.ps1 -Family rdna3
    & .\ab.ps1 -Tag fam_rdna3_pp512 -CandTag rdna3 -P 512 -N 128
    & .\ab.ps1 -Tag j_pp512_j08 -CandTag rdna2 -CandEnv 'GGML_CUDA_MMQ_J=8'  -P 512 -N 0
    & .\ab.ps1 -Tag j_pp512_j16 -CandTag rdna2 -CandEnv 'GGML_CUDA_MMQ_J=16' -P 512 -N 0
} finally {
    & .\lock.ps1 release
    "=== lease end $(Get-Date -Format HH:mm:ss)  elapsed $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}
