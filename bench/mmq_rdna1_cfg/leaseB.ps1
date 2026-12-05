# leaseB.ps1 -- correctness gcn+ampere, pp512 A/B for gcn and ampere.
$ErrorActionPreference = 'Continue'
Set-Location 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
& .\lock.ps1 acquire -Ttl 12 -WaitSec 1800
if ($LASTEXITCODE -ne 0) { 'LOCK NOT ACQUIRED'; exit 1 }
$t0 = Get-Date
"=== lease start $(Get-Date -Format HH:mm:ss)"
try {
    & .\correct.ps1 -Family gcn
    & .\correct.ps1 -Family ampere
    & .\ab.ps1 -Tag fam_gcn_pp512    -CandTag gcn    -P 512 -N 128
    & .\ab.ps1 -Tag fam_ampere_pp512 -CandTag ampere -P 512 -N 128
} finally {
    & .\lock.ps1 release
    "=== lease end $(Get-Date -Format HH:mm:ss)  elapsed $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}
