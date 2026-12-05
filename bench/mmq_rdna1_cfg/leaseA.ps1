# leaseA.ps1 -- one GPU lease: correctness for two families + one pp512 A/B block each.
$ErrorActionPreference = 'Continue'
Set-Location 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
& .\lock.ps1 acquire -Ttl 12 -WaitSec 1800
if ($LASTEXITCODE -ne 0) { 'LOCK NOT ACQUIRED'; exit 1 }
$t0 = Get-Date
"=== lease start $(Get-Date -Format HH:mm:ss)"
try {
    & .\correct.ps1 -Family pascal_older
    & .\correct.ps1 -Family pascal_dp4a
    & .\ab.ps1 -Tag fam_pascal_older_pp512 -CandTag pascal_older -P 512 -N 128
    & .\ab.ps1 -Tag fam_pascal_dp4a_pp512  -CandTag pascal_dp4a  -P 512 -N 128
} finally {
    & .\lock.ps1 release
    "=== lease end $(Get-Date -Format HH:mm:ss)  elapsed $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}
