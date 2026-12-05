# lease.ps1 -- one GPU lease: acquire, run the requested work, release.
#   & .\lease.ps1 -Correct "pascal_older,pascal_dp4a" -Blocks "fam_pascal_older_pp512:pascal_older:512:128:2:2"
# A block spec is tag:candtag:P:N:rounds:pairs (rounds/pairs optional, default 2:2).
param(
    [string]$Correct = '',
    [string[]]$Blocks = @(),
    [string]$Model = 'D:\models_llm\gemma-side-cand.gguf',
    [string]$BaseEnv = '',
    [string]$CandEnv = '',
    [int]$Ttl = 12,
    [int]$WaitSec = 1800
)
$ErrorActionPreference = 'Continue'
Set-Location 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
& .\lock.ps1 acquire -Ttl $Ttl -WaitSec $WaitSec
if ($LASTEXITCODE -ne 0) { 'LOCK NOT ACQUIRED'; exit 1 }
$t0 = Get-Date
"=== lease start $(Get-Date -Format HH:mm:ss)"
try {
    if ($Correct) {
        foreach ($f in ($Correct -split ',')) {
            if ($f.Trim()) { & .\correct.ps1 -Family $f.Trim() }
        }
    }
    foreach ($spec in $Blocks) {
        if (-not $spec.Trim()) { continue }
        $p = $spec -split '\|'
        $tag = $p[0]; $cand = $p[1]; $pn = [int]$p[2]; $n = [int]$p[3]
        $rounds = if ($p.Count -gt 4) { [int]$p[4] } else { 2 }
        $pairs  = if ($p.Count -gt 5) { [int]$p[5] } else { 2 }
        $blk_model = if ($p.Count -gt 6 -and $p[6]) { $p[6] } else { $Model }
        $be = if ($p.Count -gt 7 -and $p[7]) { $p[7] } else { $BaseEnv }
        $ce = if ($p.Count -gt 8 -and $p[8]) { $p[8] } else { $CandEnv }
        & .\ab.ps1 -Tag $tag -CandTag $cand -P $pn -N $n -Rounds $rounds -Pairs $pairs `
                   -Model $blk_model -BaseEnv $be -CandEnv $ce
    }
} finally {
    & .\lock.ps1 release
    "=== lease end $(Get-Date -Format HH:mm:ss)  elapsed $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min"
}

