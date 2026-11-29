# Extract an address range from an llvm-objdump -d dump into a plain llvm-mca .s file.
# Usage: .\extract_loop.ps1 -Dump out\hsaco_disasm.txt -Start 3ABC -End 3B50 -Out out\loop_f16_r8.s
param(
    [Parameter(Mandatory=$true)][string]$Dump,
    [Parameter(Mandatory=$true)][string]$Start,
    [Parameter(Mandatory=$true)][string]$End,
    [Parameter(Mandatory=$true)][string]$Out
)
$ErrorActionPreference = 'Stop'
$lines = Get-Content $Dump
$body = @()
$inside = $false
foreach ($line in $lines) {
    if ($line -match '//\s*([0-9A-Fa-f]{8,16}):') {
        $addr = $Matches[1].ToUpperInvariant().TrimStart('0')
        if ($addr -eq $Start.ToUpperInvariant().TrimStart('0')) { $inside = $true }
        if ($inside) {
            $insn = ($line -split '//')[0].Trim()
            if ($insn) { $body += "`t$insn" }
        }
        if ($addr -eq $End.ToUpperInvariant().TrimStart('0')) { break }
    }
}
if (-not $body) { throw "range $Start..$End not found in $Dump" }
$text = "`t.text`n`t.globl _loop`n_loop:`n" + ($body -join "`n") + "`n"
[IO.File]::WriteAllText((Resolve-Path -LiteralPath (Split-Path $Out -Parent)).Path + '\' + (Split-Path $Out -Leaf), $text, (New-Object Text.UTF8Encoding($false)))
Write-Output "wrote $Out : $($body.Count) instructions"
$body | ForEach-Object { Write-Output $_ }
