# Parse llama-bench logs in logs\ into a table: type, round, tok/s, sd.
# Usage: & .\parse.ps1 -Tag b1
param([string]$Tag = 'b1')
$logs = Get-ChildItem "D:\Ai_Progs\Zluda\bench\decode_bpw\logs\$Tag`_*.log" | Sort-Object Name
$rows = @()
foreach ($f in $logs) {
    $txt = Get-Content $f.FullName -Raw
    $line = ($txt -split "`n" | Where-Object { $_ -match '\|\s*tg128\s*\|' } | Select-Object -Last 1)
    if (-not $line) { Write-Host "no tg128 in $($f.Name)"; continue }
    # t/s is the last "a ± b" on the row
    $m = [regex]::Match($line, '([0-9]+\.[0-9]+)\s*[^0-9\s]\s*([0-9]+\.[0-9]+)\s*\|\s*$')
    if (-not $m.Success) { $m = [regex]::Match($line, '([0-9]+\.[0-9]+)\s*\|\s*$') }
    if ($m.Success) {
        $tg = [double]$m.Groups[1].Value
        $sd = if ($m.Groups.Count -gt 2 -and $m.Groups[2].Value) { [double]$m.Groups[2].Value } else { 0 }
    } else { Write-Host "parse fail: $line"; continue }
    $name = $f.BaseName -replace "^$Tag`_", ''
    $rows += [pscustomobject]@{ Run = $name; Type = ($name -replace '_r\d+$',''); TokS = $tg; SD = $sd }
}
$rows | Format-Table -AutoSize
# group stats
$rows | Group-Object Type | ForEach-Object {
    $v = $_.Group.TokS | Sort-Object
    $med = if ($v.Count % 2) { $v[[int]($v.Count/2)] } else { ($v[$v.Count/2 - 1] + $v[$v.Count/2]) / 2 }
    [pscustomobject]@{ Type = $_.Name; N = $v.Count; Min = $v[0]; Median = [math]::Round($med,2); Max = $v[-1] }
} | Sort-Object Median -Descending | Format-Table -AutoSize
