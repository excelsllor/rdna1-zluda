# wait_and_gate.ps1 -- wait for the GPU lock to be free/stale, take it, run the
# two gates that are still missing, release it.  One window, ~4 minutes.
#   powershell -File wait_and_gate.ps1 [-WaitSec 1800]
param([int]$WaitSec = 1800, [int]$WaitTimeout = 400)
$ErrorActionPreference = 'Continue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$deadline = (Get-Date).AddSeconds($WaitSec)
$got = $false
while ((Get-Date) -lt $deadline) {
    $p = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
    $free = $true
    if (Test-Path $p) {
        $f = (Get-Content $p -Raw).Trim() -split '\s+'
        $age = ((Get-Date) - [datetime]::ParseExact($f[1], 'HH:mm:ss', $null)).TotalMinutes
        $ttl = if ($f.Count -ge 3) { [int]$f[2] } else { 12 }
        if ($f[0] -ne 'mmq-tokstep' -and $age -le $ttl) { $free = $false }
    }
    if ($free) {
        powershell -NoProfile -ExecutionPolicy Bypass -File .\lock.ps1 -Action acquire -Ttl 12 -WaitSec 120 | Write-Host
        if ($LASTEXITCODE -eq 0) { $got = $true; break }
    }
    Start-Sleep -Seconds 30
}
if (-not $got) { Write-Host 'never got the lock'; exit 2 }

Write-Host "== lock held at $((Get-Date).ToString('HH:mm:ss'))"
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_gates.ps1 -Which pp512 -Steps 2 -WaitTimeout $WaitTimeout *> logs\run_gates_pp512c.log
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_gates.ps1 -Which pp128 -P 128 -Steps 2 -WaitTimeout $WaitTimeout *> logs\run_gates_pp128b.log
powershell -NoProfile -ExecutionPolicy Bypass -File .\lock.ps1 -Action release
Write-Host "== done $((Get-Date).ToString('HH:mm:ss'))"
Get-Content logs\run_gates_pp512c.log | Select-String -Pattern 'pp512:|tg128:' | ForEach-Object { "  $($_.Line)" }
Get-Content logs\run_gates_pp128b.log | Select-String -Pattern 'pp128:|tg128:' | ForEach-Object { "  $($_.Line)" }
