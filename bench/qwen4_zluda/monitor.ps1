# qwen4_zluda\monitor.ps1 -- sample a running llama-bench (and the ZLUDA dump dir)
# so a hang can be told apart from a long translation.  A translation pass burns
# CPU on >= 1 core continuously and grows the dump directory; a TDR / hang shows
# 0 CPU growth for several samples (GPU_PROTOCOL.md: 2 s TdrDelay on this box,
# so a single kernel longer than that kills the process).
#
# Usage: monitor.ps1 [-IntervalSec 20] [-Out <csv>] [-Dump <dir>] [-ProcName llama-bench]
param(
    [int]$IntervalSec = 20,
    [string]$Out = 'D:\Ai_Progs\Zluda\bench\qwen4_zluda\probe\monitor.csv',
    [string]$Dump,
    [string]$ProcName = 'llama-bench'
)
"time,cpu_s,cpu_delta_s,ws_mb,threads,dumps,gpu_mem_mb,wait_state" | Set-Content -Path $Out
$prev = $null
$waitUntil = (Get-Date).AddMinutes(15)
$seen = $false
while ($true) {
    $p = Get-Process -Name $ProcName -ErrorAction SilentlyContinue | Sort-Object StartTime -Descending | Select-Object -First 1
    if (-not $p) {
        if ($seen -or (Get-Date) -gt $waitUntil) {
            Add-Content -Path $Out -Value ("{0},,,,0,0,0,no-process" -f (Get-Date -Format 'HH:mm:ss'))
            break
        }
        Start-Sleep -Seconds $IntervalSec
        continue
    }
    $seen = $true
    $cpu = $p.TotalProcessorTime.TotalSeconds
    if ($null -eq $prev) { $prev = $cpu }
    $delta = [math]::Round($cpu - $prev, 1)
    $prev = $cpu
    $dumps = 0
    if ($Dump -and (Test-Path $Dump)) { $dumps = (Get-ChildItem $Dump -ErrorAction SilentlyContinue).Count }
    $gpu = 0
    try {
        $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -SampleInterval 1 -MaxSamples 1 -ErrorAction Stop).CounterSamples |
             Where-Object { $_.InstanceName -match 'phys_0$' } | Select-Object -First 1
        if ($s) { $gpu = [math]::Round($s.CookedValue / 1MB) }
    } catch { }
    $waiting = @()
    try { $waiting = @($p.Threads | Where-Object { $_.ThreadState -eq 'Wait' }) } catch { }
    $waits = ($waiting | Group-Object WaitReason | Sort-Object Count -Descending | Select-Object -First 2 | ForEach-Object { "$($_.Name):$($_.Count)" }) -join ';'
    $line = "{0},{1:n1},{2:n1},{3:n0},{4},{5},{6},{7}" -f (Get-Date -Format 'HH:mm:ss'), $cpu, $delta, ($p.WorkingSet64 / 1MB), $p.Threads.Count, $dumps, $gpu, $waits
    Add-Content -Path $Out -Value $line
    Start-Sleep -Seconds $IntervalSec
}
