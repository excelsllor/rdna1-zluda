# qwen4_zluda\run_both.ps1 -- one unattended GPU queue: tf32 numeric probe, then a
# verbose Qwen4 pp8 run with ZLUDA dumps and a CPU/VRAM monitor.
#
# Each stage takes the lock only when it is free, releases it at the end and never
# renews the line (GPU_PROTOCOL.md).  The monitor distinguishes a translation block
# (CPU pegged on ~1 core, dump dir growing) from a TDR / hang (no CPU, no GPU).
param(
    [int]$Ncmoe = 40,
    [int]$PP = 8,
    [int]$TG = 4,
    [string]$Tag = 'qwen4-zluda'
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$model = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$dump = Join-Path $root 'bench\qwen4_zluda\probe\dumps_qwen4'
$log = Join-Path $root 'bench\qwen4_zluda\probe\qwen4_pp8_ncmoe40_verbose.log'

Write-Host "=== stage 1: tf32 probe ==="
& (Join-Path $root 'bench\qwen4_zluda\run_probe.ps1') -Exe (Join-Path $root 'bench\qwen4_zluda\probe\probe_tf32.exe') -Tag qwen4-probe -Wait 60
$probe = $LASTEXITCODE

Start-Sleep -Seconds 60

Write-Host "=== stage 2: Qwen4 pp$PP tg$TG -ncmoe $Ncmoe -v ==="
$mon = Start-Job -ScriptBlock {
    param($root, $dump)
    & (Join-Path $root 'bench\qwen4_zluda\monitor.ps1') -IntervalSec 20 -Out (Join-Path $root 'bench\qwen4_zluda\probe\monitor.csv') -Dump $dump
} -ArgumentList $root, $dump
Start-Sleep -Seconds 2

& (Join-Path $root 'bench\qwen4_zluda\run_zluda.ps1') -Exe 'D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe' `
    -Args @('-m', $model, '-ngl', '99', '-ncmoe', "$Ncmoe", '-fa', '0', '-lm', 'mmap', '-p', "$PP", '-n', "$TG", '-r', '1', '-v') `
    -Tag $Tag -Wait 60 -Dump $dump -Log $log
$bench = $LASTEXITCODE

Start-Sleep -Seconds 5
Stop-Job $mon -ErrorAction SilentlyContinue
Remove-Job $mon -Force -ErrorAction SilentlyContinue

Write-Host "=== tail of $log ==="
if (Test-Path $log) { Get-Content $log | Select-Object -Last 40 }
Write-Host "=== monitor ==="
Get-Content (Join-Path $root 'bench\qwen4_zluda\probe\monitor.csv') -ErrorAction SilentlyContinue

Write-Host "=== recent Display/TDR events ==="
Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = (Get-Date).AddMinutes(-40) } -ErrorAction SilentlyContinue |
    Where-Object { $_.ProviderName -eq 'Display' } |
    Select-Object -First 6 TimeCreated, Id, @{n = 'msg'; e = { $_.Message.Substring(0, [Math]::Min(120, $_.Message.Length)) } } |
    Format-List

Write-Host "[run_both] probe_exit=$probe bench_exit=$bench"
