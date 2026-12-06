# Block 1 (lock held): mat-vec-only price of one token, per-shape prices,
# end-to-end baseline with CPU accounting, GPU utilisation, graph split inventory.
param([int]$MaxWaitMin = 15, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
New-Item -ItemType Directory -Force "$dir\logs" | Out-Null
$Log = "$dir\logs\block1.log"
$MODEL = 'F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
$RUNHIP = 'D:\Ai_Progs\Zluda\run-hip.cmd'

function L($msg) {
    $line = ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg)
    Write-Host $line; Add-Content -Path $Log -Value $line
}

function TakeLock() {
    $deadline = (Get-Date).AddMinutes($MaxWaitMin)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Path $LockPath)) {
            "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii
            L "lock taken by $Owner"
            return $true
        }
        $line = (Get-Content $LockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
        $p = $line -split '\s+'
        $fresh = $false
        if ($p.Count -ge 3) {
            try {
                $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null)
                $t = (Get-Date).Date.Add($t.TimeOfDay)
                $age = ((Get-Date) - $t).TotalMinutes
                if ($age -lt [int]$p[2]) { $fresh = $true }
            } catch { $fresh = $false }
        }
        if (-not $fresh) {
            L "stale lock ($line) -> overwrite"
            "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii
            return $true
        }
        L "lock busy ($line), wait 20 s"
        Start-Sleep -Seconds 20
    }
    return $false
}

function ReleaseLock() {
    if (Test-Path $LockPath) {
        $line = (Get-Content $LockPath | Select-Object -First 1)
        if ($line -match "^$Owner ") { Remove-Item $LockPath -Force; L "lock released" }
        else { L "not mine, leaving: $line" }
    }
}

# run llama-bench (through run-hip.cmd, so PATH + tuned Tensile are right) and
# report its output plus the peak TotalProcessorTime of the child process
function RunBench([string[]]$BenchArgs, [string]$tag) {
    $out = "$dir\logs\$tag.out"
    $err = "$dir\logs\$tag.err"
    $cpuMax = 0.0
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $RUNHIP -ArgumentList $BenchArgs -PassThru -NoNewWindow `
        -RedirectStandardOutput $out -RedirectStandardError $err
    while (-not $p.HasExited) {
        foreach ($q in @(Get-Process -Name llama-bench -ErrorAction SilentlyContinue)) {
            try { if ($q.TotalProcessorTime.TotalSeconds -gt $cpuMax) { $cpuMax = $q.TotalProcessorTime.TotalSeconds } } catch {}
        }
        Start-Sleep -Milliseconds 80
    }
    $sw.Stop()
    L ("$tag : wall {0:N1}s cpu_peak {1:N2}s" -f $sw.Elapsed.TotalSeconds, $cpuMax)
    Add-Content -Path $Log -Value (Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match 'tg|pp|t/s|error' })
    return @{ cpu = $cpuMax; wall = $sw.Elapsed.TotalSeconds; out = $out }
}

if (-not (TakeLock)) { L "gave up on the lock"; exit 3 }
try {
    # --- 1. the mat-vec part of one token, in isolation, on the real kernels ---
    L "=== opbench chain 20 ==="
    & $RUNHIP "$dir\opbench.exe" chain 20 2>&1 | Tee-Object -FilePath "$dir\logs\opbench_chain.txt" | ForEach-Object { L $_ }

    # --- 2. per-shape prices + the fixed cost per kernel ---
    L "=== opbench single 20 ==="
    & $RUNHIP "$dir\opbench.exe" single 20 2>&1 | Set-Content "$dir\logs\opbench_single.txt"
    L "opbench single done"

    # --- 3. end-to-end baseline (fa 0, as in decode_bw) with CPU accounting ---
    L "=== llama-bench baseline -fa 0 -n 128 -r 3 ==="
    $b = RunBench @('llama-bench.exe', '-m', $MODEL, '-ngl', '99', '-fa', '0', '-p', '0', '-n', '128', '-r', '3'), 'base_n128'
    L "=== llama-bench CPU-reference -n 8 -r 1 ==="
    $c8 = RunBench @('llama-bench.exe', '-m', $MODEL, '-ngl', '99', '-fa', '0', '-p', '0', '-n', '8', '-r', '1'), 'base_n8'
    L "=== llama-bench util -n 512 -r 1 ==="
    L "=== utilisation sampled run ==="
    py -3.11 "$dir\mon.py" "$RUNHIP" llama-bench.exe -m $MODEL -ngl 99 -fa 0 -p 0 -n 512 -r 1 2>&1 |
        Set-Content "$dir\logs\util_n512.txt"
    Get-Content "$dir\logs\util_n512.txt" | ForEach-Object { L $_ }
    $c512 = (Get-Content "$dir\logs\util_n512.txt" | Select-String -Pattern 'TotalProcessorTime')
    L "cpu n512 detail: $c512"

    # --- 4. graph inventory: node count + backend splits per decode token ---
    L "=== GGML_SCHED_DEBUG=1 -n 3 ==="
    $env:GGML_SCHED_DEBUG = '1'
    & $RUNHIP llama-bench.exe -m $MODEL -ngl 99 -fa 0 -p 0 -n 3 -r 1 2>&1 |
        Set-Content "$dir\logs\sched_debug.txt"
    $env:GGML_SCHED_DEBUG = $null
    $sd = Get-Content "$dir\logs\sched_debug.txt"
    L ("sched_debug lines: {0}" -f $sd.Count)
    $sd | Select-Object -First 40 | ForEach-Object { L $_ }
} finally { ReleaseLock }
