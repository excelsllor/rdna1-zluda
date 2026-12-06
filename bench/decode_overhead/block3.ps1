# Block 3 (lock held): non-matvec op prices, fused-kernel headroom, and the
# llama-bench matrix (fa, context length, graphs, nkvo, KV quant, ub).
param([int]$MaxWaitMin = 25, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
New-Item -ItemType Directory -Force "$dir\logs" | Out-Null
$Log = "$dir\logs\block3.log"
$MODEL = 'F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
$RUNHIP = 'D:\Ai_Progs\Zluda\run-hip.cmd'
function L($msg) { $line = ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg); Write-Host $line; Add-Content -Path $Log -Value $line }
function TakeLock() {
    $deadline = (Get-Date).AddMinutes($MaxWaitMin)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-Path $LockPath)) {
            "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii
            L "lock taken by $Owner"; return $true
        }
        $line = (Get-Content $LockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
        $p = $line -split '\s+'; $fresh = $false
        if ($p.Count -ge 3) { try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay)
                if (((Get-Date) - $t).TotalMinutes -lt [int]$p[2]) { $fresh = $true } } catch {} }
        if (-not $fresh) { L "stale lock ($line) -> overwrite"; "$Owner $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $LockPath -Encoding ascii; return $true }
        L "lock busy ($line), wait 25 s"; Start-Sleep -Seconds 25
    }
    return $false
}
function ReleaseLock() {
    if (Test-Path $LockPath) {
        $line = (Get-Content $LockPath | Select-Object -First 1)
        if ($line -match "^$Owner ") { Remove-Item $LockPath -Force; L "lock released" } else { L "not mine, leaving: $line" }
    }
}
function RunBench([string[]]$BenchArgs, [string]$tag, [hashtable]$ExtraEnv = @{}) {
    $out = "$dir\logs\$tag.out"; $err = "$dir\logs\$tag.err"
    $saved = @{}
    foreach ($k in $ExtraEnv.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process'); [Environment]::SetEnvironmentVariable($k, $ExtraEnv[$k], 'Process') }
    $cpuMax = 0.0
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath 'cmd.exe' -ArgumentList (@('/c', $RUNHIP) + $BenchArgs) -PassThru -NoNewWindow `
        -RedirectStandardOutput $out -RedirectStandardError $err
    while (-not $p.HasExited) {
        foreach ($q in @(Get-Process -Name llama-bench -ErrorAction SilentlyContinue)) {
            try { if ($q.TotalProcessorTime.TotalSeconds -gt $cpuMax) { $cpuMax = $q.TotalProcessorTime.TotalSeconds } } catch {}
        }
        Start-Sleep -Milliseconds 70
    }
    $sw.Stop()
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
    $tg = (Get-Content $out -ErrorAction SilentlyContinue | Select-String -Pattern '^\|.*\|\s*(tg|pp)\d+' | Select-Object -Last 1)
    $line = ("{0,-24} wall={1,5:N1}s cpu={2,5:N2}s  {3}" -f $tag, $sw.Elapsed.TotalSeconds, $cpuMax, ($tg -replace '\s+', ' '))
    L $line
    return @{ cpu = $cpuMax; wall = $sw.Elapsed.TotalSeconds }
}

if (-not (TakeLock)) { L "gave up"; exit 3 }
try {
    # ---- 1. non-matvec ops (the overhead) ----
    foreach ($m in @(@('small', '8', '64'), @('full', '8', '32'), @('fused', '8', '32'), @('perop', '8', '64'), @('single', '8', '64'))) {
        $tag = "opbench_$($m[0])"
        L "=== opbench $($m -join ' ') ==="
        & $RUNHIP "$dir\opbench.exe" $m[0] $m[1] $m[2] 2>&1 | Set-Content "$dir\logs\$tag.txt"
        Get-Content "$dir\logs\$tag.txt" | Where-Object { $_ -match 'RESULT|graph:|node|t\(|fused:' } | ForEach-Object { L $_ }
    }

    # ---- 2. llama-bench matrix, all in one window ----
    $base = @('llama-bench.exe', '-m', $MODEL, '-ngl', '99')
    L "----- llama-bench matrix -----"
    $b0 = RunBench ($base + @('-fa', '0', '-c', '128', '-p', '0', '-n', '128', '-r', '2')) 'fa0_c128_n128'
    $b8 = RunBench ($base + @('-fa', '0', '-c', '128', '-p', '0', '-n', '8', '-r', '1')) 'fa0_c128_n8'
    RunBench ($base + @('-fa', '1', '-c', '128', '-p', '0', '-n', '128', '-r', '2')) 'fa1_c128_n128'
    RunBench ($base + @('-fa', '0', '-c', '2048', '-p', '0', '-n', '128', '-r', '2')) 'fa0_c2048_n128'
    RunBench ($base + @('-fa', '1', '-c', '2048', '-p', '0', '-n', '128', '-r', '2')) 'fa1_c2048_n128'
    RunBench ($base + @('-fa', '0', '-c', '8192', '-p', '0', '-n', '128', '-r', '2')) 'fa0_c8192_n128'
    RunBench ($base + @('-fa', '0', '-c', '128', '-p', '0', '-n', '128', '-r', '2')) 'fa0_c128_graphs_off' @{ 'GGML_CUDA_DISABLE_GRAPHS' = '1' }
    RunBench ($base + @('-fa', '0', '-c', '128', '-p', '0', '-n', '128', '-r', '1')) 'fa0_c128_nkvo' @{ 'GGML_CUDA_DISABLE_GRAPHS' = '' }
    RunBench ($base + @('-fa', '0', '-c', '4096', '-p', '0', '-n', '128', '-r', '1', '-ctk', 'q8_0', '-ctv', 'q8_0')) 'fa0_c4096_kvq8'
    RunBench ($base + @('-fa', '0', '-c', '128', '-p', '0', '-n', '128', '-r', '1', '-ub', '1')) 'fa0_c128_ub1'

    # ---- 3. utilisation during a long decode ----
    L "=== utilisation: -n 1024 -fa 0 ==="
    py -3.11 "$dir\mon.py" "$RUNHIP" llama-bench.exe -m $MODEL -ngl 99 -fa 0 -c 128 -p 0 -n 1024 -r 1 2>&1 |
        Set-Content "$dir\logs\util_n1024.txt"
    Get-Content "$dir\logs\util_n1024.txt" | Where-Object { $_ -match 'ours|foreign|allgpu|cpu |fraction|tg' } | ForEach-Object { L $_ }
    L "=== utilisation: opbench chain (pure mat-vec, 64 reps x 127 nodes) ==="
    py -3.11 "$dir\mon.py" "$RUNHIP" "$dir\opbench.exe" chain 200 200 2>&1 |
        Set-Content "$dir\logs\util_opbench_chain.txt"
    Get-Content "$dir\logs\util_opbench_chain.txt" | Where-Object { $_ -match 'ours|foreign|allgpu|cpu |fraction|RESULT' } | ForEach-Object { L $_ }
} finally { ReleaseLock }
