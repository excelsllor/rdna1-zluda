# Block 4 (lock held): fixed op prices (V^T layout) + llama-bench matrix with
# the flags this llama-bench actually has (-d for depth; there is no -c).
param([int]$MaxWaitMin = 25, [string]$Owner = 'decode-overhead')
$ErrorActionPreference = 'Continue'
$LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$dir = 'D:\Ai_Progs\Zluda\bench\decode_overhead'
New-Item -ItemType Directory -Force "$dir\logs" | Out-Null
$Log = "$dir\logs\block4.log"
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
function RunBench([string[]]$BenchArgs, [string]$tag, [hashtable]$ExtraEnv = $null) {
    $out = "$dir\logs\$tag.out"; $err = "$dir\logs\$tag.err"
    $saved = @{}
    if ($ExtraEnv) {
        foreach ($k in $ExtraEnv.Keys) {
            $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
            [Environment]::SetEnvironmentVariable($k, $ExtraEnv[$k], 'Process')
        }
    }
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
    if ($ExtraEnv) { foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') } }
    $row = Get-Content $out -ErrorAction SilentlyContinue | Select-String -Pattern '\|\s*(tg|pp)\d+' | Select-Object -Last 1
    $errline = Get-Content $err -ErrorAction SilentlyContinue | Select-String -Pattern 'error|unsupported|failed' | Select-Object -First 1
    $txt = if ($row) { ($row.Line -replace '\s+', ' ').Trim() } else { "NO ROW" }
    L ("{0,-22} wall={1,5:N1}s cpu={2,5:N2}s  {3} {4}" -f $tag, $sw.Elapsed.TotalSeconds, $cpuMax, $txt, $errline)
    return @{ cpu = $cpuMax; wall = $sw.Elapsed.TotalSeconds }
}

if (-not (TakeLock)) { L "gave up"; exit 3 }
try {
    foreach ($m in @(@('small', '8', '64'), @('full', '8', '32'), @('perop', '8', '64'), @('chain', '8', '64'), @('single', '8', '64'))) {
        $tag = "opbench_$($m[0])"
        L "=== opbench $($m -join ' ') ==="
        & $RUNHIP "$dir\opbench.exe" $m[0] $m[1] $m[2] 2>&1 | Set-Content "$dir\logs\$tag.txt"
        Get-Content "$dir\logs\$tag.txt" | Where-Object { $_ -match 'RESULT|graph:|t\(|ASSERT|fused:' } | ForEach-Object { L $_ }
    }

    $base = @('llama-bench.exe', '-m', $MODEL, '-ngl', '99')
    L "----- llama-bench matrix -----"
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '2')) 'B_fa0_d0'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '8', '-r', '1')) 'B_fa0_d0_n8'
    RunBench ($base + @('-fa', '1', '-p', '0', '-n', '128', '-r', '2')) 'C_fa1_d0'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '2', '-d', '2048')) 'D_fa0_d2048'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '2', '-d', '4096')) 'E_fa0_d4096'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '2', '-d', '8192')) 'F_fa0_d8192'
    RunBench ($base + @('-fa', '1', '-p', '0', '-n', '128', '-r', '2', '-d', '4096')) 'G_fa1_d4096'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '2')) 'H_fa0_d0_graphsoff' @{ 'GGML_CUDA_DISABLE_GRAPHS' = '1' }
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '1', '-nkvo', '1')) 'I_fa0_nkvo'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '1', '-d', '4096', '-ctk', 'q8_0', '-ctv', 'q8_0')) 'J_fa0_d4096_kvq8'
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '128', '-r', '1', '-ub', '1')) 'K_fa0_ub1'

    L "=== utilisation: decode -n 1024 -fa 0 (sampler runs alongside, no pipes) ==="
    $smp = Start-Process -FilePath 'py' -ArgumentList '-3.11', "$dir\sample_gpu.py", '14' -PassThru -NoNewWindow `
        -RedirectStandardOutput "$dir\logs\util_n1024.txt" -RedirectStandardError "$dir\logs\util_n1024.err"
    RunBench ($base + @('-fa', '0', '-p', '0', '-n', '1024', '-r', '1')) 'L_fa0_n1024'
    $smp.WaitForExit(20000) | Out-Null
    Get-Content "$dir\logs\util_n1024.txt" -ErrorAction SilentlyContinue | ForEach-Object { L $_ }
} finally { ReleaseLock }
