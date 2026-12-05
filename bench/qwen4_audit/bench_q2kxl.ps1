# bench_q2kxl.ps1 -- Qwen4-35B-A3B UD-Q2_K_XL: verify, warm page cache, measure on HIP.
# Q2_K_XL = 25.78 GiB total, fits in 31.9 GB RAM (unlike Q4_K_M at 32.76 GiB which was disk-bound).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File bench\qwen4_audit\bench_q2kxl.ps1 [-SkipHash] [-Runs 2]

param(
    [switch]$SkipHash,
    [int]$Runs = 2
)
$ErrorActionPreference = 'Continue'
$dir = 'D:\models_llm\Qwen4-35B-A3B'
$files = @(
    @{ n = 'Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'; size = [int64]16157624951; sha = '3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a' },
    @{ n = 'Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'; size = [int64]11520258240; sha = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' }
)
$log = Join-Path $PSScriptRoot 'logs'
if (-not (Test-Path $log)) { New-Item -ItemType Directory -Path $log | Out-Null }

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m) }

# ---- 1. presence + size ----
$ok = $true
foreach ($f in $files) {
    $p = Join-Path $dir $f.n
    if (-not (Test-Path $p)) { Say ("MISSING {0}" -f $f.n); $ok = $false; continue }
    $len = (Get-Item $p).Length
    if ($len -ne $f.size) { Say ("SIZE MISMATCH {0}: {1:N0} != {2:N0}" -f $f.n, $len, $f.size); $ok = $false }
    else { Say ("size ok  {0}  {1:N2} GiB" -f $f.n, ($len / 1GB)) }
}
if (-not $ok) { Say 'ABORT: shards incomplete'; exit 2 }

# ---- 2. hashes ----
if (-not $SkipHash) {
    foreach ($f in $files) {
        $p = Join-Path $dir $f.n
        Say ("hashing {0} ..." -f $f.n)
        $got = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
        if ($got -ne $f.sha) { Say ("HASH MISMATCH {0}`n  got {1}`n  exp {2}" -f $f.n, $got, $f.sha); exit 3 }
        Say ("  sha256 ok: {0}" -f $got.Substring(0, 16))
    }
}

# ---- 3. warm page cache (25.78 GiB sequential read) ----
$total = 0
$sw = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($f in $files) {
    $p = Join-Path $dir $f.n
    $fs = [System.IO.File]::OpenRead($p)
    try {
        $buf = New-Object byte[] (16 * 1MB)
        while (($n = $fs.Read($buf, 0, $buf.Length)) -gt 0) { $total += $n }
    } finally { $fs.Dispose() }
}
$sw.Stop()
Say ("warmed {0:N2} GiB in {1:N1} s = {2:N2} GB/s" -f ($total / 1GB), $sw.Elapsed.TotalSeconds, (($total / 1GB) / $sw.Elapsed.TotalSeconds))

# ---- 4. RAM headroom ----
$os = Get-CimInstance Win32_OperatingSystem
Say ("RAM: free {0:N1} GiB of {1:N1} GiB" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))

# ---- 5. bench ----
$bin = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe'
if (-not (Test-Path $bin)) { Say "ABORT: $bin missing"; exit 4 }
$env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $env:PATH
$m1 = Join-Path $dir $files[0].n

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$out = Join-Path $log ("q2kxl-hip-{0}.txt" -f $stamp)
Say ("bench -> {0}" -f $out)
# -r 1 first pass warms kernel caches/allocator, then -r $Runs measured
& $bin -m $m1 -ngl 99 -fa 0 -p 512 -n 128 -r 1 2>&1 | Tee-Object -FilePath $out | Out-Null
& $bin -m $m1 -ngl 99 -fa 0 -p 512 -n 128 -r $Runs 2>&1 | Tee-Object -FilePath $out -Append | Select-String 'pp512|tg128' | ForEach-Object { $_.Line.Trim() }
Say 'DONE'
