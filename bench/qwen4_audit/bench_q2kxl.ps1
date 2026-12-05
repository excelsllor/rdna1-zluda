# bench_q2kxl.ps1 -- Qwen4-35B-A3B UD-Q2_K_XL: verify, load once, measure on HIP.
# Q2_K_XL = 25.78 GiB total, fits in 31.9 GB RAM (unlike Q4_K_M at 32.76 GiB which was disk-bound).
#
# Why --no-mmap and why the model is copied to an SSD first:
#   D:\models_llm is on a 1 TB HDD (ST1000DM003). A page-cache warm pass is useless here:
#   the model is 25.78 GiB, total RAM is 31.9 GB and other work holds ~14 GB, so the OS
#   evicts pages as fast as we read them (measured: free RAM flat at ~18 GiB during a
#   13-minute read, i.e. nothing accumulated). With mmap every rep then re-faults from the
#   HDD at ~30-45 MB/s, which is exactly the "cold cache 20x penalty" seen on Q4_K_M.
#   So: copy the shards to F: (ADATA SU650 SSD, 477 GB), then load with --no-mmap into
#   anonymous memory once and benchmark from RAM.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File bench\qwen4_audit\bench_q2kxl.ps1 [-SkipHash] [-Runs 2] [-Dir <path>]

param(
    [switch]$SkipHash,
    [int]$Runs = 2,
    [string]$Dir = ''
)
$ErrorActionPreference = 'Continue'
$dir = if ($Dir) { $Dir } elseif (Test-Path 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf') { 'F:\models_llm\Qwen4-35B-A3B' } else { 'D:\models_llm\Qwen4-35B-A3B' }
$files = @(
    @{ n = 'Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'; size = [int64]16161538144; sha = '3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a' },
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

# ---- 3. one sequential read to measure real disk throughput (not a cache warm-up) ----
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
Say ("read {0:N2} GiB in {1:N1} s = {2:N2} GB/s  (disk throughput, not a warm-up)" -f ($total / 1GB), $sw.Elapsed.TotalSeconds, (($total / 1GB) / $sw.Elapsed.TotalSeconds))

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
# -lm none : load the whole 25.78 GiB into anonymous memory once (this llama-bench has no
#            --no-mmap; load-mode replaces it). With mmap the page cache cannot hold the
#            model here, so every rep would re-fault from disk and measure the disk.
# -ncmoe 30: keep 30 of 40 MoE layers' experts on the CPU. VRAM is 8176 MiB and the model is
#            25.78 GiB, so -ngl 99 alone cannot fit; experts in RAM, attention/dense on GPU.
# RAM guard: the run needs ~18 GiB resident, so wait for the two background HIP builds to
#           release memory instead of letting the model swap.
$need = 18.0
for ($w = 0; $w -lt 40; $w++) {
    $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
    if ($free -ge $need) { break }
    Say ("  waiting for RAM: free {0:N1} GiB < {1:N1} GiB" -f $free, $need)
    Start-Sleep 30
}
$os = Get-CimInstance Win32_OperatingSystem
Say ("RAM at start: free {0:N1} GiB of {1:N1} GiB" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))
$bargs = @('-m', $m1, '-ngl', '99', '-ncmoe', '30', '-lm', 'none', '-fa', '0', '-p', '512', '-n', '128')
# -r 1 first pass warms kernel caches/allocator, then -r $Runs measured.
& $bin @bargs -r 1 2>&1 | Tee-Object -FilePath $out | Out-Null
& $bin @bargs -r $Runs 2>&1 | Tee-Object -FilePath $out -Append | Select-String 'pp512|tg128|error|failed' | ForEach-Object { $_.Line.Trim() }
Say 'DONE'
