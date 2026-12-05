# probe_min.ps1 -- minimal GPU reproducers for the two ZLUDA blockers, no big models.
#
#  A) blocker 1: -fa 1 / FLASH_ATTN_EXT,  test-backend-ops -o FLASH_ATTN_EXT
#  B) blocker 2: MUL_MAT for the K-quants Qwen4 uses (q6_K first),
#                test-backend-ops -o MUL_MAT -p type_a=q6_K
#
# Uses the file lock from GPU_PROTOCOL.md: takes it when free or stale, writes
# "<owner> <HH:mm:ss> <ttl>" and deletes it afterwards.  Never deletes a fresh
# lock owned by somebody else.
param(
    [string]$Owner = 'zluda-gaps',
    [int]$TtlMin = 12,
    [int]$WaitMaxSec = 1800,
    [string[]]$Tests = @('fa', 'q6k', 'q4k')
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$lockPath = Join-Path $root '.rocmlibs\gpu.lock'
$logDir = Join-Path $root 'bench\zluda_gaps\probe'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Get-LockState {
    if (-not (Test-Path $lockPath)) { return $null }
    $line = (Get-Content $lockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
    if (-not $line) { return $null }
    $parts = $line -split '\s+'
    if ($parts.Count -lt 3) { return @{ raw = $line; stale = $true } }
    try { $t = [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null) } catch { return @{ raw = $line; stale = $true } }
    $t = [datetime]::Today.Add($t.TimeOfDay)
    $age = ((Get-Date) - $t).TotalMinutes
    @{ raw = $line; owner = $parts[0]; ageMin = $age; ttl = [int]$parts[2]; stale = ($age -gt [int]$parts[2]) }
}

$deadline = (Get-Date).AddSeconds($WaitMaxSec)
while ($true) {
    $st = Get-LockState
    if ($null -eq $st) { break }
    if ($st.stale) { Write-Host "[lock] taking over stale lock: $($st.raw)"; break }
    if ($st.owner -eq $Owner) { Write-Host "[lock] own lock present"; break }
    if ((Get-Date) -gt $deadline) { Write-Host "[lock] TIMEOUT waiting for: $($st.raw)"; exit 3 }
    Write-Host "[lock] busy with $($st.raw), waiting 30 s"
    Start-Sleep 30
}
"$Owner $(Get-Date -Format HH:mm:ss) $TtlMin" | Set-Content $lockPath -Encoding ascii
Write-Host "[lock] acquired: $(Get-Content $lockPath)"

$env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:HIP_VISIBLE_DEVICES = '0'
$env:PATH = "$root\target\release;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-cuda\bin;$env:PATH"
$bin = 'D:\Ai_Progs\llama.cpp\build-cuda\bin\test-backend-ops.exe'

try {
    foreach ($t in $Tests) {
        switch ($t) {
            'fa' {
                $out = Join-Path $logDir 'probe_fa.log'
                Write-Host "[run] FLASH_ATTN_EXT -> $out"
                & "$root\target\release\zluda.exe" -- $bin test -o FLASH_ATTN_EXT 2>&1 | Tee-Object -FilePath $out | Select-Object -Last 40
            }
            'q6k' {
                $out = Join-Path $logDir 'probe_mulmat_q6k.log'
                Write-Host "[run] MUL_MAT q6_K -> $out"
                & "$root\target\release\zluda.exe" -- $bin test -o MUL_MAT -p type_a=q6_K 2>&1 | Tee-Object -FilePath $out | Select-Object -Last 40
            }
            'q4k' {
                $out = Join-Path $logDir 'probe_mulmat_q4k.log'
                Write-Host "[run] MUL_MAT q4_K -> $out"
                & "$root\target\release\zluda.exe" -- $bin test -o MUL_MAT -p type_a=q4_K 2>&1 | Tee-Object -FilePath $out | Select-Object -Last 40
            }
            'matid' {
                $out = Join-Path $logDir 'probe_mulmatid.log'
                Write-Host "[run] MUL_MAT_ID -> $out"
                & "$root\target\release\zluda.exe" -- $bin test -o MUL_MAT_ID 2>&1 | Tee-Object -FilePath $out | Select-Object -Last 40
            }
        }
    }
} finally {
    Remove-Item $lockPath -Force -ErrorAction SilentlyContinue
    Write-Host "[lock] released"
}
