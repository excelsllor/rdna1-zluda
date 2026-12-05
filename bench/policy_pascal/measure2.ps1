# policy_pascal / measure2 -- one quant type per GPU-lock lease, with a hard lease watchdog.
#
# Why: the first attempt ran Q6_K+Q8_0 in one 12-min lease; another agent started a build
# (ninja/cmake) mid-window, the quiet gate rejected 12/16 runs, retried, and the lease ran past
# its TTL. This version: one type per lease, --max-attempts 2, and the gate process is killed at
# 8.5 min so the lock is always released before the 12-min TTL expires.
param(
    [string]$BinDir   = "D:\Ai_Progs\llama.cpp\build-scratch\bin",
    [string]$ModelDir = "F:\models_llm\tmp_q",
    [string]$OutDir   = "D:\Ai_Progs\Zluda\bench\policy_pascal",
    [string]$Owner    = "policy-pascal",
    [int]$TtlMin      = 12,
    [string[]]$Types  = @("Q6_K", "Q8_0"),
    [string]$Tag      = "clean",
    [string]$Prompts  = "128,512,2048",
    [string]$TensileLib = "F:\rocblas_tuned\library",   # tuned gfx1010 Tensile set (SSD copy)
    [switch]$FallbackLib,                               # empty = do not set ROCBLAS_TENSILE_LIBPATH
    [switch]$GatesOnly
)

$ErrorActionPreference = "Continue"
$RunDir = Join-Path $OutDir "run"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$winlog = Join-Path $RunDir "windows2.log"
$gate   = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$bench  = Join-Path $BinDir "llama-bench.exe"
$lockPath = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"

$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BinDir;" + $env:Path
Remove-Item Env:\GGML_CUDA_MMQ_TYPE_OVERRIDE -ErrorAction SilentlyContinue
Remove-Item Env:\GGML_CUDA_MMQ_PREC -ErrorAction SilentlyContinue
if ($FallbackLib) {
    Remove-Item Env:\ROCBLAS_TENSILE_LIBPATH -ErrorAction SilentlyContinue
    $libDesc = "ROCBLAS_TENSILE_LIBPATH = <unset: stock/fallback library>"
} else {
    $env:ROCBLAS_TENSILE_LIBPATH = $TensileLib
    $libDesc = "ROCBLAS_TENSILE_LIBPATH = $($env:ROCBLAS_TENSILE_LIBPATH)"
}

function Log([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    $line | Tee-Object -FilePath $winlog -Append
}

function Read-Lock {
    if (-not (Test-Path $lockPath)) { return $null }
    $line = (Get-Content $lockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
    if (-not $line) { return $null }
    $parts = $line.Trim() -split '\s+'
    if ($parts.Count -lt 3) { return [pscustomobject]@{ raw=$line; owner=$parts[0]; age_s=99999.0; ttl=12 } }
    $stamp = [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null)
    $age = ((Get-Date) - $stamp).TotalSeconds
    if ($age -lt 0) { $age += 86400 }
    return [pscustomobject]@{ raw=$line.Trim(); owner=$parts[0]; age_s=$age; ttl=[int]$parts[2] }
}

function Acquire-Lock([int]$TimeoutSec = 1800) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($true) {
        $cur = Read-Lock
        if ($null -eq $cur) {
            $stamp = Get-Date -Format 'HH:mm:ss'
            "$Owner $stamp $TtlMin" | Set-Content $lockPath
            $check = Read-Lock
            if ($check -and $check.owner -eq $Owner) {
                Log "LOCK ACQUIRED (was free) owner=$Owner stamp=$stamp ttl=$TtlMin min"
                return $stamp
            }
            Log "LOCK RACE: retrying"
        } elseif ($cur.owner -eq $Owner) {
            Log "LOCK KEPT (already ours) raw=[$($cur.raw)]"
            return ($cur.raw -split '\s+')[1]
        } elseif ($cur.age_s -gt ($cur.ttl * 60)) {
            Log "LOCK STALE foreign age=$([math]::Round($cur.age_s,0))s ttl=$($cur.ttl)min raw=[$($cur.raw)] -> overwriting"
            $stamp = Get-Date -Format 'HH:mm:ss'
            "$Owner $stamp $TtlMin" | Set-Content $lockPath
            Log "LOCK ACQUIRED (stale overwrite) owner=$Owner stamp=$stamp"
            return $stamp
        } else {
            Log "LOCK WAITING foreign raw=[$($cur.raw)] age=$([math]::Round($cur.age_s,0))s"
        }
        if ($sw.Elapsed.TotalSeconds -gt $TimeoutSec) { Log "LOCK GAVE UP"; return $null }
        Start-Sleep -Seconds 10
    }
}

function Release-Lock {
    $cur = Read-Lock
    if ($null -ne $cur -and $cur.owner -eq $Owner) {
        Remove-Item $lockPath -Force
        Log "LOCK RELEASED owner=$Owner"
    } elseif ($null -eq $cur) {
        Log "LOCK RELEASE: was already gone"
    } else {
        Log "LOCK RELEASE SKIPPED: foreign owner=[$($cur.raw)]"
    }
}

function Get-CpuPct {
    try { return [double](Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction Stop).CounterSamples[0].CookedValue }
    catch { return -1.0 }
}

function Compilers-Running {
    return @(Get-Process -Name clang, clang++, hipcc, ninja, cmake, lld-link -ErrorAction SilentlyContinue)
}

function Wait-QuietMachine([int]$TimeoutSec = 900) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $cpu = -1.0
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        $procs = Compilers-Running
        $cpu = Get-CpuPct
        if ($procs.Count -eq 0 -and $cpu -ge 0 -and $cpu -lt 20) {
            return "cpu=$([math]::Round($cpu,1))% compilers=none waited=$([math]::Round($sw.Elapsed.TotalSeconds,0))s"
        }
        Start-Sleep -Seconds 5
    }
    return "TIMEOUT cpu=$([math]::Round($cpu,1))% compilers=$(($procs).Count) FAILED"
}

function Invoke-Gate([string]$tag, [string]$type) {
    $model = Join-Path $ModelDir "gemma-2b-pure-$type.gguf"
    if (-not (Test-Path $model)) { Log "MISSING $model"; return 99 }
    $rep = Join-Path $OutDir "rep_${tag}_$type.json"
    $out = Join-Path $RunDir "gate_${tag}_$type.out"
    $err = Join-Path $RunDir "gate_${tag}_$type.err"

    $argList = @(
        "-3.11", "`"$gate`"",
        "--rounds", "2", "--pairs", "2",
        "--gpu-max", "85", "--cpu-max", "95",
        "--wait-timeout", "300", "--max-attempts", "2",
        "--progress", "off",
        "--report", "`"$rep`"",
        "--base-env", "`"GGML_CUDA_MMQ_TYPE_OVERRIDE=$type=mmq`"",
        "--cand-env", "`"GGML_CUDA_MMQ_TYPE_OVERRIDE=$type=cublas`"",
        "--", "`"$bench`"", "-m", "`"$model`"",
        "-ngl", "99", "-fa", "0", "-p", $Prompts, "-n", "0", "-r", "2"
    )
    Log "GATE $tag $type start  prompts=$Prompts  $libDesc"
    $p = Start-Process -FilePath "py" -ArgumentList $argList -PassThru -NoNewWindow `
         -RedirectStandardOutput $out -RedirectStandardError $err
    $deadline = (Get-Date).AddMinutes(8.5)
    while (-not $p.HasExited) {
        if ((Get-Date) -gt $deadline) {
            Log "GATE $tag $type WATCHDOG KILL after 8.5 min (unknown PIDs below)"
            cmd /c "taskkill /PID $($p.Id) /T /F" | Out-Null
            Start-Sleep -Seconds 3
            break
        }
        Start-Sleep -Milliseconds 500
    }
    $rc = if ($p.HasExited) { $p.ExitCode } else { -999 }
    Log "GATE $tag $type done rc=$rc"
    if (Test-Path $out) { Get-Content $out | ForEach-Object { Log "  out| $_" } }
    if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
        Get-Content $err | Select-Object -Last 8 | ForEach-Object { Log "  err| $_" }
    }
    return $rc
}

function Start-Lease([string]$name, [scriptblock]$body) {
    Log "=== LEASE $name BEGIN $(Get-Date -Format o) ==="
    $cond = Wait-QuietMachine
    Log "LEASE $name pre-lock condition: $cond"
    if ($cond -like "TIMEOUT*") { Log "LEASE $name ABORTED: machine not quiet"; return }
    $stamp = Acquire-Lock
    if ($null -eq $stamp) { Log "LEASE $name ABORTED: no lock"; return }
    $leaseStart = Get-Date
    try { & $body }
    finally {
        $leaseMin = [math]::Round(((Get-Date) - $leaseStart).TotalMinutes, 2)
        Log "LEASE $name length = $leaseMin min (ttl $TtlMin)"
        Release-Lock
        $endCond = Wait-QuietMachine 30
        Log "LEASE $name post condition: $endCond === LEASE $name END $(Get-Date -Format o) ==="
    }
}

if ($GatesOnly) {
    Start-Lease "gates" {
        $tbo = Join-Path $BinDir "test-backend-ops.exe"
        $out = Join-Path $RunDir "tbo_mulmat.out"
        $err = Join-Path $RunDir "tbo_mulmat.err"
        Log "GATE tbo MUL_MAT start"
        $p = Start-Process -FilePath $tbo -ArgumentList @("test", "-o", "MUL_MAT") -PassThru `
             -NoNewWindow -WorkingDirectory $BinDir -RedirectStandardOutput $out -RedirectStandardError $err
        $deadline = (Get-Date).AddMinutes(11)
        while (-not $p.HasExited) {
            if ((Get-Date) -gt $deadline) { Log "GATE tbo WATCHDOG KILL"; cmd /c "taskkill /PID $($p.Id) /T /F" | Out-Null; break }
            Start-Sleep -Milliseconds 500
        }
        Log "GATE tbo MUL_MAT rc=$($p.ExitCode)"
        Get-Content $out | Select-Object -Last 4 | ForEach-Object { Log "  tbo| $_" }
        if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
            Get-Content $err | Select-Object -Last 8 | ForEach-Object { Log "  tboerr| $_" }
        }

        $accOut = Join-Path $RunDir "accept.out"
        $accErr = Join-Path $RunDir "accept.err"
        Log "GATE run_accept start"
        $p2 = Start-Process -FilePath "py" -ArgumentList @("-3.11", "D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py") `
              -Wait -PassThru -NoNewWindow -RedirectStandardOutput $accOut -RedirectStandardError $accErr
        Log "GATE run_accept rc=$($p2.ExitCode)"
        Get-Content $accOut | Select-Object -Last 10 | ForEach-Object { Log "  acc| $_" }
        if ((Test-Path $accErr) -and (Get-Item $accErr).Length -gt 0) {
            Get-Content $accErr | Select-Object -Last 8 | ForEach-Object { Log "  acerr| $_" }
        }
    }
    Log "=== GATES DONE $(Get-Date -Format o) ==="
    exit 0
}

$first = $true
foreach ($t in $Types) {
    if (-not $first) { Log "pause 60 s between leases"; Start-Sleep -Seconds 60 }
    $first = $false
    $tt = $t
    Start-Lease "type-$tt" { Invoke-Gate $Tag $tt | Out-Null }
}

Log "=== ALL LEASES DONE $(Get-Date -Format o) ==="
