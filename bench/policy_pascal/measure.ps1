# policy_pascal -- re-measure the RDNA1 per-type MMQ policy on the SHIPPED pascal_older binary.
#
# One "window" = one GPU-lock lease (<= 12 min, per .rocmlibs/GPU_PROTOCOL.md). Inside it are
# quiet_gate.py A/B series: base = GGML_CUDA_MMQ_TYPE_OVERRIDE=<T>=mmq, cand = <T>=cublas.
# The lock is released between leases and re-taken after a 60 s pause, so other agents are
# not starved. Every lease's owner/stamp/ttl is written to run/windows.log.
param(
    [string]$BinDir    = "D:\Ai_Progs\llama.cpp\build-scratch\bin",
    [string]$ModelDir  = "F:\models_llm\tmp_q",
    [string]$OutDir    = "D:\Ai_Progs\Zluda\bench\policy_pascal",
    [string]$Owner     = "policy-pascal",
    [int]$TtlMin       = 12,
    [string]$OnlyWindow = "",        # "", "cross", "k35", "k68"
    [switch]$GatesOnly
)

$ErrorActionPreference = "Continue"
$RunDir = Join-Path $OutDir "run"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$winlog = Join-Path $RunDir "windows.log"
$gate   = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$bench  = Join-Path $BinDir "llama-bench.exe"
$lockPath = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"

$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BinDir;" + $env:Path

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

function Invoke-Gate([string]$tag, [string]$type, [string]$prompts) {
    $model = Join-Path $ModelDir "gemma-2b-pure-$type.gguf"
    if (-not (Test-Path $model)) { Log "MISSING $model"; return 99 }
    $rep = Join-Path $OutDir "rep_${tag}_$type.json"
    $out = Join-Path $RunDir "gate_${tag}_$type.out"
    $err = Join-Path $RunDir "gate_${tag}_$type.err"

    $argList = @(
        "-3.11", "`"$gate`"",
        "--rounds", "2", "--pairs", "2",
        "--gpu-max", "85", "--cpu-max", "95",
        "--wait-timeout", "600",
        "--progress", "off",
        "--report", "`"$rep`"",
        "--base-env", "`"GGML_CUDA_MMQ_TYPE_OVERRIDE=$type=mmq`"",
        "--cand-env", "`"GGML_CUDA_MMQ_TYPE_OVERRIDE=$type=cublas`"",
        "--", "`"$bench`"", "-m", "`"$model`"",
        "-ngl", "99", "-fa", "0", "-p", $prompts, "-n", "0", "-r", "2"
    )
    Log "GATE $tag $type start  prompts=$prompts"
    $p = Start-Process -FilePath "py" -ArgumentList $argList -Wait -PassThru -NoNewWindow `
         -RedirectStandardOutput $out -RedirectStandardError $err
    $rc = $p.ExitCode
    Log "GATE $tag $type done rc=$rc"
    if (Test-Path $out) { Get-Content $out | ForEach-Object { Log "  out| $_" } }
    if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
        Get-Content $err | Select-Object -Last 10 | ForEach-Object { Log "  err| $_" }
    }
    return $rc
}

function Start-Lease([string]$name, [scriptblock]$body) {
    Log "=== WINDOW $name BEGIN $(Get-Date -Format o) ==="
    $cond = Wait-QuietMachine
    Log "WINDOW $name pre-lock condition: $cond"
    if ($cond -like "TIMEOUT*") { Log "WINDOW $name ABORTED: machine not quiet"; return }
    $stamp = Acquire-Lock
    if ($null -eq $stamp) { Log "WINDOW $name ABORTED: no lock"; return }
    $leaseStart = Get-Date
    try {
        & $body
    } finally {
        $leaseMin = [math]::Round(((Get-Date) - $leaseStart).TotalMinutes, 2)
        Log "WINDOW $name lease length = $leaseMin min (ttl $TtlMin)"
        Release-Lock
        $endCond = Wait-QuietMachine 60
        Log "WINDOW $name post condition: $endCond   === WINDOW $name END $(Get-Date -Format o) ==="
    }
}

if ($GatesOnly) {
    Start-Lease "gates" {
        $tbo = Join-Path $BinDir "test-backend-ops.exe"
        $out = Join-Path $RunDir "tbo_mulmat.out"
        $err = Join-Path $RunDir "tbo_mulmat.err"
        Log "GATE tbo MUL_MAT start"
        $p = Start-Process -FilePath $tbo -ArgumentList @("test", "-o", "MUL_MAT") -Wait -PassThru `
             -NoNewWindow -WorkingDirectory $BinDir -RedirectStandardOutput $out -RedirectStandardError $err
        Log "GATE tbo MUL_MAT rc=$($p.ExitCode)"
        Get-Content $out | Select-Object -Last 6 | ForEach-Object { Log "  tbo| $_" }
        if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
            Get-Content $err | Select-Object -Last 6 | ForEach-Object { Log "  tboerr| $_" }
        }

        $accOut = Join-Path $RunDir "accept.out"
        $accErr = Join-Path $RunDir "accept.err"
        Log "GATE run_accept start"
        $p2 = Start-Process -FilePath "py" -ArgumentList @("-3.11", "D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py") `
              -Wait -PassThru -NoNewWindow -RedirectStandardOutput $accOut -RedirectStandardError $accErr
        Log "GATE run_accept rc=$($p2.ExitCode)"
        Get-Content $accOut | Select-Object -Last 8 | ForEach-Object { Log "  acc| $_" }
        if ((Test-Path $accErr) -and (Get-Item $accErr).Length -gt 0) {
            Get-Content $accErr | Select-Object -Last 8 | ForEach-Object { Log "  acerr| $_" }
        }
    }
    Log "=== ALL DONE $(Get-Date -Format o) ==="
    exit 0
}

# ---- window 1: Q2_K crossover (also the build-config sanity anchor) -------------------
if ($OnlyWindow -eq "" -or $OnlyWindow -eq "cross") {
    Start-Lease "q2k-cross" {
        Invoke-Gate "cross" "Q2_K" "32,40,48,56,64,128" | Out-Null
    }
    Log "pause 60 s between leases"; Start-Sleep -Seconds 60
}

# ---- window 2: Q3_K + Q5_K -----------------------------------------------------------
if ($OnlyWindow -eq "" -or $OnlyWindow -eq "k35") {
    Start-Lease "k35" {
        Invoke-Gate "pascal" "Q3_K" "128,512,2048" | Out-Null
        Invoke-Gate "pascal" "Q5_K" "128,512,2048" | Out-Null
    }
    Log "pause 60 s between leases"; Start-Sleep -Seconds 60
}

# ---- window 3: Q6_K + Q8_0 -----------------------------------------------------------
if ($OnlyWindow -eq "" -or $OnlyWindow -eq "k68") {
    Start-Lease "k68" {
        Invoke-Gate "pascal" "Q6_K" "128,512,2048" | Out-Null
        Invoke-Gate "pascal" "Q8_0" "128,512,2048" | Out-Null
    }
}

Log "=== ALL WINDOWS DONE $(Get-Date -Format o) ==="
