# iq_policy / measure -- one IQ quant type per GPU-lock lease, with a lease watchdog.
#
# Adapted from bench/policy_pascal/measure2.ps1 (same lease discipline, same quiet gate,
# same reporting shape).  Difference: prompts default to the full sweep so one lease gives
# the whole curve; -r 1 halves the run length (the CI comes from 4 paired runs anyway).
#
# Actions run in this order when requested: -Imatrix, -Control, -GatesOnly, then -Types.
param(
    [string]$BinDir   = "D:\Ai_Progs\llama.cpp\build-scratch\bin",
    [string]$ModelDir = "F:\models_llm\tmp_iq",
    [string]$OutDir   = "D:\Ai_Progs\Zluda\bench\iq_policy",
    [string]$Owner    = "iq-policy",
    [int]$TtlMin      = 12,
    [string[]]$Types  = @(),
    [string]$Tag      = "tuned",
    [string]$Prompts  = "96,128,192,256,384,512,2048",
    [string]$Reps     = "1",
    [string]$CandOverride = "cublas",   # "cublas" = force hipBLAS, "" = let the shipped table decide
    [string]$TensileLib = "F:\rocm\tensile-tuned",
    [switch]$FallbackLib,
    [switch]$GatesOnly,
    [switch]$NoPause,
    [double]$BudgetMin = 7.0,
    [switch]$Imatrix,
    [switch]$Control,
    [string]$ControlType = "iq3_s",
    [string]$ImatrixSrc = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf",
    [string]$ImatrixCorpus = "D:\Ai_Progs\Zluda\bench\dequant_fast\ppl_corpus.txt",
    [string]$ImatrixOut = "F:\models_llm\tmp_iq\gemma-2b.imatrix.gguf",
    [int]$ImatrixChunks = 24
)

$ErrorActionPreference = "Continue"
$RunDir = Join-Path $OutDir "run"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$winlog = Join-Path $RunDir "windows.log"
$gate   = "D:\Ai_Progs\Zluda\bench\quiet_gate.py"
$bench  = Join-Path $BinDir "llama-bench.exe"
$lockPath = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"

$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$BinDir;" + $env:Path
Remove-Item Env:\GGML_CUDA_MMQ_TYPE_OVERRIDE -ErrorAction SilentlyContinue
Remove-Item Env:\GGML_CUDA_MMQ_PREC -ErrorAction SilentlyContinue
Remove-Item Env:\GGML_CUDA_MMDEBUG -ErrorAction SilentlyContinue
            Remove-Item Env:\GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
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

    $tn = $type.ToLower()
    # cand: empty override string => the variable is set but blank => getenv() returns "" =>
    # ggml_cuda_mmq_type_override() returns -1 => the shipped table decides the route.
    $candEnv = if ($CandOverride) { "GGML_CUDA_MMQ_TYPE_OVERRIDE=$tn=$CandOverride" } else { "GGML_CUDA_MMQ_TYPE_OVERRIDE=" }
    $argList = @(
        "-3.11", "`"$gate`"",
        "--rounds", "2", "--pairs", "2",
        "--gpu-max", "85", "--cpu-max", "95",
        "--wait-timeout", "300", "--max-attempts", "2",
        "--progress", "off",
        "--report", "`"$rep`"",
        "--base-env", "`"GGML_CUDA_MMQ_TYPE_OVERRIDE=$tn=mmq`"",
        "--cand-env", "`"$candEnv`"",
        "--", "`"$bench`"", "-m", "`"$model`"",
        "-ngl", "99", "-fa", "0", "-p", $Prompts, "-n", "0", "-r", $Reps
    )
    Log "GATE $tag $type start  prompts=$Prompts r=$Reps  $libDesc"
    $p = Start-Process -FilePath "py" -ArgumentList $argList -PassThru -NoNewWindow `
         -RedirectStandardOutput $out -RedirectStandardError $err
    $deadline = (Get-Date).AddMinutes(9)
    while (-not $p.HasExited) {
        if ((Get-Date) -gt $deadline) {
            Log "GATE $tag $type WATCHDOG KILL after 9 min"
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

if ($Imatrix) {
    Start-Lease "imatrix" {
        $im = Join-Path $BinDir "llama-imatrix.exe"
        $out = Join-Path $RunDir "imatrix.out"
        $err = Join-Path $RunDir "imatrix.err"
        Log "IMATRIX start src=$ImatrixSrc corpus=$ImatrixCorpus chunks=$ImatrixChunks out=$ImatrixOut"
        $imArgs = @("-m", "`"$ImatrixSrc`"", "-f", "`"$ImatrixCorpus`"", "-o", "`"$ImatrixOut`"",
                    "--chunks", "$ImatrixChunks", "--no-ppl", "-ngl", "99", "-c", "512", "-b", "512", "-fa", "off")
        $p = Start-Process -FilePath $im -ArgumentList $imArgs -PassThru -NoNewWindow `
             -RedirectStandardOutput $out -RedirectStandardError $err
        $deadline = (Get-Date).AddMinutes(8)
        while (-not $p.HasExited) {
            if ((Get-Date) -gt $deadline) { Log "IMATRIX WATCHDOG KILL"; cmd /c "taskkill /PID $($p.Id) /T /F" | Out-Null; break }
            Start-Sleep -Milliseconds 500
        }
        Log "IMATRIX rc=$($p.ExitCode)"
        if (Test-Path $out) { Get-Content $out | Select-Object -Last 6 | ForEach-Object { Log "  imx| $_" } }
        if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
            Get-Content $err | Select-Object -Last 8 | ForEach-Object { Log "  imxerr| $_" }
        }
    }
}

if ($Control) {
    Start-Lease "control" {
        $model = Join-Path $ModelDir "gemma-2b-pure-$($ControlType.ToUpper()).gguf"
        if (-not (Test-Path $model)) { Log "CONTROL: MISSING $model" }
        foreach ($route in @("mmq", "cublas")) {
            $out = Join-Path $RunDir "control_${ControlType}_$route.out"
            $err = Join-Path $RunDir "control_${ControlType}_$route.err"
            $env:GGML_CUDA_MMQ_TYPE_OVERRIDE = "$ControlType=$route"
            $env:GGML_CUDA_MMDEBUG = "1"
            $env:GGML_CUDA_DISABLE_GRAPHS = "1"
            Log "CONTROL $ControlType route=$route  $libDesc"
            $p = Start-Process -FilePath $bench -ArgumentList @("-m", "`"$model`"", "-ngl", "99", "-fa", "0", "-p", "128", "-n", "0", "-r", "1") `
                 -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
            $p.WaitForExit() | Out-Null
            $dbg = @(Select-String -Path $out -Pattern 'MMDBG' -ErrorAction SilentlyContinue)
            $pp  = @(Select-String -Path $out -Pattern 'pp128' -ErrorAction SilentlyContinue)
            Log "  rc=$($p.ExitCode) mmdbg_lines=$($dbg.Count)  pp128_rows=$($pp.Count)"
            $pp | Select-Object -First 2 | ForEach-Object { Log "  pp| $($_.Line.Trim())" }
            $dbg | Select-Object -First 2 | ForEach-Object { Log "  dbg| $($_.Line.Trim())" }
            Remove-Item Env:\GGML_CUDA_MMQ_TYPE_OVERRIDE -ErrorAction SilentlyContinue
            Remove-Item Env:\GGML_CUDA_MMDEBUG -ErrorAction SilentlyContinue
            Remove-Item Env:\GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
        }
    }
}

if ($GatesOnly) {
    Start-Lease "gates" {
        $tbo = Join-Path $BinDir "test-backend-ops.exe"
        foreach ($world in @("tuned", "fallback")) {
            if ($world -eq "tuned") { $env:ROCBLAS_TENSILE_LIBPATH = $TensileLib }
            else { Remove-Item Env:\ROCBLAS_TENSILE_LIBPATH -ErrorAction SilentlyContinue }
            $out = Join-Path $RunDir "tbo_mulmat_$world.out"
            $err = Join-Path $RunDir "tbo_mulmat_$world.err"
            Log "GATE tbo MUL_MAT start world=$world  ROCBLAS_TENSILE_LIBPATH=$(if ($env:ROCBLAS_TENSILE_LIBPATH) { $env:ROCBLAS_TENSILE_LIBPATH } else { '<unset>' })"
            $p = Start-Process -FilePath $tbo -ArgumentList @("test", "-o", "MUL_MAT") -PassThru `
                 -NoNewWindow -WorkingDirectory $BinDir -RedirectStandardOutput $out -RedirectStandardError $err
            $deadline = (Get-Date).AddMinutes(9)
            while (-not $p.HasExited) {
                if ((Get-Date) -gt $deadline) { Log "GATE tbo WATCHDOG KILL"; cmd /c "taskkill /PID $($p.Id) /T /F" | Out-Null; break }
                Start-Sleep -Milliseconds 500
            }
            Log "GATE tbo MUL_MAT world=$world rc=$($p.ExitCode)"
            Get-Content $out | Select-Object -Last 3 | ForEach-Object { Log "  tbo[$world]| $_" }
            if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
                Get-Content $err | Select-Object -Last 6 | ForEach-Object { Log "  tboerr[$world]| $_" }
            }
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
}

$Types = @($Types | Where-Object { $_ })
if ($Types.Count -gt 0) {
    # One lease may carry several quick gates; the loop stops itself before the 12-min TTL.
    Start-Lease ("types-" + ($Types -join "+")) {
        foreach ($t in $Types) {
            $elapsed = ((Get-Date) - $leaseStart).TotalMinutes
            if ($elapsed -gt $BudgetMin) { Log "lease budget ($BudgetMin min) reached at $([math]::Round($elapsed,1)) min; remaining types go to the next lease"; break }
            Invoke-Gate $Tag $t | Out-Null
        }
    }
}

Log "=== ALL LEASES DONE $(Get-Date -Format o) ==="

