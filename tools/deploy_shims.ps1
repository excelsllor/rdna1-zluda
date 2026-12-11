<#
.SYNOPSIS
Refresh the versioned ZLUDA shim copies that zluda_redirect.dll resolves at
runtime (cublas64_11.dll, cublasLt64_11.dll, ...) from freshly built artifacts.

.DESCRIPTION
zluda_redirect intercepts LoadLibrary("cublas64_11.dll") and loads a file with
that exact name from ZLUDA's own directory (target\release). `cargo build` only
refreshes the unversioned artifacts (cublas.dll, cublaslt.dll, ...), so the
versioned copies silently stay stale and new code (e.g. the GEMV M=1 fast
path) never reaches torch/llama.cpp.

Run this script after `build-env.cmd cargo build --release`, or with -Check to
verify the deployed copies are up to date without copying anything.

Files held open by another process (python.exe, ComfyUI, a game) cannot be
overwritten: close those processes and rerun. The script reports each locked
file and exits with code 1 when any copy failed or was stale.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\deploy_shims.ps1
powershell -ExecutionPolicy Bypass -File tools\deploy_shims.ps1 -Check
#>
param(
    [switch]$Check,
    [string]$ReleaseDir = (Join-Path $PSScriptRoot '..\target\release')
)

$ErrorActionPreference = 'Stop'

# source artifact -> versioned names loaded by zluda_redirect (zluda_windows/src/lib.rs)
$map = [ordered]@{
    'cublas.dll'   = @('cublas64_11.dll', 'cublas64_12.dll', 'cublas64_13.dll')
    'cublaslt.dll' = @('cublasLt64_11.dll', 'cublasLt64_12.dll', 'cublasLt64_13.dll')
    'cudnn.dll'    = @('cudnn64_8.dll', 'cudnn64_9.dll')
    'cufft.dll'    = @('cufft64_10.dll', 'cufft64_11.dll', 'cufft64_12.dll')
    'cusparse.dll' = @('cusparse64_10.dll', 'cusparse64_11.dll', 'cusparse64_12.dll')
    'cusolver.dll' = @('cusolver64_11.dll')
}

if (-not (Test-Path $ReleaseDir)) {
    Write-Error "release directory not found: $ReleaseDir"
    exit 1
}

$failed = @()
$stale = @()
$copied = @()

foreach ($source in $map.Keys) {
    $sourcePath = Join-Path $ReleaseDir $source
    if (-not (Test-Path $sourcePath)) {
        Write-Host ("[skip] {0}: not built" -f $source) -ForegroundColor DarkGray
        continue
    }
    $sourceInfo = Get-Item $sourcePath
    foreach ($alias in $map[$source]) {
        $aliasPath = Join-Path $ReleaseDir $alias
        $aliasExists = Test-Path $aliasPath
        $isStale = $true
        if ($aliasExists) {
            $aliasInfo = Get-Item $aliasPath
            $isStale = ($aliasInfo.Length -ne $sourceInfo.Length) -or
                       ($aliasInfo.LastWriteTimeUtc -lt $sourceInfo.LastWriteTimeUtc)
        }
        if (-not $isStale) {
            Write-Host ("[ok]   {0}" -f $alias) -ForegroundColor Green
            continue
        }
        if ($Check) {
            $stale += $alias
            Write-Host ("[stale] {0} (needs refresh from {1})" -f $alias, $source) -ForegroundColor Yellow
            continue
        }
        try {
            Copy-Item -LiteralPath $sourcePath -Destination $aliasPath -Force
            $after = Get-Item $aliasPath
            if ($after.Length -ne $sourceInfo.Length) {
                throw "size mismatch after copy"
            }
            $copied += $alias
            Write-Host ("[copy] {0} <- {1} ({2} bytes)" -f $alias, $source, $after.Length) -ForegroundColor Cyan
        } catch {
            $failed += $alias
            Write-Host ("[LOCKED] {0}: {1}" -f $alias, $_.Exception.Message) -ForegroundColor Red
        }
    }
}

Write-Host ""
if ($Check) {
    if ($stale.Count -gt 0) {
        Write-Host ("STALE: {0} file(s) need refresh; run tools\deploy_shims.ps1" -f $stale.Count) -ForegroundColor Yellow
        exit 1
    }
    Write-Host "DEPLOY CHECK OK: every versioned shim is up to date" -ForegroundColor Green
    exit 0
}

if ($failed.Count -gt 0) {
    Write-Host ("DEPLOY INCOMPLETE: {0} file(s) locked by another process: {1}" -f $failed.Count, ($failed -join ', ')) -ForegroundColor Red
    Write-Host "Close the processes that load those DLLs (e.g. python.exe, ComfyUI, llama.cpp) and rerun this script." -ForegroundColor Yellow
    exit 1
}
Write-Host ("DEPLOY OK: {0} file(s) refreshed, {1} already current" -f $copied.Count, ((($map.Values | ForEach-Object { @($_).Count }) | Measure-Object -Sum).Sum - $copied.Count)) -ForegroundColor Green
exit 0
