# lint_all.ps1 -- ptx_lint before/after over the FA and MMQ translation units.
# Builds each TU to PTX with the exact build-cuda flags (ptx_of_tu.cmd needs cl.exe,
# so the VS environment is imported first), then runs
#   * ptx_lint_before.exe  (built 15:09 today, pre-change parser)
#   * ptx_lint_after.exe   (built from the patched parser)
# and records the summary line + the first offending statement for each.
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda'
$out = Join-Path $root 'bench\zluda_fix\ptx'
$logs = Join-Path $root 'bench\zluda_fix\lint'
New-Item -ItemType Directory -Force $out, $logs | Out-Null
Copy-Item (Join-Path $root 'target\release\examples\ptx_lint.exe') (Join-Path $root 'bench\zluda_fix\ptx_lint_after.exe') -Force

# import the MSVC environment (nvcc shells out to cl.exe)
$vc = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
& cmd /c "call `"$vc`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($matches[1])" -Value $matches[2] }
}

$tus = @(
    'template-instances\fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu',
    'template-instances\fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_1.cu',
    'template-instances\mmq-instance-q6_k.cu',
    'template-instances\mmq-instance-q2_k.cu',
    'template-instances\mmq-instance-q3_k.cu',
    'template-instances\mmq-instance-iq2_xs.cu'
)
$summary = @()
foreach ($tu in $tus) {
    $name = [IO.Path]::GetFileNameWithoutExtension($tu)
    $ptx = Join-Path $out "$name.ptx"
    if (-not (Test-Path $ptx)) {
        & cmd /c "`"$root\bench\zluda_gaps\ptx_of_tu.cmd`" `"$tu`" `"$ptx`"" 2>&1 | Out-Host
    }
    if (-not (Test-Path $ptx)) { $summary += "== $name : NVCC FAILED"; continue }
    $summary += ("== {0} ({1} MB)" -f $name, [math]::Round((Get-Item $ptx).Length / 1MB, 1))
    foreach ($which in @('before', 'after')) {
        $exe = Join-Path $root "bench\zluda_fix\ptx_lint_$which.exe"
        $log = Join-Path $logs "$name.$which.txt"
        & cmd /c "`"$exe`" `"$ptx`" > `"$log`" 2>&1"
        $lines = Get-Content $log
        $sum = ($lines | Where-Object { $_ -match '^ptx_lint:' } | Select-Object -Last 1)
        $summary += ("   {0}: {1}" -f $which, $sum)
        $why = @($lines | Where-Object { $_ -match 'Unrecognized statement' } | Select-Object -First 1)
        if ($why.Count) { $summary += ("      why: {0}" -f $why[0].Trim()) }
    }
}
$summary | Tee-Object -FilePath (Join-Path $root 'bench\zluda_fix\lint_summary.txt')
