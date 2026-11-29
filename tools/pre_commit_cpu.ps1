# CPU pre-commit gate for the ZLUDA/RDNA1 repo (audit P1).
#
# Fast checks that need no GPU: patch validity, Python syntax, the new GPTQ/AWQ
# round-trip, auto install/uninstall round-trip, and JSON validity of the GPU
# gate baseline. Wired as .git/hooks/pre-commit by tools/install_pre_commit.ps1.
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo "venv\Scripts\python.exe"
$fail = @()

Write-Host "=== pre-commit: patch check ==="
& (Join-Path $repo "tools\check_patch.ps1") 2>&1 | Select-Object -Last 2 | ForEach-Object { Write-Host "  $_" }
if ($LASTEXITCODE -ne 0) { $fail += "check_patch.ps1" }

Write-Host "=== pre-commit: py_compile ==="
$dirs = @("zluda_ops", "bench", "tools") | ForEach-Object { Join-Path $repo $_ }
$files = foreach ($d in $dirs) {
    Get-ChildItem $d -Filter *.py -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch '\\(results|__pycache__)\\' } | Select-Object -ExpandProperty FullName
}
if ($files) {
    & $py -m py_compile @files 2>&1 | Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
    if ($LASTEXITCODE -ne 0) { $fail += "py_compile" }
}

Write-Host "=== pre-commit: zluda_ops CPU selftests ==="
$selftest = @'
import json, sys
sys.path.insert(0, r".%REPO%")
ok = True
try:
    from zluda_ops import quant as q
    r = q.gptq_selftest()
    print("gptq_selftest:", r)
    ok = ok and r["gptq_err"] < 1e-3 and r["awq_err"] < 1e-3
except Exception as exc:
    print("gptq_selftest FAIL:", type(exc).__name__, exc)
    ok = False
try:
    from zluda_ops.quant_loader import loader_selftest
    r2 = loader_selftest()
    print("loader_selftest:", r2)
    ok = ok and r2["gptq_err"] < 1e-3 and r2["awq_err"] < 1e-3
except Exception as exc:
    print("loader_selftest FAIL:", type(exc).__name__, exc)
    ok = False
try:
    import zluda_ops.auto as a
    i1 = a.installed()
    u = a.uninstall()
    i2 = a.installed()
    i3 = a.install()
    print("auto roundtrip:", i1, u, i2, i3)
    ok = ok and i1 and u and (not i2) and i3
except Exception as exc:
    print("auto roundtrip FAIL:", type(exc).__name__, exc)
    ok = False
sys.exit(0 if ok else 1)
'@
$selftest = $selftest.Replace("%REPO%", $repo.Replace("\", "\\"))
$sf = Join-Path $env:TEMP "precommit_selftest.py"
[System.IO.File]::WriteAllText($sf, $selftest, (New-Object System.Text.UTF8Encoding($false)))
& $py $sf 2>&1 | ForEach-Object { Write-Host "  $_" }
if ($LASTEXITCODE -ne 0) { $fail += "zluda_ops selftests" }

Write-Host "=== pre-commit: gate baseline JSON ==="
$baseline = Join-Path $repo "bench\results\gate_baseline.json"
if (Test-Path $baseline) {
    & $py -c "import json,sys;d=json.load(open(r'$baseline'));assert d.get('metrics'),'empty metrics';print('baseline metrics:',len(d['metrics']))" 2>&1 |
        ForEach-Object { Write-Host "  $_" }
    if ($LASTEXITCODE -ne 0) { $fail += "gate_baseline.json" }
} else {
    Write-Host "  (no baseline yet - skipped)"
}

Write-Host ""
if ($fail.Count -eq 0) {
    Write-Host "PRE-COMMIT: PASS"
    exit 0
}
Write-Host ("PRE-COMMIT: FAIL -> " + ($fail -join ", "))
exit 1
