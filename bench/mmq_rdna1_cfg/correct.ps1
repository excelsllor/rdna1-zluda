# correct.ps1 -- correctness gate for one MMQ config family:
#   test-backend-ops test -o MUL_MAT   (must be 2724/2724)
#   bench\q4kt_accept\run_accept.py    (110/110, CPU only)
#   & .\correct.ps1 -Family gcn
param([Parameter(Mandatory=$true)][string]$Family)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
$bin  = "$root\bin\$Family"
if (-not (Test-Path "$bin\test-backend-ops.exe")) { throw "no test-backend-ops.exe in $bin" }
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$env:PATH"
$log = "$root\results\correct_$Family.log"
New-Item -ItemType Directory -Force -Path "$root\results" | Out-Null
$t0 = Get-Date
& "$bin\test-backend-ops.exe" test -o MUL_MAT *> $log
$rc = $LASTEXITCODE
$summary = Select-String -Path $log -Pattern "tests passed|FAIL|test failed" | Select-Object -Last 4 | ForEach-Object { $_.Line.Trim() }
"[$Family] test-backend-ops rc=$rc  ($([math]::Round(((Get-Date)-$t0).TotalSeconds,0)) s)"
$summary | ForEach-Object { "  $_" }
$acc = & py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py 2>&1 | Select-String -Pattern "result: " | ForEach-Object { $_.Line.Trim() }
"  run_accept: $acc"
