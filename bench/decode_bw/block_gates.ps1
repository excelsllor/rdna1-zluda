# Block 3: regression gates (needs the GPU lock).
. "$PSScriptRoot\lock.ps1"
$ok = Take-Lock 'decode-bw' 12
if (-not $ok) { Write-Host "no lock"; exit 3 }
try {
    Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
    $env:GGML_Q4KT_T1 = '1'
    Write-Host "=== test-backend-ops -o MUL_MAT ==="
    & 'D:\Ai_Progs\llama.cpp\build-decode\bin\test-backend-ops.exe' test -o MUL_MAT 2>&1 | Select-Object -Last 6
    Write-Host "=== run_accept.py ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py 2>&1 | Select-Object -Last 8
} finally {
    Release-Lock
}
