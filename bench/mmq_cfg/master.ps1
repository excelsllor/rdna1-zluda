# Master GPU block for mmq-cfg.  Runs everything that needs the GPU inside one lock window,
# in order: rebuild test-backend-ops (IQ4_XS case), dense per-type A/B, MoE MUL_MAT_ID A/B,
# nwarps A/B.  Releases the lock at the end even if a stage fails.
$ErrorActionPreference = "Continue"
$out  = "D:\Ai_Progs\Zluda\bench\mmq_cfg"
$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$env:Path = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + $env:Path
$master = "$out\master.log"
"=== master start $(Get-Date -Format o) ===" | Out-File $master -Encoding utf8

# --- lock --------------------------------------------------------------------
$owner = (Get-Content $lock -ErrorAction SilentlyContinue | Select-Object -First 1)
if ($owner -and $owner -notmatch '^mmq-cfg') {
    "LOCK NOT FREE: $owner" | Out-File $master -Append -Encoding utf8
    exit 9
}
"mmq-cfg $(Get-Date -Format o)" | Out-File $lock -Encoding utf8

# --- stage 0: rebuild test-backend-ops with the IQ4_XS MoE case -----------------
"--- stage0 rebuild $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8
$vcv   = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$ninja = "C:\Users\doman\AppData\Local\Programs\Python\Python311\Scripts\ninja.exe"
cmd /c ('call "' + $vcv + '" >nul && cd /d D:\Ai_Progs\llama.cpp && "' + $ninja + '" -C build-mmqcfg test-backend-ops >> "' + $out + '\stage0_build.log" 2>&1')
"stage0 rc=$LASTEXITCODE" | Out-File $master -Append -Encoding utf8
# refresh the reference copy used by the MoE stage and the nwarps A/B
Copy-Item "D:\Ai_Progs\llama.cpp\build-mmqcfg\bin\test-backend-ops.exe" "$out\bin-ref\" -Force

# --- stage 1: dense per-type paired A/B ---------------------------------------
"--- stage1 dense $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8
powershell -NoProfile -ExecutionPolicy Bypass -File "$out\run_dense_ab.ps1"
"stage1 done $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8

# --- stage 2: MoE MUL_MAT_ID A/B ---------------------------------------------
"--- stage2 moe $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8
powershell -NoProfile -ExecutionPolicy Bypass -File "$out\run_moe.ps1"
"stage2 done $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8

# --- stage 3: nwarps A/B for ncols_dst == 1 ----------------------------------
"--- stage3 nwarps $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8
powershell -NoProfile -ExecutionPolicy Bypass -File "$out\run_task2.ps1"
"stage3 done $(Get-Date -Format T)" | Out-File $master -Append -Encoding utf8

# --- release -----------------------------------------------------------------
Remove-Item $lock -Force -ErrorAction SilentlyContinue
"=== master end $(Get-Date -Format o) lock released ===" | Out-File $master -Append -Encoding utf8
