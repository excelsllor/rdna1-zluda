# One-shot: hsaco -> ISA dump -> extract loop -> llvm-mca report.
# Example:
#   .\run_mca.ps1 -Hsaco D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco `
#                 -Start 3ABC -End 3B50 -Name gemv_m1_f16_r8
param(
    [Parameter(Mandatory=$true)][string]$Hsaco,
    [Parameter(Mandatory=$true)][string]$Start,
    [Parameter(Mandatory=$true)][string]$End,
    [string]$Name = 'loop',
    [string]$Cpu  = 'gfx1010',
    [int]$Iterations = 100
)
$ErrorActionPreference = 'Stop'
$Dir = 'D:\Ai_Progs\Zluda\bench\mca_study'
$Objdump = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin\llvm-objdump.exe'
$Mca     = Join-Path $Dir 'bin\llvm-mca.exe'
$Utf8    = New-Object Text.UTF8Encoding($false)

if (-not (Test-Path $Mca)) { throw "llvm-mca not built; run .\build_mca.ps1 first" }

# 1. ISA dump. NOTE: the flag is --mcpu (double dash); "-mcpu" is parsed as -m -c -p -u.
$dump = Join-Path $Dir "out\$Name.disasm.txt"
$o = & $Objdump -d --mcpu=$Cpu $Hsaco 2>&1 | Out-String
[IO.File]::WriteAllText($dump, $o, $Utf8)
if ($o -notmatch 'Disassembly of section') { throw "objdump produced no disassembly: $o" }

# 2. Cut the loop body (address range, comments stripped).
$s = Join-Path $Dir "out\$Name.s"
& (Join-Path $Dir 'extract_loop.ps1') -Dump $dump -Start $Start -End $End -Out $s | Out-Null

# 3. Run llvm-mca.
$report = Join-Path $Dir "out\$Name.mca.txt"
$mcaArgs = @('-mtriple=amdgcn', "-mcpu=$Cpu", "-iterations=$Iterations",
             '-instruction-info', '-resource-pressure', $s)
$o = & $Mca @mcaArgs 2>&1 | Out-String
[IO.File]::WriteAllText($report, $o, $Utf8)

Write-Output "ISA   : $dump"
Write-Output "loop  : $s"
Write-Output "report: $report"
Write-Output ''
$o -split "`n" | Select-Object -First 10 | ForEach-Object { $_ }
$o -split "`n" | Select-String -Pattern 'HWVALU|HWVMEM|HWSALU' | ForEach-Object { $_.Line }
