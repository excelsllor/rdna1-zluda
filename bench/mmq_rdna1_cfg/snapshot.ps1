# snapshot.ps1 -- copy build-rdnacfg\bin to bench\mmq_rdna1_cfg\bin\<Family> so that a
# benchmark can run a specific MMQ config family (the exe's own directory holds its DLLs).
param([Parameter(Mandatory=$true)][string]$Family)
$ErrorActionPreference = 'Stop'
$src = 'D:\Ai_Progs\llama.cpp\build-rdnacfg\bin'
$dst = "D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg\bin\$Family"
if (-not (Test-Path $src)) { throw "no $src" }
New-Item -ItemType Directory -Force -Path $dst | Out-Null
$r = robocopy $src $dst /MIR /NFL /NDL /NJH /NJS /NP /R:2 /W:1
if ($LASTEXITCODE -ge 8) { throw "robocopy failed: $LASTEXITCODE" }
"snapshot $Family -> $dst"
Get-Item "$dst\ggml-hip.dll" | Select-Object Name,Length,LastWriteTime
