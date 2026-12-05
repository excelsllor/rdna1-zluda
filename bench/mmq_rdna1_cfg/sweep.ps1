# sweep.ps1 -- build every MMQ config family (header switch, no reconfigure) and snapshot each
# family's bin\ into bench\mmq_rdna1_cfg\bin\<family>.
#   & .\sweep.ps1                                   # all five non-default families, then restore default
#   & .\sweep.ps1 -Families gcn,ampere               # subset
# The header is regenerated from a fixed template for every family, so exactly one family can be
# active at a time (that is the whole point of the exercise).
param(
    [string[]]$Families = @('pascal_older', 'pascal_dp4a', 'gcn', 'ampere', 'rdna3'),
    [int]$Jobs = 10
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
$hdr  = 'D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmq-rdna1-cfg.h'
$macros = [ordered]@{
    'pascal_older' = 'GGML_HIP_MMQ_RDNA1_CFG_PASCAL_OLDER'
    'pascal_dp4a'  = 'GGML_HIP_MMQ_RDNA1_CFG_PASCAL_DP4A'
    'gcn'          = 'GGML_HIP_MMQ_RDNA1_CFG_GCN'
    'ampere'       = 'GGML_HIP_MMQ_RDNA1_CFG_AMPERE'
    'rdna3'        = 'GGML_HIP_MMQ_RDNA1_CFG_RDNA3'
}
$head = @'
// RDNA1 (gfx1010) MMQ config family -- header override.
//
// The family is normally selected with -DGGML_HIP_MMQ_RDNA1_CFG=<family> (see
// ggml/src/ggml-hip/CMakeLists.txt, default "rdna2" = the behaviour before the switch existed).
// That option is the supported build-time switch. This header is the cheap equivalent used for the
// measurement sweep: ggml/cmake/common.cmake rewrites ggml-cuda-fa-quants.h (which every HIP
// translation unit force-includes) on every configure, so reconfiguring costs a full backend
// rebuild, while editing this header recompiles only the 23 translation units that include
// mmq.cuh.
//
// Uncomment at most one line. If none is uncommented the CMake option applies.
#pragma once
'@

function Write-Header([string]$macro) {
    $lines = @($head)
    foreach ($m in $macros.Values) {
        if ($macro -eq $m) { $lines += "#define $m 1" } else { $lines += "// #define $m 1" }
    }
    Set-Content -Path $hdr -Value ($lines -join "`r`n") -Encoding ASCII
}

$results = @()
foreach ($fam in $Families) {
    if (-not $macros.Contains($fam)) { throw "unknown family $fam" }
    $target = $macros[$fam]
    Write-Header $target
    $active = (Select-String -Path $hdr -Pattern '^#define GGML_HIP_MMQ_RDNA1_CFG_').Line
    if (($active | Measure-Object).Count -ne 1) { throw "header select failed for ${fam}: '$active'" }
    Write-Host "=== $(Get-Date -Format HH:mm:ss) building family '$fam' ($active)"

    $log = Join-Path $root "build-$fam.log"
    & (Join-Path $root 'build.ps1') -Inc -Family $fam -Jobs $Jobs *> $log
    $rc = $LASTEXITCODE
    if ($rc -ne 0) {
        Write-Host "!!! build FAILED for $fam (rc=$rc)"
        (Select-String -Path $log -Pattern 'FAILED|error:|ninja: build stopped' | Select-Object -First 4 |
            ForEach-Object { Write-Host "    $(($_.Line -split 'D:/')[0])" })
        $results += "$fam BUILD_FAILED rc=$rc"
        continue
    }
    & (Join-Path $root 'snapshot.ps1') -Family $fam | ForEach-Object { Write-Host "    $_" }
    $results += "$fam ok"
}

# restore the all-commented default so the tree is back to "CMake option applies"
Write-Header ''
$active = (Select-String -Path $hdr -Pattern '^#define GGML_HIP_MMQ_RDNA1_CFG_')
Write-Host "=== header restored to default (active defines: $(($active | Measure-Object).Count))"
Write-Host "=== summary"; $results | ForEach-Object { Write-Host "  $_" }
