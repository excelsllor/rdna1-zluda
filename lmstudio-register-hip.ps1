# Register our HIP runtime pack in LM Studio's engine index by cloning the working Vulkan entry.
#
# Why: LM Studio builds %USERPROFILE%\.lmstudio\.internal\internal-engine-index.json by scanning
# extensions\backends, and it never enumerates our pack (the startup log only surveys the ZLUDA
# engine). The pack is byte-shaped like the Vulkan one, so rather than keep guessing at the
# scanner, this clones a known-good entry, points it at our directory, and empties envVars so the
# launched server inherits the normal environment (which is where the ROCm DLLs come from — LM
# Studio replaces PATH with the vendor package directory for its own Vulkan runtime).
#
# Reversible: the original file is copied to internal-engine-index.json.bak-hip first.
$ErrorActionPreference = 'Stop'
$idx = Join-Path $env:USERPROFILE '.lmstudio\.internal\internal-engine-index.json'
$pack = Join-Path $env:USERPROFILE '.lmstudio\extensions\backends\llama.cpp-win-x86_64-hip-avx2-2.86.0'
$name = 'llama.cpp-win-x86_64-hip-avx2'

if (-not (Test-Path $idx)) { throw "index not found: $idx" }
if (-not (Test-Path $pack)) { throw "pack not found: $pack" }

$backup = "$idx.bak-hip"
if (-not (Test-Path $backup)) { Copy-Item $idx $backup; "backup -> $backup" }

$raw = Get-Content $idx -Raw
$root = $raw | ConvertFrom-Json
$list = New-Object System.Collections.ArrayList
foreach ($e in $root.json) { [void]$list.Add($e) }

# drop any previous copy of ours so re-running is idempotent
for ($i = $list.Count - 1; $i -ge 0; $i--) {
    if ($list[$i].manifest.name -eq $name) { $list.RemoveAt($i) }
}

$tpl = $list | Where-Object { $_.manifest.name -eq 'llama.cpp-win-x86_64-vulkan-avx2' -and $_.manifest.version -eq '2.86.0' } | Select-Object -First 1
if (-not $tpl) { throw 'vulkan 2.86.0 template entry not found' }

$entry = $tpl | ConvertTo-Json -Depth 40 | ConvertFrom-Json   # deep clone

$entry.manifest.name = $name
$entry.dirPath = $pack
$entry.envVars = [pscustomobject]@{}
$entry.libPaths = [pscustomobject]@{ libLmStudioPath = ''; engineLibPath = '' }
$entry.displayData = @(
    ,@('en', [pscustomobject]@{
        langKey     = 'en'
        displayName = 'HIP llama.cpp gfx1010 (Windows)'
        description = 'Our native HIP build for the RX 5700 XT: Q4_K_T, the measured RDNA1 MMQ per-type policy, tuned Tensile. Listed through a Vulkan-shaped entry; the server that starts is llama-server.exe in this directory.'
        releaseNotes = @([pscustomobject]@{ version = '2.86.0'; releaseNotes = "- llama.cpp build 5a09582 (our RDNA1 branch), HIP backend`n- server compiled with MSVC (clang refuses one server TU)`n- needs D:\Ai_Progs\rocm-sdk\bin on PATH, which the user PATH already has`n" })
    })
)

[void]$list.Add($entry)
$root.json = @($list)
$root | ConvertTo-Json -Depth 40 -Compress | Set-Content $idx -Encoding utf8
"entries now: $($list.Count)"
$list | ForEach-Object { '{0,-44} {1}' -f $_.manifest.name, $_.manifest.version }
