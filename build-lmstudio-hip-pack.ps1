# Assemble the LM Studio runtime pack that runs OUR HIP build through the engine-protocol path.
#
# Why this shape: LM Studio only lists engines whose own per-backend addon it can load, and it has
# no HIP addon. But with Developer settings -> "Use engine protocol runtimes" it launches
# `llama-server.exe` from the runtime directory instead of loading the addon. So the pack keeps the
# Vulkan harness at the top level (that is what makes it appear in the list and pass the hardware
# survey) while our HIP server and its whole DLL closure live in `hip/`, declared through
# engine_protocol_server.executable_relative_path. Nothing Vulkan is executed.
#
# The server directory is fully self-contained on purpose: LM Studio replaces PATH with the vendor
# package directory for its own runtimes, so our server cannot rely on the ROCm SDK being on PATH.
# Bundling works because the closure is now known -- the DLL that took several attempts to find was
# origami.dll, a dependency of libhipblaslt.dll, which the SDK's own bin directory had been
# supplying silently whenever PATH pointed there.
$ErrorActionPreference = 'Stop'

$backends = Join-Path $env:USERPROFILE '.lmstudio\extensions\backends'
$vulkan   = Join-Path $backends 'llama.cpp-win-x86_64-vulkan-avx2-2.86.0'
$pack     = Join-Path $backends 'llama.cpp-win-x86_64-hip-avx2-2.86.0'
$bin      = 'D:\Ai_Progs\llama.cpp\build-scratch\bin'
$srv      = 'D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc'
$rocm     = 'D:\Ai_Progs\rocm-sdk\bin'
$stock    = Join-Path $rocm 'rocblas.stock'
$crt      = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Redist\MSVC\14.51.36231\x64\Microsoft.VC145.CRT'
$tensile  = 'F:\rocm\tensile-tuned'

foreach ($p in @($vulkan, $bin, $srv, $rocm, $crt)) { if (-not (Test-Path $p)) { throw "missing: $p" } }

if (Test-Path $pack) { Remove-Item $pack -Recurse -Force }
New-Item -ItemType Directory $pack | Out-Null
Copy-Item "$vulkan\*" $pack -Recurse -Force      # harness: .node modules, ggml-vulkan, lmstudiocore

$hip = Join-Path $pack 'hip'
New-Item -ItemType Directory $hip | Out-Null

# our server (built by build-llama-server-msvc.cmd) and the llama.cpp stack
Copy-Item "$srv\llama-server.exe", "$srv\llama-server-impl.dll" $hip
foreach ($f in 'llama.dll','llama-common.dll','ggml.dll','ggml-base.dll','ggml-cpu.dll','ggml-hip.dll','mtmd.dll') { Copy-Item "$bin\$f" $hip }

# the matching CRT, so an older system copy cannot shadow it
foreach ($f in 'msvcp140.dll','msvcp140_1.dll','msvcp140_2.dll','msvcp140_atomic_wait.dll','msvcp140_codecvt_ids.dll','vcruntime140.dll','vcruntime140_1.dll','vcruntime140_threads.dll') { Copy-Item "$crt\$f" $hip }

# the ROCm closure, including the one that used to be missing
Copy-Item "$stock\rocblas.dll" $hip
foreach ($f in 'hipblas.dll','rocsolver.dll','libhipblaslt.dll','origami.dll','amdhip64_7.dll','amd_comgr.dll','rocm_kpack.dll') { Copy-Item "$rocm\$f" $hip }

# tensorsile kernels: the tuned pack if present, otherwise rocBLAS' own, always as `<dll_dir>\library`
if (Test-Path (Join-Path $tensile 'TensileLibrary_lazy_gfx1010.dat')) {
    Copy-Item $tensile (Join-Path $hip 'library') -Recurse -Force
    Write-Host '[pack] using the tuned Tensile pack'
} elseif (Test-Path (Join-Path $stock 'library')) {
    Copy-Item (Join-Path $stock 'library') (Join-Path $hip 'library') -Recurse -Force
    Write-Host '[pack] using rocBLAS stock kernels'
}

$manifest = Get-Content (Join-Path $pack 'backend-manifest.json') -Raw | ConvertFrom-Json
$manifest.name = 'llama.cpp-win-x86_64-hip-avx2'
$manifest.engine_protocol_server = [pscustomobject]@{ runtime_kind = 'llama-server'; executable_relative_path = 'hip/llama-server.exe' }
$manifest | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $pack 'backend-manifest.json') -Encoding utf8

$listed = 'llama-server.exe','llama-server-impl.dll','llama.dll','llama-common.dll','ggml.dll','ggml-base.dll','ggml-cpu.dll','ggml-hip.dll','mtmd.dll','amdhip64_7.dll','hipblas.dll','rocblas.dll','libhipblaslt.dll','rocsolver.dll','origami.dll','amd_comgr.dll','rocm_kpack.dll','msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll'
$files = $listed | ForEach-Object { @{ relative_path = "hip/$_"; executable = ($_ -eq 'llama-server.exe') } }
@{ schema_version = 1; runtime_kind = 'llama-server'; executable_relative_path = 'hip/llama-server.exe'; files = $files } |
    ConvertTo-Json -Depth 5 | Set-Content (Join-Path $pack 'engine-protocol-server-artifacts.json') -Encoding utf8

$display = @(@('en', @{
    langKey = 'en'
    displayName = 'HIP llama.cpp gfx1010 (Windows)'
    description = 'Our native HIP build for the RX 5700 XT: Q4_K_T, the measured RDNA1 MMQ per-type policy, tuned Tensile. Requires Developer settings -> "Use engine protocol runtimes"; the app then launches hip/llama-server.exe instead of a Vulkan addon.'
    releaseNotes = @(@{ version = '2.86.0'; releaseNotes = "- llama.cpp build 5a09582 (our RDNA1 branch), HIP backend`n- server built with MSVC (clang refuses one server translation unit)`n- self-contained: ROCm and the Tensile pack live in hip/`n" })
}))
$display | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $pack 'display-data.json') -Encoding utf8

Write-Host ("[pack] {0} files, {1:N0} MB -> {2}" -f (Get-ChildItem $pack -Recurse -File).Count, ((Get-ChildItem $pack -Recurse -File | Measure-Object Length -Sum).Sum/1MB), $pack)
