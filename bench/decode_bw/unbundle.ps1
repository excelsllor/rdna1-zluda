param(
  [Parameter(Mandatory=$true)][string]$Obj,
  [Parameter(Mandatory=$true)][string]$Out
)
$LLVM = 'D:\Ai_Progs\rocm-sdk\lib\llvm\bin'
& "$LLVM\clang-offload-bundler.exe" --unbundle --type=o `
   --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input="$Obj" --output="$Out" 2>&1 | Select-Object -Last 3
Write-Host "exit=$LASTEXITCODE out=$Out"
