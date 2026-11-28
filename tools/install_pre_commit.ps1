# Install the CPU pre-commit hook (calls tools\pre_commit_cpu.ps1).
# Existing pre-push hooks (git-lfs + check_patch) are preserved.
$repo = Split-Path -Parent $PSScriptRoot
$hook = Join-Path $repo ".git\hooks\pre-commit"
$content = @'
#!/bin/sh
# CPU pre-commit gate for the ZLUDA/RDNA1 repo (installed by tools/install_pre_commit.ps1)
powershell -NoProfile -ExecutionPolicy Bypass -File "G:/zluda/tools/pre_commit_cpu.ps1" || exit 1
'@
Set-Content -Path $hook -Value $content -Encoding ascii -NoNewline
Write-Host "installed $hook"
