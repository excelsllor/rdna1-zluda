@echo off
rem Audit vault/ against EXPERIMENTS_RDNA1.md. No rebuild, read-only.
rem Exit codes: 0 = clean, 2 = problems (losses, broken links, stale vault, schema).
setlocal
set "TOOLS=%~dp0"
set "REPO=%~dp0..\.."
set "PYEXE="
if exist "%REPO%\venv\Scripts\python.exe" set "PYEXE=%REPO%\venv\Scripts\python.exe"
if not defined PYEXE (
  py -3.11 -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PYEXE=py -3.11"
)
if not defined PYEXE set "PYEXE=python"

"%PYEXE%" "%TOOLS%audit_vault.py"
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo [check] OK - vault matches the journal
) else (
  echo [check] FAILED - code %RC%
  echo [check] if it says STATE: STALE, run vault\tools\rebuild.cmd and re-run check
)
exit /b %RC%
