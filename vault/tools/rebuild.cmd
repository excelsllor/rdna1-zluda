@echo off
rem Rebuild vault/ from EXPERIMENTS_RDNA1.md and audit the result.
rem Exit codes: 0 = clean, 1 = build failed, 2 = audit found problems.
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

echo === rebuild: EXPERIMENTS_RDNA1.md -^> vault\ ===
"%PYEXE%" "%TOOLS%build_vault.py"
if errorlevel 1 (
  echo [rebuild] BUILD FAILED
  exit /b 1
)
echo.
"%PYEXE%" "%TOOLS%audit_vault.py"
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo [rebuild] OK - vault rebuilt and audited clean
) else (
  echo [rebuild] AUDIT FAILED - code %RC%
)
exit /b %RC%
