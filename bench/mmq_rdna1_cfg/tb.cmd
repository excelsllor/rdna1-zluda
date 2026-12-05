@echo off
rem test-backend-ops from the config-family snapshot named by %MMQ_CFG_BIN%.
if "%MMQ_CFG_BIN%"=="" (
  echo tb.cmd: MMQ_CFG_BIN is not set 1>&2
  exit /b 2
)
if not exist "%MMQ_CFG_BIN%\test-backend-ops.exe" (
  echo tb.cmd: no test-backend-ops.exe in "%MMQ_CFG_BIN%" 1>&2
  exit /b 2
)
"%MMQ_CFG_BIN%\test-backend-ops.exe" %*
