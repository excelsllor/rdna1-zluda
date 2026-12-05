@echo off
rem llama-bench from the config-family snapshot named by %MMQ_CFG_BIN%.
rem Each family gets its own copy of build-rdnacfg\bin, so the DLL search path of the
rem exe finds that family's ggml-hip.dll.
if "%MMQ_CFG_BIN%"=="" (
  echo lb.cmd: MMQ_CFG_BIN is not set 1>&2
  exit /b 2
)
if not exist "%MMQ_CFG_BIN%\llama-bench.exe" (
  echo lb.cmd: no llama-bench.exe in "%MMQ_CFG_BIN%" 1>&2
  exit /b 2
)
"%MMQ_CFG_BIN%\llama-bench.exe" %*
