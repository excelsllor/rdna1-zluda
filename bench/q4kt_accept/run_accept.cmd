@echo off
rem Q4_K_T acceptance set, CPU only.  Exit code 0 = all PASS, 2 = any FAIL.
rem   run_accept.cmd                full run (~9 s)
rem   run_accept.cmd --quick        skip the recorded GPU fixtures
rem   run_accept.cmd --full-file    also reverse-repack the whole .T file (~32 s)
setlocal
py -3.11 "%~dp0run_accept.py" %*
exit /b %errorlevel%
