@echo off
rem Task 2 A/B wrapper: quiet_gate appends the llama-bench.exe to use as the only argument,
rem so base and cand can be two different build directories.  Model comes from %MMQ_MODEL%.
"%1" -m "%MMQ_MODEL%" -ngl 99 -fa 0 -p 0 -n 128 -r 2
