@echo off
rem Qwen4-35B-A3B preset for chat-hip: the best split measured on this card.
rem
rem -ncmoe 28    keeps the most experts on the card; decode 20.7-21.1 tok/s against 19.97-20.26 at
rem              30, at the price of ~27% prefill. 27 pages silently and drops to 15.69.
rem -c 32768     the model's n_ctx_train is 1048576, so the default would allocate 25 GiB of KV.
rem               KV is 25.00 KiB/token across two caches and becomes the binding constraint at ~42k.
rem -ctk q4_0 -ctv q4_0   at 32k this is +7% decode and +20% prefill for free (PPL unchanged within
rem              noise), and it frees ~575 MiB of spill.
rem -fa 1        +31% decode at 4k context (133.7 against 101.6).
rem -lm mmap     -lm none was harmful for 25.78 GiB (pagefile); mmap is right.
rem MTP is deliberately NOT enabled: it works (71.8% acceptance) and is still 6-12% slower here.
setlocal
set "MODEL=F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
if not exist "%MODEL%" (
    echo [qwen4] model not found: %MODEL%
    echo [qwen4] pass one explicitly:  chat-hip.cmd ^<model.gguf^> -ncmoe 28 -c 32768 -ctk q4_0 -ctv q4_0
    exit /b 2
)
call "%~dp0chat-hip.cmd" "%MODEL%" -ncmoe 28 -c 32768 -ctk q4_0 -ctv q4_0 -lm mmap
