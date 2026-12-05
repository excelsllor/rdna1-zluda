# plan1 -- context sweep, f16 KV, best known config (-ngl 99 -ncmoe 30 -fa 1 -lm mmap).
# llama-bench has no -c (n_ctx = n_prompt+n_gen+n_depth), so the allocation sweep is done with
# llama-completion, which takes -c and prints the loader's own KV geometry. -n 64 gives ~3 s of
# decode for a trend number; the sampler gives the VRAM/spill peak for each context.
# -lv 4: this build suppresses llama's INFO lines (the llama_kv_cache "size = ... K (f16)" line)
# at the default threshold -- confirmed by bench\qwen4_vram (their probe used -lv 4).
$M = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$base = "-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -lv 4 -p hello -n 64"
@(
  @{ name='c2048';  exe='llama-completion.exe'; args="$base -c 2048";  timeout=240 },
  @{ name='c8192';  exe='llama-completion.exe'; args="$base -c 8192";  timeout=300 },
  @{ name='c16384'; exe='llama-completion.exe'; args="$base -c 16384"; timeout=360 },
  @{ name='c32768'; exe='llama-completion.exe'; args="$base -c 32768"; timeout=420 },
  @{ name='c65536'; exe='llama-completion.exe'; args="$base -c 65536"; timeout=480 }
)
