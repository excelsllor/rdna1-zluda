# plan4d -- a depth point that fits a lease. plan4c's -d 32768 was killed at 400 s while still
# filling (no TDR, no hang: 194 s CPU, 14 GiB WS -- a 32k-token random-token prefill at
# -ncmoe 30 is simply slower than 400 s). -d 8192 should fill in ~1/4 of that.
# f16 and q4_0 in separate invocations (llama-bench's depth-state cache is process-global).
$M = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
@(
  @{ name='depth8k_f16'; exe='llama-bench.exe'; timeout=300; args="-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -p 0 -d 8192 -n 128 -r 2 -ctk f16 -ctv f16" },
  @{ name='depth8k_q4';  exe='llama-bench.exe'; timeout=300; args="-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -p 0 -d 8192 -n 128 -r 2 -ctk q4_0 -ctv q4_0" }
)
