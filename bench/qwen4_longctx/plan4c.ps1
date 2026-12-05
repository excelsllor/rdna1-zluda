# plan4c -- decode AT DEPTH, minimal version: one fill per KV type, -r 1.
# The 32k runs in b2/b5 decode at depth ~656 (466-token prompt + generation), i.e. they measure
# the cost of *reserving* 32k of KV, not of *reading* it. With -d 32768 the cache is actually
# filled, so tg128 pays the full KV read traffic (~25 KiB x 32768 = 800 MiB per decode step).
# Two separate invocations because llama-bench's depth-state cache is process-global.
$M = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
@(
  @{ name='depth_f16'; exe='llama-bench.exe'; timeout=400; args="-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -p 0 -d 32768 -n 128 -r 1 -ctk f16 -ctv f16" },
  @{ name='depth_q4';  exe='llama-bench.exe'; timeout=400; args="-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -p 0 -d 32768 -n 128 -r 1 -ctk q4_0 -ctv q4_0" }
)
