# plan7 -- payoff + quality in one lease.
# Part 1 (runs 1-7): at -c 32768, does the KV type change which -ncmoe fits, and what does that
# do to decode? qwen4_vram found -ncmoe 28 (21.03 tok/s) beats 30 (20.40) at short context and
# that 27 falls off a cliff; one expert layer is 306-332 MiB, so 30/28/27/26 are the steps that
# matter once 800 MiB of f16 KV sits in the budget. f16/n30 first and last = A-B-A; a
# llama-bench tg128 at n_ctx=128 anchors the llama-completion rates.
# Part 2 (runs 8-11): perplexity, one 4095-token chunk (-c 4096 --chunks 1, as the task allows
# when long-context PPL is too slow). Includes q4_0 with rotation disabled: that is the actual
# test of "does the built-in Walsh-Hadamard rotation make low-bit KV viable".
$M = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$P = 'D:\Ai_Progs\Zluda\bench\qwen4_longctx\prompt.txt'
$F = 'D:\Ai_Progs\Zluda\bench\dequant_fast\ppl_corpus.txt'
$C = 32768
function A($n, $extra) { ("-m $M -ngl 99 -fa 1 -lm mmap -lv 4 -no-cnv -f $P -n 192 -c $C -ncmoe $n $extra").Trim() }
$ppl = "-m $M -f $F -ngl 99 -ncmoe 30 -fa 1 -lm mmap -lv 3 -c 4096 --chunks 1"
$rot = @{ 'LLAMA_ATTN_ROT_DISABLE' = '1' }
@(
  @{ name='lb_ref_tg128';  exe='llama-bench.exe'; timeout=240; args="-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -p 0 -n 128 -r 2" },
  @{ name='pay_f16_n30_a'; exe='llama-completion.exe'; args=(A 30 ''); timeout=240 },
  @{ name='pay_f16_n28';   exe='llama-completion.exe'; args=(A 28 ''); timeout=240 },
  @{ name='pay_q4_n28';    exe='llama-completion.exe'; args=(A 28 '-ctk q4_0 -ctv q4_0'); timeout=240 },
  @{ name='pay_q4_n26';    exe='llama-completion.exe'; args=(A 26 '-ctk q4_0 -ctv q4_0'); timeout=240 },
  @{ name='pay_q8_n27';    exe='llama-completion.exe'; args=(A 27 '-ctk q8_0 -ctv q8_0'); timeout=240 },
  @{ name='pay_f16_n30_b'; exe='llama-completion.exe'; args=(A 30 ''); timeout=240 },

  @{ name='ppl_f16';        exe='llama-perplexity.exe'; timeout=360; args="$ppl" },
  @{ name='ppl_q4_0_rot';   exe='llama-perplexity.exe'; timeout=360; args="$ppl -ctk q4_0 -ctv q4_0" },
  @{ name='ppl_q4_0_norot'; exe='llama-perplexity.exe'; timeout=360; args="$ppl -ctk q4_0 -ctv q4_0"; env=$rot },
  @{ name='ppl_q8_0';       exe='llama-perplexity.exe'; timeout=360; args="$ppl -ctk q8_0 -ctv q8_0" }
)
