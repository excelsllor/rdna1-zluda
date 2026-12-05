# plan8 -- the payoff question, drift-controlled. Block b4 (plan7) ran the -ncmoe variants once,
# in sequence, and the two identical f16/n30 runs disagreed by 34 % (18.93 then 12.45), so a
# one-shot sequence cannot answer "does freeing 575 MiB of KV buy an expert layer".
# Here every pair is interleaved and repeated: f16/n30 vs q4/n30 twice, f16/n28 vs q4/n28 twice.
# If KV quantisation buys ~1.8 layers, q4/n28 should sit at f16/n30's level; if it does not, the
# pair will differ by the same amount both times and n28 will sit below n30 in both KV types.
# -n 160 keeps each run ~15 s so eight runs fit one lease.
$M = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$P = 'D:\Ai_Progs\Zluda\bench\qwen4_longctx\prompt.txt'
$C = 32768
function A($n, $extra) { ("-m $M -ngl 99 -fa 1 -lm mmap -lv 4 -no-cnv -f $P -n 160 -c $C -ncmoe $n $extra").Trim() }
$q4 = '-ctk q4_0 -ctv q4_0'
@(
  @{ name='aba1_f16_n30'; exe='llama-completion.exe'; args=(A 30 ''); timeout=180 },
  @{ name='aba1_q4_n30';  exe='llama-completion.exe'; args=(A 30 $q4); timeout=180 },
  @{ name='aba1_f16_n28'; exe='llama-completion.exe'; args=(A 28 ''); timeout=180 },
  @{ name='aba1_q4_n28';  exe='llama-completion.exe'; args=(A 28 $q4); timeout=180 },
  @{ name='aba2_f16_n30'; exe='llama-completion.exe'; args=(A 30 ''); timeout=180 },
  @{ name='aba2_q4_n30';  exe='llama-completion.exe'; args=(A 30 $q4); timeout=180 },
  @{ name='aba2_f16_n28'; exe='llama-completion.exe'; args=(A 28 ''); timeout=180 },
  @{ name='aba2_q4_n28';  exe='llama-completion.exe'; args=(A 28 $q4); timeout=180 }
)
