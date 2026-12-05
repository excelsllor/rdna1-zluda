# plan12 -- KV types at -c 32768 WITH and WITHOUT the built-in Walsh-Hadamard rotation, in one
# lease (the card is contended; combining two 5-run plans into one ~5-minute block halves the
# number of lock windows this study needs).
#
# -no-cnv -f prompt.txt -n 192 -lv 4: plain completion (chat mode stops at EOF after ~40 tokens)
# with a ~500-token prefill so the clocks are boosted before decode, otherwise a cold single
# process decodes ~2.4x slower than llama-bench (b1: 8.4 tok/s at c2048).  -lv 4 is needed for
# the llama_kv_cache geometry lines. The llama-bench tg128 at n_ctx=128 anchors both halves to
# the calibrated instrument.
# Rotation applies only to quantized KV (llama-kv-cache.cpp:311-326): at f16 no rotation tensor
# exists, so rot_on_f16 == rot_off_f16 is the drift control for the whole block.
$M = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$P = 'D:\Ai_Progs\Zluda\bench\qwen4_longctx\prompt.txt'
$C = 32768
$base = "-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -lv 4 -no-cnv -f $P -n 192 -c $C"
$rot = @{ 'LLAMA_ATTN_ROT_DISABLE' = '1' }
@(
  @{ name='lb_ref_tg128';  exe='llama-bench.exe'; timeout=240; args="-m $M -ngl 99 -ncmoe 30 -fa 1 -lm mmap -p 0 -n 128 -r 2" },

  @{ name='rot_on_f16_a';  exe='llama-completion.exe'; args="$base"; timeout=240 },
  @{ name='rot_on_q8_0';   exe='llama-completion.exe'; args="$base -ctk q8_0 -ctv q8_0"; timeout=240 },
  @{ name='rot_on_q5_1';   exe='llama-completion.exe'; args="$base -ctk q5_1 -ctv q5_1"; timeout=240 },
  @{ name='rot_on_q4_0';   exe='llama-completion.exe'; args="$base -ctk q4_0 -ctv q4_0"; timeout=240 },
  @{ name='rot_on_f16_b';  exe='llama-completion.exe'; args="$base"; timeout=240 },

  @{ name='rot_off_f16_a'; exe='llama-completion.exe'; args="$base"; env=$rot; timeout=240 },
  @{ name='rot_off_q8_0';  exe='llama-completion.exe'; args="$base -ctk q8_0 -ctv q8_0"; env=$rot; timeout=240 },
  @{ name='rot_off_q5_1';  exe='llama-completion.exe'; args="$base -ctk q5_1 -ctv q5_1"; env=$rot; timeout=240 },
  @{ name='rot_off_q4_0';  exe='llama-completion.exe'; args="$base -ctk q4_0 -ctv q4_0"; env=$rot; timeout=240 },
  @{ name='rot_off_f16_b'; exe='llama-completion.exe'; args="$base"; env=$rot; timeout=240 }
)
