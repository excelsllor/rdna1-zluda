"""VRAM / RAM / tok-s arithmetic for Qwen4-35B-A3B (qwen4exp) on 8 GB gfx1010.

All inputs come from the shard-1 GGUF header (meta_shard1.json).
"""
import json, re, collections

MIB = 2**20
GIB = 2**30

d = json.load(open('meta_shard1.json', encoding='utf-8'))
ts = d['tensors']

N_LAYER_ALL = 41          # block_count
N_LAYER_NEXTN = 1         # nextn_predict_layers
N_LAYER = N_LAYER_ALL - N_LAYER_NEXTN   # trunk = 40
N_EXPERT = 256
N_EXPERT_USED = 8
N_EMBD = 2048
N_HEAD = 16
N_HEAD_KV = 2
HEAD_DIM = 256
IDX_HEADS = 4
IDX_DIM = 128
KPOOL = 4
TOP_K = 2048
HC = 4
HC_LR = 256
HC_DIM = HC * N_EMBD
N_ATTN = 10               # full-attention (QSA) layers: blk 3,7,...,39
N_RECR = 30
SSM_STATE = 128
SSM_HEADS = 32            # time_step_rank
PLE_HEADS = 16
PLE_DIM = 128

print("=" * 78)
print("1. EXPERT vs NON-EXPERT (shard 1; MTP block = layer 40 excluded below)")
print("=" * 78)

per_layer = {}
for t in ts:
    m = re.match(r'blk\.(\d+)\.(.+)$', t['name'])
    if not m:
        continue
    il, role = int(m.group(1)), m.group(2)
    per_layer.setdefault(il, []).append((role, t))

exp_total = nex_total = mtp_exp = mtp_nex = 0
per_layer_exp = {}
per_layer_nex = {}
for il in sorted(per_layer):
    e = sum(t['nbytes'] for role, t in per_layer[il] if '_exps' in role)
    n = sum(t['nbytes'] for role, t in per_layer[il] if '_exps' not in role)
    per_layer_exp[il] = e
    per_layer_nex[il] = n
    if il < N_LAYER:
        exp_total += e
        nex_total += n
    else:
        mtp_exp += e
        mtp_nex += n

glob = sum(t['nbytes'] for t in ts if not t['name'].startswith('blk.'))
print(f"trunk experts      : {exp_total/MIB:9.2f} MiB  ({exp_total/GIB:.3f} GiB)  layers 0..{N_LAYER-1}")
print(f"trunk non-expert   : {nex_total/MIB:9.2f} MiB  ({nex_total/GIB:.3f} GiB)")
print(f"global tensors     : {glob/MIB:9.2f} MiB  (tok_embd + output + hc head)")
print(f"MTP block (skipped): {mtp_exp/MIB:9.2f} MiB experts + {mtp_nex/MIB:9.2f} MiB non-expert")
print(f"shard-1 non-expert sum (what `--n-cpu-moe` keeps on GPU): "
      f"{(nex_total + glob)/MIB:.2f} MiB = {(nex_total+glob)/GIB:.3f} GiB")
print(f"shard-2 (PLE n-gram table, lazy mmap): ~10.73 GiB, never in RAM/VRAM")

print("\nper-layer expert bytes (MiB) and active share for 8/256 experts:")
acts = []
for il in range(N_LAYER):
    e = per_layer_exp[il]
    a = e / N_EXPERT * N_EXPERT_USED
    acts.append(a)
    if il % 5 == 0 or il == N_LAYER - 1:
        print(f"  blk.{il:<2d} experts {e/MIB:7.2f} MiB -> active {a/MIB:6.3f} MiB")
print(f"  mean active/layer: {sum(acts)/len(acts)/MIB:.3f} MiB")
bytes_per_token = sum(acts)
print(f"\n=> expert bytes read from RAM per token: {bytes_per_token/MIB:.1f} MiB "
      f"({bytes_per_token/1e6:.1f} MB)")

# expert params
params_per_token = N_LAYER * N_EXPERT_USED * 3 * N_EMBD * 512
print(f"   expert MACs per token: {params_per_token/1e9:.3f} G  "
      f"({2*params_per_token/1e9:.3f} GFLOP)")

print("\n" + "=" * 78)
print("2. KV CACHE + RECURRENT STATE")
print("=" * 78)


def kv_bytes(ctx, bytes_per_elem):
    attn = N_ATTN * ctx * (N_HEAD_KV * HEAD_DIM * 2) * bytes_per_elem      # K and V
    idx = N_ATTN * ctx * (IDX_DIM * 2) * bytes_per_elem                   # raw|pooled key
    return attn, idx


for ctx in (4096, 32768, 262144):
    for nm, bpe in (("f16", 2.0), ("q8_0", 34 / 32)):
        a, i = kv_bytes(ctx, bpe)
        print(f"  ctx {ctx:>7d}  KV {nm:5s}: attn {a/MIB:8.1f} MiB + indexer {i/MIB:7.1f} MiB "
              f"= {(a+i)/MIB:8.1f} MiB")

rec = N_RECR * (SSM_STATE * SSM_STATE * SSM_HEADS * 4 + 3 * (128 * 32 + 128 * 16 + 128 * 32) * 2 * 4)
print(f"  recurrent (SSM) state, ctx-independent: ~{rec/MIB:.1f} MiB (f32)")
ple_conv = 8 * HC_DIM * 4 * 2
print(f"  PLE conv history: {ple_conv/1024:.0f} KiB")

print("\n" + "=" * 78)
print("3. VRAM PLAN (8 GiB = 8192 MiB, ~7600 MiB usable)")
print("=" * 78)
w_gpu = (nex_total + glob) / MIB
print(f"  A. non-expert weights on GPU        : {w_gpu:8.1f} MiB")
for ctx in (4096, 32768):
    a, i = kv_bytes(ctx, 2.0)
    kv = (a + i) / MIB
    print(f"  B. KV f16 @ ctx {ctx:<6d}             : {kv:8.1f} MiB")
    for cb in (600, 1200):
        tot = w_gpu + kv + rec / MIB + cb + 300
        print(f"     compute buf ~{cb} MiB + 300 driver   : total {tot:7.1f} MiB "
              f"-> spare {7600 - tot:7.1f} MiB")

print("\n  expert layers that fit in the spare VRAM (mean 470 MiB/layer):")
for spare in (2000, 2500, 3000, 3500):
    print(f"    spare {spare} MiB -> {spare/470:.1f} layers")

print("\n" + "=" * 78)
print("4. DECODE THROUGHPUT MODEL")
print("=" * 78)
BW_RAM = 40e9     # Zen2 + DDR4-3600 dual channel, realistic for MoE slabs
GFLOPS = 90e9     # q4_K/q5_K x q8_K dot products, 8 cores AVX2, conservative
t_mem = bytes_per_token / BW_RAM
t_flop = 2 * params_per_token / GFLOPS
print(f"  RAM traffic/token      : {bytes_per_token/1e6:.0f} MB")
print(f"  -> memory-bound time   : {t_mem*1e3:.1f} ms  ({1/t_mem:.0f} tok/s)")
print(f"  -> compute-bound time  : {t_flop*1e3:.1f} ms  ({1/t_flop:.0f} tok/s)")
print(f"  -> sum (no overlap)    : {(t_mem+t_flop)*1e3:.1f} ms  ({1/(t_mem+t_flop):.0f} tok/s)")
print("  GPU side per token (weights 2.65 GiB + KV @448 GB/s): "
      f"{(w_gpu*MIB)/448e9*1e3:.1f} ms")
for eff in (1.0, 0.7, 0.5):
    t = (t_mem + t_flop) / eff + (w_gpu * MIB) / 448e9 * 0.5
    print(f"  pipeline efficiency {eff:.0%}:  {t*1e3:5.1f} ms/token -> {1/t:5.1f} tok/s")
print("\n  prompt processing (batch), rough:")
