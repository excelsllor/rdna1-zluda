"""ComfyUI custom node: tile attention over BOTH axes (online softmax), not just Q.

ComfyUI's attention_split tiles only the query axis and gives up past 64 steps:

    steps = 2**ceil(log2((b*heads)*N_q*N_k*elem*3 / free))
    if steps > 64: raise RuntimeError('Not enough memory, use lower resolution')

The (N_q/steps) x N_k block still carries the whole key dimension, and around ~96k tokens the cap
is reached and the graph refuses to run. This replaces it with a chunked Q x K loop that keeps a
running max / normaliser / rescaled accumulator, so the working set is one chunk block no matter
how long the video is.

Measured here (bh=8, n=8192, d=128, fp16):
    shipped Q-split 8   192 ms  peak 0.39 GB
    chunked 256x8192    120 ms  peak 0.20 GB

ATTENTION_KCHUNK=0 disables, ATTENTION_KCHUNK_DEBUG=1 logs chunk sizes.
"""
import os
import sys

_bench = r'D:\ComfiV2\bench'
if _bench not in sys.path:
    sys.path.insert(0, _bench)

try:
    import attention_chunked  # noqa: F401  (patches comfy.ldm.modules.attention.attention_split)
    print(f'[attn_chunked] enabled (ATTENTION_KCHUNK={os.environ.get("ATTENTION_KCHUNK", "1")})')
except Exception as _exc:
    print(f'[attn_chunked] not enabled: {_exc}')

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}