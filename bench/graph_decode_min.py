"""Minimal, dependency-light CUDA-graph decode measurement (no zluda_ops, no autotune).

Measures the same model twice on identical static KV state:
  eager : 32 plain decode steps
  graph : capture one decode step, then 32 replays
Both use StaticCache so KV pointers are fixed and captureable.
"""
import time
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

PATH = r'D:\models_llm\Qwen2.5-0.5B-Instruct'
CTX = 512
STEPS = 32


def sync():
    torch.cuda.synchronize()


def timed(fn, steps):
    for _ in range(2):          # warmup: JIT / allocator / cublas
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        fn()
    sync()
    return (time.perf_counter() - t0) * 1e3 / steps


def main():
    tok = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PATH, torch_dtype=torch.float16, local_files_only=True,
        attn_implementation='eager').cuda().eval()

    # deterministic prompt tokens (avoid torch.randint: it hangs on this stack)
    text = 'Explain in one sentence why the sky is blue and then stop talking. ' * 8
    ids = tok(text, return_tensors='pt').input_ids[:, :CTX].cuda()
    print(f'prompt tokens: {ids.shape[1]}', flush=True)

    cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=CTX + STEPS + 8,
                        device='cuda', dtype=torch.float16)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1:].argmax(-1)
    print('prefill ok', flush=True)

    # ---- eager ----
    state = {'tok': nxt, 'pos': ids.shape[1]}

    def eager_step():
        with torch.no_grad():
            o = model(input_ids=state['tok'], past_key_values=cache,
                      use_cache=True, logits_to_keep=1, cache_position=torch.tensor([state['pos']], device='cuda'))
        state['tok'] = o.logits[:, -1:].argmax(-1)
        state['pos'] += 1

    eager_ms = timed(eager_step, STEPS)
    print(f'eager      {eager_ms:8.3f} ms/tok  {1000/eager_ms:8.1f} tok/s', flush=True)

    # ---- graph ----
    # re-prefill into a fresh cache so graph state == eager start
    cache2 = StaticCache(config=model.config, max_batch_size=1, max_cache_len=CTX + STEPS + 8,
                         device='cuda', dtype=torch.float16)
    with torch.no_grad():
        out2 = model(input_ids=ids, past_key_values=cache2, use_cache=True, logits_to_keep=1)
    static_tok = out2.logits[:, -1:].argmax(-1).clone()
    logits_buf = torch.empty_like(out2.logits)

    pos = ids.shape[1]
    pos_t = torch.tensor([pos], device='cuda')

    def one_step_graphable():
        o = model(input_ids=static_tok, past_key_values=cache2,
                  use_cache=True, logits_to_keep=1, cache_position=pos_t)
        logits_buf.copy_(o.logits)

    # warmup on a side stream (required before capture)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            with torch.no_grad():
                one_step_graphable()
    torch.cuda.current_stream().wait_stream(s)
    sync()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        one_step_graphable()
    print('capture ok', flush=True)

    def replay():
        g.replay()

    graph_ms = timed(replay, STEPS)
    print(f'graph      {graph_ms:8.3f} ms/tok  {1000/graph_ms:8.1f} tok/s', flush=True)
    print(f'speedup    {eager_ms/graph_ms:8.2f}x', flush=True)


if __name__ == '__main__':
    main()

