#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сбор E[x^2] по каналам для Qwen2.5-0.5B на CPU (реальные активации, не прокси).

Прогоняет несколько текстов и складывает средние квадраты входов линейных слоёв.
Результат: bench/qb/qwen_act.npz  (ключи — имена тензоров, значения — E[x^2] по столбцам).
"""
import os
import sys

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

Q = r"D:\models_llm\Qwen2.5-0.5B-Instruct"
OUT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Ai_Progs\Zluda\bench\qb\qwen_act.npz"

TEXTS = [
    "Объясни, почему видеокарты RDNA1 плохо работают с 4-битными форматами весов, "
    "если считать операции в fp16, и что происходит с субнормальными числами.",
    "The quick brown fox jumps over the lazy dog. Quantization of large language "
    "models reduces memory bandwidth, which is the bottleneck of token generation.",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n\n"
    "Напиши, что делает эта функция и какова её сложность.",
    "Список покупок: хлеб, молоко, сыр, яблоки, кофе. Сколько всего позиций?",
]

TARGETS = {"model.layers.0.self_attn.q_proj.weight": "q_proj",
           "model.layers.10.mlp.gate_proj.weight": "gate_proj",
           "model.layers.10.mlp.down_proj.weight": "down_proj",
           "model.layers.0.self_attn.k_proj.weight": "k_proj"}

tok = AutoTokenizer.from_pretrained(Q)
model = AutoModelForCausalLM.from_pretrained(Q, dtype=torch.float32, low_cpu_mem_usage=True)
model.eval()
torch.set_num_threads(os.cpu_count() or 8)
print("model loaded on", next(model.parameters()).device, flush=True)

acc = {}


def mk(key):
    def f(mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
        s = (x * x).mean(0).numpy()
        n = x.shape[0]
        if key in acc:
            m, k = acc[key]
            acc[key] = ((m * k + s * n) / (k + n), k + n)
        else:
            acc[key] = (s, n)
    return f


hooks = []
for name, tag in TARGETS.items():
    li = int(name.split(".")[2])
    if "self_attn" in name:
        mod = getattr(model.model.layers[li].self_attn, tag)
    else:
        mod = getattr(model.model.layers[li].mlp, tag)
    hooks.append(mod.register_forward_hook(mk(name)))

with torch.no_grad():
    for t in TEXTS:
        ids = tok(t, return_tensors="pt").input_ids
        model(ids, use_cache=False)
        print(f"  forward {ids.shape[1]} tok", flush=True)

for h in hooks:
    h.remove()

out = {k: v[0].astype(np.float64) for k, v in acc.items()}
np.savez(OUT, **out)
for k, v in out.items():
    print(f"{k:48s} n={acc[k][1]:6d}  E[x2] med={np.median(v):.3e} "
          f"p95/p5={np.percentile(v, 95)/max(np.percentile(v, 5), 1e-30):.2f}")
print("saved", OUT)
