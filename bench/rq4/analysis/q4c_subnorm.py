#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4c. Субнормалы fp16 при x/16 (вариант V2) на РЕАЛЬНЫХ активациях.

Что делаем:
 1) Qwen2.5-0.5B-Instruct (fp32, CPU, GPU не трогаем) — реальный forward на реальном тексте,
    хуки на входах линейных слоёв (q/gate/down) для нескольких слоёв.
 2) Для каждого захваченного x считаем: долю |x| < 2^-10 (порог, ниже которого x/16 — субнормал),
    долю |x| < 2^-14, ошибку восстановления rec = fp16(x/16)*16 в двух режимах:
    (i) корректная обработка субнормалов, (ii) FTZ (сброс в ноль).
 3) Прогоняем настоящий GEMV: RQ4-квантованные веса Qwen (G32, как в формате) на реальных x,
    меряем относительную L2-ошибку выхода и расхождение логитов (lm_head = tied embed).
 4) Для Gemma-2b активаций нет (есть только GGUF) — берём прокси: строки её эмбеддинга
    из уже сконвертированного RQ4-файла + RMSNorm, и считаем те же статистики.
Запуск: py -3.11 bench/rq4/analysis/q4c_subnorm.py
"""
import os
import sys
from pathlib import Path

import numpy as np

# GPU не трогаем: и env, и проверка ниже
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch  # noqa: E402

torch.set_num_threads(os.cpu_count() or 8)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

QWEN = r"D:\models_llm\Qwen2.5-0.5B-Instruct"
RQ4_GEM = HERE / "out" / "gemma2b-rq4.safetensors"
THRESH = 2.0 ** -10          # порог: ниже него x/16 становится субнормалом
SUBN_MIN = 2.0 ** -14        # минимальный нормальный fp16
MAXERR = 16.0 * 2.0 ** -25   # 4.77e-7 — макс. абс. ошибка субнормала после восстановления
PROMPT = ("Объясни, почему видеокарты RDNA1 плохо работают с 4-битными форматами весов, "
          "если считать операции в fp16, и что происходит с субнормальными числами. "
          "Ответь подробно, приведи примеры чисел и оценок.")


def stats(x, tag):
    a = np.abs(x.astype(np.float64)).ravel()
    n = a.size
    frac_lt = float((a < THRESH).mean())
    frac_lt14 = float((a < SUBN_MIN).mean())
    p = np.percentile(a, [0.01, 0.1, 1, 50, 99, 99.9, 100])
    print(f"  {tag:34s} n={n:>9d}  |x|<2^-10: {frac_lt:7.4%}  |x|<2^-14: {frac_lt14:7.4%}  "
          f"p50={p[3]:.3e} p0.1={p[1]:.3e} max={p[6]:.3e}")
    return frac_lt, frac_lt14


def subnormal_sim(x, tag):
    """rec = fp16(x/16)*16: корректно и с FTZ. Возвращает метрики ошибки."""
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    h = (xt / 16.0).to(torch.float16)
    rec = h.float() * 16.0
    e = (rec - xt).numpy().astype(np.float64)
    xd = xt.numpy().astype(np.float64)
    rel_l2 = float(np.sqrt((e * e).sum() / (xd * xd).sum()))
    max_abs = float(np.abs(e).max())
    h_ftz = h.clone()
    abs_h = h_ftz.float().abs()
    h_ftz[abs_h < SUBN_MIN] = 0.0
    rec_ftz = h_ftz.float() * 16.0
    e2 = (rec_ftz - xt).numpy().astype(np.float64)
    rel_ftz = float(np.sqrt((e2 * e2).sum() / (xd * xd).sum()))
    max_ftz = float(np.abs(e2).max())
    nzero = int((abs_h < SUBN_MIN).sum())
    print(f"  {tag:34s} субнормалов: {nzero:>7d} ({nzero / x.size:7.4%})  "
          f"relL2={rel_l2:.3e} max|e|={max_abs:.3e} | FTZ: relL2={rel_ftz:.3e} "
          f"max|e|={max_ftz:.3e}")
    return dict(frac_sub=nzero / x.size, rel_l2=rel_l2, max_abs=max_abs,
                rel_ftz=rel_ftz, max_ftz=max_ftz)


def rq4_quant(w, G=32, iters=8):
    s, b = R.fit_groups(np.ascontiguousarray(w.reshape(-1, G), np.float32), None, iters,
                        R.DEFAULT_STARTS)
    s = np.asarray(s, np.float32)
    b = np.asarray(b, np.float32)
    q = np.clip(np.rint((w.reshape(-1, G) - b[:, None]) / s[:, None]), 0, 15)
    return (q * s[:, None] + b[:, None]).reshape(w.shape).astype(np.float32)


def gemv_sim(W, x, tag):
    """Ошибка GEMV: RQ4-веса + x/16-fp16 против RQ4-веса + fp32 x."""
    Wq = rq4_quant(W)
    y_ref = Wq.astype(np.float64) @ x.astype(np.float64)
    xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    h = (xt / 16.0).to(torch.float16)
    rec = (h.float() * 16.0).numpy()
    h_ftz = h.clone()
    a = h_ftz.float().abs()
    h_ftz[a < SUBN_MIN] = 0.0
    rec_ftz = (h_ftz.float() * 16.0).numpy()
    y_v2 = Wq.astype(np.float64) @ rec.astype(np.float64)
    y_ftz = Wq.astype(np.float64) @ rec_ftz.astype(np.float64)
    d = y_v2 - y_ref
    d2 = y_ftz - y_ref
    rel = float(np.sqrt((d * d).sum() / (y_ref * y_ref).sum()))
    rel_ftz = float(np.sqrt((d2 * d2).sum() / (y_ref * y_ref).sum()))
    print(f"  {tag:34s} dot-product: relL2={rel:.3e}  max|dy|={np.abs(d).max():.3e}  "
          f"| FTZ: relL2={rel_ftz:.3e} max|dy|={np.abs(d2).max():.3e}")
    return rel, rel_ftz


def main():
    print("=" * 112)
    print("4c. СУБНОРМАЛЫ fp16 ПРИ x/16 — РЕАЛЬНЫЕ АКТИВАЦИИ Qwen2.5-0.5B (CPU) И ПРОКСИ GeMMA-2b")
    print("=" * 112)
    print(f"порог: |x| < 16*2^-14 = 2^-10 = {THRESH:.6e};  макс. абс. ошибка субнормала: "
          f"16*2^-25 = {MAXERR:.6e}")
    print(f"torch {torch.__version__}, потоков {torch.get_num_threads()}, "
          f"cuda.is_available={torch.cuda.is_available()}, "
          f"cuda.device_count={torch.cuda.device_count()}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32,
                                                 low_cpu_mem_usage=True)
    model.eval()
    dev = next(model.parameters()).device
    print(f"модель на устройстве: {dev}")
    assert dev.type == "cpu", f"модель оказалась на {dev}"
    if torch.cuda.is_available():
        print(f"GPU-память занята этим процессом: {torch.cuda.memory_allocated()} байт")
        assert torch.cuda.memory_allocated() == 0

    ids = tok(PROMPT, return_tensors="pt").input_ids
    print(f"\nпромпт: {ids.shape[1]} токенов")

    hooks, captured = [], []

    def mk(name):
        def f(mod, inp, out):
            if inp and torch.is_tensor(inp[0]):
                captured.append((name, inp[0].detach().reshape(-1, inp[0].shape[-1]).float()))
        return f

    for li in (0, 5, 11, 23):
        for nm in ("q_proj", "gate_proj", "down_proj"):
            mod = getattr(model.model.layers[li], "self_attn" if nm == "q_proj" else "mlp")
            mod = getattr(mod, nm)
            hooks.append(mod.register_forward_hook(mk(f"L{li}.{nm}")))
    with torch.no_grad():
        model(ids, use_cache=False)
    for h in hooks:
        h.remove()
    print(f"захвачено {len(captured)} входов линейных слоёв")

    print("\n--- (1) распределение активаций")
    fracs = []
    for name, x in captured:
        fracs.append(stats(x.numpy(), name))
    print(f"  средняя доля |x| < 2^-10 по всем срезам: {np.mean([f[0] for f in fracs]):.4%}")

    print("\n--- (2) ошибка x -> fp16(x/16)*16 (корректные субнормалы vs FTZ)")
    sims = []
    for name, x in captured:
        sims.append(subnormal_sim(x.numpy(), name))
    print(f"  медиана relL2 = {np.median([s['rel_l2'] for s in sims]):.3e}, "
          f"медиана FTZ relL2 = {np.median([s['rel_ftz'] for s in sims]):.3e}")
    print(f"  медиана max|e| = {np.median([s['max_abs'] for s in sims]):.3e} "
          f"(теоретический предел для субнормалов 2^-21 = {MAXERR:.3e})")

    print("\n--- (3) настоящий GEMV: RQ4-веса на реальных x")
    for name, x in captured:
        li = int(name[1:name.index(".")])
        if "q_proj" in name:
            W = model.model.layers[li].self_attn.q_proj.weight.detach().numpy()
        elif "down_proj" in name:
            W = model.model.layers[li].mlp.down_proj.weight.detach().numpy()
        else:
            continue
        gemv_sim(W[:256], x.numpy()[:1].reshape(-1), f"{name} (W[:256] @ x)")

    print("\n--- (4) расхождение логитов (lm_head = tied embed) для последнего токена")
    with torch.no_grad():
        hs = model.model(ids, use_cache=False).last_hidden_state
        xl = hs[0, -1].float()
        Wl = model.lm_head.weight.detach().float()
        logits_ref = (Wl @ xl).numpy().astype(np.float64)
        h = (xl / 16.0).to(torch.float16)
        logits_v2 = (Wl @ (h.float() * 16.0)).numpy().astype(np.float64)
        h_ftz = h.clone()
        a = h_ftz.float().abs()
        h_ftz[a < SUBN_MIN] = 0.0
        logits_ftz = (Wl @ (h_ftz.float() * 16.0)).numpy().astype(np.float64)
    for tag, lg in (("x/16 fp16 (субнормалы OK)", logits_v2), ("x/16 fp16 + FTZ", logits_ftz)):
        d = lg - logits_ref
        rel = float(np.sqrt((d * d).sum() / (logits_ref * logits_ref).sum()))
        top1 = int(np.argmax(lg)) == int(np.argmax(logits_ref))
        t5r = set(np.argsort(-logits_ref)[:5].tolist())
        t5v = set(np.argsort(-lg)[:5].tolist())
        print(f"  {tag:26s} relL2={rel:.3e}  max|dlogit|={np.abs(d).max():.3e}  "
              f"top1 совпал: {top1}  top5 пересечение: {len(t5r & t5v)}/5  "
              f"margin(top1-top2)={logits_ref.max() - np.sort(logits_ref)[-2]:.3f}")
    print(f"  доля |x| < 2^-10 в финальном hidden: "
          f"{float((xl.abs() < THRESH).float().mean()):.4%}")

    print("\n--- (5) Gemma-2b: прокси-активации (строки эмбеддинга + RMSNorm) из RQ4-файла")
    st = R.STFile(RQ4_GEM)
    emb = np.ascontiguousarray(st.raw("token_embd.weight")).view("<f2").reshape(-1, 2048)
    idx = np.linspace(0, emb.shape[0] - 1, 4096).astype(int)
    xg = emb[idx].astype(np.float32)
    g = np.sqrt((xg.astype(np.float64) ** 2).mean(1, keepdims=True)) + 1e-6
    xg = (xg / g).astype(np.float32)      # RMSNorm без веса (w=1) — нижняя оценка масштаба
    stats(xg, "gemma embed+RMSNorm")
    subnormal_sim(xg, "gemma embed+RMSNorm")
    print(f"  (для сравнения: реальные активации Qwen имеют |x| p50 ~ "
          f"{np.median([np.median(np.abs(x.numpy())) for _, x in captured]):.3e})")

    print("\n--- (6) аналитическая оценка для гауссовой модели активаций")
    for sigma in (0.01, 0.1, 1.0):
        p = 2 * THRESH / (sigma * np.sqrt(2 * np.pi))
        e_rms = 2.0 ** -25 / np.sqrt(3)
        print(f"  sigma={sigma:<5}: P(|x|<2^-10)={p:.3e}; среднеквадр. ошибка субнормала "
              f"{e_rms:.2e} при сигнале {sigma:.0e} -> вклад в relL2 dot-product "
              f"~{p * e_rms / sigma:.2e}")


if __name__ == "__main__":
    main()
