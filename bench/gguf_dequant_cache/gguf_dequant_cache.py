"""gguf_dequant_cache.py - cache dequantised GGUF weights instead of redoing the work every step.

Measured on a real Q4_K weight from Wan2_2-TI5B (3072x14336, 44M elements, 24.8 MB quantised ->
88 MB fp16), on this machine:

    dequantise on CPU   99.8 ms   0.88 GB/s of output
    dequantise on GPU   72.3 ms   1.22 GB/s of output

Both are 10-20x below what the memory bandwidth allows, because dequant.py makes roughly six
elementwise passes over the whole tensor (shift, mask, reshape, multiply, subtract, cast) and the
uint8 work does not vectorise well. Moving it to the GPU therefore barely helps.

But the dequantised weight is the same on every sampling step, so the work is repeatable and can be
hoisted: dequantise once, keep the fp16 result in **host** memory, and copy it to the device per
forward. A 88 MB copy over PCIe is ~9 ms against 100 ms of dequantising -- about 10x for as much of
the model as the budget allows.

Budget: GGUF_DEQUANT_CACHE_GB (default 4). A 3.2 GB Q4_K model becomes ~7.5 GB of fp16, so a 4 GB
budget covers about half of it; set 8-10 if the machine has room. GGUF_DEQUANT_CACHE_GB=0 disables.
GGUF_DEQUANT_CACHE_DEBUG=1 logs hits, misses and evictions.

Patched tensors (LoRA) are never cached: their value changes per step.
"""
import os
import torch
from collections import OrderedDict

_installed = False
_orig_cast = None
_cache = OrderedDict()          # key -> (cpu_weight, cpu_bias, nbytes)
_cached_bytes = 0
_stats = {'hit': 0, 'miss': 0, 'evict': 0, 'skip_patch': 0}


def _budget():
    try:
        return max(0, int(float(os.environ.get('GGUF_DEQUANT_CACHE_GB', '4')) * (1 << 30)))
    except ValueError:
        return 4 << 30


def _debug(msg):
    if os.environ.get('GGUF_DEQUANT_CACHE_DEBUG') == '1':
        print(f'[gguf-dequant-cache] {msg}')


def _evict_for(need):
    global _cached_bytes
    while _cache and _cached_bytes + need > _budget():
        _key, (w, b, n) = _cache.popitem(last=False)
        _cached_bytes -= n
        _stats['evict'] += 1
        del w, b


def _make_patched(orig):
    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None):
        if _budget() == 0:
            return orig(s, input=input, dtype=dtype, device=device, bias_dtype=bias_dtype)

        if input is not None:
            if dtype is None:
                dtype = getattr(input, 'dtype', torch.float32)
            if bias_dtype is None:
                bias_dtype = dtype
            if device is None:
                device = input.device

        src = s.weight
        if src is not None and getattr(src, 'patches', None):
            _stats['skip_patch'] += 1
            return orig(s, input=input, dtype=dtype, device=device, bias_dtype=bias_dtype)

        key = (id(src), str(dtype), str(bias_dtype))
        ent = _cache.get(key)
        if ent is not None:
            w, b, _n = ent
            _cache.move_to_end(key)
            _stats['hit'] += 1
            w = w.to(device, non_blocking=True) if device is not None else w
            b = b.to(device, non_blocking=True) if (b is not None and device is not None) else b
            return w, b

        # Miss: dequantise once, then keep the host copy.
        w, b = orig(s, input=input, dtype=dtype, device=device, bias_dtype=bias_dtype)
        try:
            nbytes = w.numel() * w.element_size() + (b.numel() * b.element_size() if b is not None else 0)
            if nbytes <= _budget():
                wc = w.detach().to('cpu', copy=True)
                bc = b.detach().to('cpu', copy=True) if b is not None else None
                _evict_for(nbytes)
                _cache[key] = (wc, bc, nbytes)
                global _cached_bytes
                _cached_bytes += nbytes
                _stats['miss'] += 1
                _debug(f'cached {tuple(w.shape)} {nbytes/2**20:.0f} MiB, total {_cached_bytes/2**30:.2f} GiB')
        except Exception as exc:
            _debug(f'not cached: {exc}')
        return w, b

    return cast_bias_weight


def stats():
    return dict(_stats, entries=len(_cache), bytes=_cached_bytes, budget=_budget())


def clear():
    global _cached_bytes
    _cache.clear()
    _cached_bytes = 0


def install(ops_module):
    """ops_module is ComfyUI-GGUF's ops.py; patching it directly is more reliable than import games."""
    global _installed, _orig_cast
    if _installed:
        return False
    _orig_cast = ops_module.GGMLLayer.cast_bias_weight
    ops_module.GGMLLayer.cast_bias_weight = _make_patched(_orig_cast)
    _installed = True
    return True


def uninstall(ops_module=None):
    global _installed
    if not _installed:
        return
    if ops_module is not None and _orig_cast is not None:
        ops_module.GGMLLayer.cast_bias_weight = _orig_cast
    clear()
    _installed = False
