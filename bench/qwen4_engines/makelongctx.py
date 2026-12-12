# makelongctx.py -- build a ~N-token non-repeating prompt of token ids for strata-poly --tokens.
# Tokenizer is reconstructed from the GGUF's own vocab + merges (tokenizer.ggml.model = gpt2,
# byte-level BPE), so the ids are ids this model has.  Text is generated deterministically from a
# seeded RNG out of real English words harvested from text files on this box; every sentence is
# unique, no line repeats, so an n-gram predictor cannot cash in on it (we also run --lookup 0).
import sys, os, re, random, hashlib
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
import gguf, tiktoken

GGUF = r'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'

def gpt2_bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('\xa1'), ord('\xac') + 1)) + list(range(ord('\xae'), ord('\xff') + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b); cs.append(2 ** 8 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

RANK = {v: k for k, v in gpt2_bytes_to_unicode().items()}  # char -> byte

def tok_bytes(s):
    out = bytearray()
    for ch in s:
        if ch in RANK:
            out.append(RANK[ch])
        else:
            out.extend(ch.encode('utf-8'))
    return bytes(out)

r = gguf.GGUFReader(GGUF, 'r')

def field_strings(name):
    fi = r.fields[name]
    parts, offs = fi.parts, fi.data
    if offs and isinstance(offs[0], (int, np.integer)):
        return [bytes(np.asarray(parts[o]).tobytes()).decode('utf-8', 'replace') for o in offs]
    return [bytes(np.asarray(p).tobytes()).decode('utf-8', 'replace') for p in parts]

toks = field_strings('tokenizer.ggml.tokens')
types = np.asarray(r.fields['tokenizer.ggml.token_type'].data).ravel()
merges = field_strings('tokenizer.ggml.merges')
if types.size != len(toks):
    # token_type parts: every element is a length-4 uint8 payload
    fi = r.fields['tokenizer.ggml.token_type']
    types = np.array([int(np.asarray(fi.parts[o]).view(np.int32)[0]) for o in fi.data], dtype=np.int32)
print(f'vocab {len(toks)} merges {len(merges)} types n={types.size} uniq {sorted(set(types.tolist()))}')

ranks = {}
for i, t in enumerate(toks):
    if int(types[i]) == 3:   # CONTROL / special
        continue
    b = tok_bytes(t)
    if b not in ranks:
        ranks[b] = i

# Qwen2/3 style pre-tokenizer split (llama.cpp calls it "qwen2"); close enough for id generation.
PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
enc = tiktoken.Encoding(name='qwen4gguf', pat_str=PAT, mergeable_ranks=ranks, special_tokens={})
print('encoder ok; "Hello world" ->', enc.encode('Hello world, the quick brown fox.'))

# ---- harvest real English words -----------------------------------------------------------
SRC = [r'D:\Ai_Progs\Zluda\bench\qwen4_engines\REPORT.md',
       r'D:\Ai_Progs\Zluda\bench\qwen4_engines\logs\poly-help.txt',
       r'D:\Ai_Progs\Zluda\bench\qwen4_engines\LOCK-RULES.md']
words = set()
for p in SRC:
    if not os.path.exists(p):
        continue
    txt = open(p, encoding='utf-8', errors='replace').read()
    for w in re.findall(r"[A-Za-z][a-z]{2,11}", txt):
        words.add(w.lower())
words = sorted(words)
print(f'{len(words)} distinct words harvested')

rng = random.Random(20261212)
connect = ['and', 'but', 'while', 'because', 'although', 'so', 'yet', 'unless', 'whereas', 'since']

def sentence(i):
    n = rng.choice([9, 11, 12, 14, 16, 18, 21, 24])
    out = []
    out.append(words[rng.randrange(len(words))].capitalize())
    for k in range(n - 1):
        if k == n // 2 and rng.random() < 0.55:
            out.append(rng.choice(connect))
        else:
            out.append(words[(rng.randrange(len(words)) + i * 37 + k * 11) % len(words)])
    # no two adjacent words identical, no sentence identical
    s = ' '.join(w for a, w in enumerate(out) if a == 0 or w != out[a - 1])
    return s + rng.choice(['.', '.', '.', ';', ':'])

def paragraph(i):
    sents = [sentence(i * 7 + j) for j in range(rng.choice([3, 4, 5]))]
    return ' '.join(sents)

target = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
out_path = sys.argv[2] if len(sys.argv) > 2 else r'D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_long_ids.txt'
txt_path = out_path.replace('_ids.txt', '.txt')

ids = []
pieces = []
i = 0
seen = set()
while len(ids) < target + 4096:
    p = paragraph(i)
    i += 1
    h = hashlib.sha1(p.encode()).hexdigest()[:12]
    if h in seen:
        continue
    seen.add(h)
    if i % 4 == 0:
        p = '\n\n' + p
    pieces.append(p)
    part = enc.encode(p)
    ids.extend(part)

ids = ids[:target]
with open(out_path, 'w', encoding='ascii') as fh:
    fh.write(','.join(str(x) for x in ids))
with open(txt_path, 'w', encoding='utf-8') as fh:
    fh.write('\n\n'.join(pieces))
print(f'wrote {out_path}: {len(ids)} ids, {os.path.getsize(out_path)} bytes; text {os.path.getsize(txt_path)} bytes, {i} paragraphs')
print('max id', max(ids), 'distinct ids', len(set(ids)), f'repeat rate {1 - len(set(ids))/len(ids):.3%}')
