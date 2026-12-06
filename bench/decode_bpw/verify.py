import re, glob, os, statistics as st
PEAK = 421.0

def rd(f):
    b = open(f, "rb").read()
    return b.decode("utf-16" if b[:2] == b"\xff\xfe" else "utf-8", errors="replace")

files = {}
for f in sorted(glob.glob("logs/c0_*.log")):
    t = rd(f)
    line = [l for l in t.splitlines() if re.search(r"\|\s*tg128\s*\|", l)][-1]
    m = re.search(r"([0-9]+\.[0-9]+)\s*[^0-9\s]\s*([0-9]+\.[0-9]+)\s*\|\s*$", line) \
        or re.search(r"([0-9]+\.[0-9]+)\s*\|\s*$", line)
    name = os.path.basename(f)[3:-4]
    files.setdefault(name.replace("_r1", "").replace("_r2", ""), []).append(float(m.group(1)))

sizes = {"Q2_K": 828655328, "Q3_K": 1083180768, "IQ3_XXS": 965707680, "IQ3_S": 1083180768,
         "IQ4_XS": 1337706208, "IQ4_NL": 1416021728, "Q4_K": 1416021728, "Q5_K": 1729283808,
         "Q6_K": 2062124768, "Q8_0": 2669070048}

# Q4_K was only ever run as the per-round anchor
files["Q4_K"] = files["ANCHOR"]

def ppl(tag):
    d = {}
    for f in sorted(glob.glob(f"logs/{tag}_*.log")):
        m = re.search(r"Final estimate: PPL = ([0-9.]+)", rd(f))
        if m:
            d[os.path.basename(f)[len(tag) + 1:-4]] = float(m.group(1))
    return d

P, PS = ppl("ppl"), ppl("ppl_std")
print(f"{'type':10}{'n':>3}{'tok/s':>9}{'SD':>6}{'GB/s':>8}{'%peak':>7}{'PPL':>12}{'vsQ4K':>7}")
ref = st.mean(files["Q4_K"])
for k in ["Q2_K", "Q3_K", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]:
    v = files[k]; ts = st.mean(v); gb = sizes[k] / 1e9
    sd = st.stdev(v) if len(v) > 1 else 0
    print(f"{k:10}{len(v):>3}{ts:9.2f}{sd:6.2f}{gb * ts:8.1f}{100 * gb * ts / PEAK:6.1f}%"
          f"{P.get(k, float('nan')):12.4f}{ts / ref:7.3f}")
print("\nstd-recipe PPL:", {k: round(v, 4) for k, v in PS.items()})
print("chunk counts:", set(re.findall(r"(\d+) chunks", "".join(rd(f) for f in glob.glob("logs/ppl_*.log")))))
