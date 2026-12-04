import msgpack, glob, os, re
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"

def parse_macros(name):
    # split after Cijk_<op>_<AB..> : tokens like MT128x128x16_SN_...
    d = {}
    for t in name.split('_'):
        m = re.match(r'^MT(\d+)x(\d+)x(\d+)$', t)
        if m: d['MT'] = t[2:]; continue
        m = re.match(r'^(DU|GSU|WGM|GLVWA|GLVWB|GRVW|VW|TT|WG|SU|SUS|SVW|BL|BS|WS|ISA)(.+)$', t)
        if m: d.setdefault(m.group(1), m.group(2))
    return d

def lookup(p, q):
    obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    sols = {s['index']: s for s in obj['solutions']}
    tbl = obj['library']['rows'][0]['library']['table']
    scored = [((e['key'][0]-q[0])**2 + (e['key'][1]-q[1])**2 + (e['key'][2]-q[2])**2, e) for e in tbl]
    dmin = min(s[0] for s in scored)
    tied = [s[1] for s in scored if s[0]==dmin]
    # tie-break: highest speed
    best = max(tied, key=lambda e: e['speed'])
    return dmin, tied, best, sols

for q in ([512,512,256],[256,512,512]):
    print("#"*100)
    print("### QUERY M,N,K =", q)
    for p in sorted(glob.glob(os.path.join(LIB,"TensileLibrary_Type_HH*_gfx1010.dat"))):
        dmin, tied, best, sols = lookup(p, q)
        s = sols[best['index']]
        n = s['name']
        mac = parse_macros(n)
        print(f"\n{b=}".replace('b=','') if False else "")
        print(f"  {os.path.basename(p)[21:-16]}")
        print(f"    nearest key={best['key']} d^2={dmin} ties={len(tied)} speeds={sorted({t['speed'] for t in tied})[:4]}")
        print(f"    idx={best['index']}  speed={best['speed']}")
        print(f"    name={n}")
        print(f"    macros: MT={mac.get('MT')} DU={mac.get('DU')} GSU={mac.get('GSU')} TT={mac.get('TT')} WG={mac.get('WG')} GLVWA={mac.get('GLVWA')} GLVWB={mac.get('GLVWB')} WS={mac.get('WS')} WGM={mac.get('WGM')} SB={'SB' if '_SB_' in n else 'GB'}")
