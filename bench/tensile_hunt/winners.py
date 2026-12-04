import msgpack, os, re
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
fams = {
 'HH' : 'TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat',
 'HPA': 'TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat',
}
def short(n):
    # extract key macros
    d={}
    for t in n.split('_'):
        if t.startswith('MT'): d['MT']=t[2:]
        m=re.match(r'^(DU|GSU|WGM|GLVWA|GLVWB|GRVW|VW|TT|WG|SU|SUS|SVW|WS|ISA|PGR|PLR|EPS|BL|BS)(\d.*)$',t)
        if m: d[m.group(1)]=m.group(2)
    return d
for lab,f in fams.items():
    obj=msgpack.unpackb(open(os.path.join(LIB,f),'rb').read(),raw=False,strict_map_key=False)
    sols={s['index']:s for s in obj['solutions']}
    tbl=obj['library']['rows'][0]['library']['table']
    print("="*100); print(lab)
    for q in ([512,512,256],[1024,1024,256],[512,512,512],[1024,1024,1024],[2048,2048,2048],[1024,4096,4096]):
        hits=[e for e in tbl if e['key']==q]
        if not hits:
            d=min((e['key'][0]-q[0])**2+(e['key'][1]-q[1])**2+(e['key'][2]-q[2])**2 for e in tbl)
            nk=[e['key'] for e in tbl if (e['key'][0]-q[0])**2+(e['key'][1]-q[1])**2+(e['key'][2]-q[2])**2==d][0]
            print(f"  {q}: ABSENT  nearest={nk} d2={d}")
            continue
        b=max(hits,key=lambda e:e['speed'])
        m=short(sols[b['index']]['name'])
        print(f"  {q}: idx={b['index']} speed={b['speed']:9.1f} MT={m.get('MT')} DU={m.get('DU')} TT={m.get('TT')} WG={m.get('WG')} GLVWA={m.get('GLVWA')} GLVWB={m.get('GLVWB')} GSU={m.get('GSU')} WGM={m.get('WGM')} {'SB' if '_SB_' in sols[b['index']]['name'] else 'GB'}")
