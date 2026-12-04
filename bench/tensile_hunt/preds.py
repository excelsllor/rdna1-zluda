import msgpack, os, json
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
fams = {
 'HH' : 'TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat',
 'HPA': 'TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat',
}
want = {'HH':[1077939092,1077939066], 'HPA':[1077939258,1077939297,1077939343,1077939234]}
for lab,f in fams.items():
    obj=msgpack.unpackb(open(os.path.join(LIB,f),'rb').read(),raw=False,strict_map_key=False)
    sols={s['index']:s for s in obj['solutions']}
    print("="*100); print(lab)
    for idx in want[lab]:
        s=sols[idx]
        pred=s.get('problemPredicate')
        # flatten predicate types
        types=[]
        def walk(p):
            if isinstance(p,dict):
                types.append((p.get('type'), p.get('value')))
                for v in p.get('value',[]) if isinstance(p.get('value'),list) else []:
                    walk(v)
        walk(pred)
        print(f"\n idx={idx}  {s['name'][:90]}...")
        print("  problemType:", json.dumps(s['problemType']))
        print("  preds:", [t for t in types if t[0]!='And'])
        print("  sizeMapping:", json.dumps(s.get('sizeMapping'))[:200])
