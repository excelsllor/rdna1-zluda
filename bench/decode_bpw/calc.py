import statistics as st
PEAK=421.0
# name, nominal bpw, size bytes, tok/s samples (clean c0 block, -p 0, CPU 12-13%)
D=[
 ("Q2_K",   2.625,  828655328,[169.80,170.50]),
 ("Q3_K",   3.4375,1083180768,[167.79,166.62]),
 ("IQ3_XXS",3.0625, 965707680,[152.15,153.20]),
 ("IQ3_S",  3.4375,1083180768,[140.64,138.91]),
 ("IQ4_XS", 4.25,  1337706208,[169.52,167.63]),
 ("IQ4_NL", 4.5,   1416021728,[158.99,160.74]),
 ("Q4_K",   4.5,   1416021728,[141.14,141.46]),
 ("Q5_K",   5.5,   1729283808,[127.98,127.43]),
 ("Q6_K",   6.5625,2062124768,[120.90,121.65]),
 ("Q8_0",   8.5,   2669070048,[105.37,104.81]),
]
anchor_ref=143.11
anc=[141.14,141.46]; anc_m=st.mean(anc)
norm=anchor_ref/anc_m
print(f"anchor Q4_K measured {anc_m:.2f} tok/s, reference {anchor_ref} -> normalisation x{norm:.4f}")
print(f"{'type':9}{'bpw':>7}{'GiB':>8}{'GB':>8}{'tok/s':>9}{'sd':>7}{'GB/s':>8}{'%peak':>7}{'norm t/s':>10}{'norm GB/s':>10}{'vs Q4_K':>9}")
for n,bpw,sz,s in D:
    ts=st.mean(s); sd=st.stdev(s) if len(s)>1 else 0
    gb=sz/1e9; gbs=gb*ts
    print(f"{n:9}{bpw:7.4g}{sz/2**30:8.3f}{gb:8.4f}{ts:9.2f}{sd:7.2f}{gbs:8.1f}{100*gbs/PEAK:6.1f}%{ts*norm:10.2f}{gbs*norm:10.1f}{ts/anc_m:9.3f}")
print()
print("two-point chord Q2_K -> Q8_0 (bytes per token = file size):")
a=D[0]; z=D[9]
t2=1000/st.mean(a[3]); t8=1000/st.mean(z[3])
print(f"  t(Q2_K)={t2:.3f} ms/token, t(Q8_0)={t8:.3f} ms/token")
chord=(t8-t2)/((z[2]-a[2])/1e9)
print(f"  chord = {chord:.4f} ms/GB -> {1000/chord:.0f} GB/s marginal, i.e. {100*(1000/chord)/PEAK:.0f}% of peak -> ABOVE peak, impossible as traffic")
print()
print("bytes/token ceiling for a target rate (at 100% of 421):")
for target in (300,320,500):
    gb=PEAK/target
    print(f"  {target} tok/s at 100% -> {gb:.4f} GB/token = {gb*8e9/2.5061e9:.2f} bpw")
print()
print("required achieved bandwidth, per scenario:")
for n,bpw,sz,s in D:
    gb=sz/1e9; ts=st.mean(s)*norm
    for tgt in (300,500):
        need=gb*tgt
        print(f"  {n:8} at {tgt}: needs {need:6.1f} GB/s = {100*need/PEAK:5.1f}% of peak (now {100*gb*ts/PEAK:.1f}%, x{need/(gb*ts):.2f})")
    print()
print("Q3_K_T estimate:")
q3=st.mean(D[1][3])*norm
q3g=st.mean(D[1][3])
layout=156.72/143.11
print(f"  Q3_K measured {q3:.1f} tok/s (normalised). layout gain Q4_K_T/Q4_K = {layout:.4f}")
print(f"  (a) ratio transfer:      {q3*layout:.1f} tok/s")
gb3=D[1][2]/1e9
print(f"  (b) GB/s transfer at Q4_K_T efficiency {100*234.0/PEAK:.1f}%: {234.0/gb3:.1f} GB/s-capacity -> {234.0/gb3:.1f} tok/s")
print(f"  300/estimate: {(300/(q3*layout)):.2f}x (a), {(300/(234.0/gb3)):.2f}x (b)")
