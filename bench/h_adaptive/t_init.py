import numpy as np, ha_lib as H, qb_lib as Q
w = H.load("q","model.layers.10.mlp.gate_proj.weight",256)
wg = np.ascontiguousarray(w.reshape(-1,32))
# qb_lib init
s0,b0 = Q.fit_sb(wg.astype(np.float32))
import fcommon as F
s1 = F.fit_asym(wg,4)[0]
print("qb s", s0[:3], "fcommon s", s1[:3], "ratio", (s0/s1)[:5])
# my init
_,s2,b2,q2 = H._fit_asym1(wg.astype(np.float32),4,2)
print("mine s", s2[:3])
# 0 iterations, qb-like path
mu=7.5
for name,s,c in (("qb",s0,b0+7.5*s0),("mine",s2,b2+7.5*s2)):
    sd,_=H._enc_codes(s,6,8,False); sd=np.maximum(sd,1e-9)
    cd,_=H._enc_codes(c,6,8,True)
    beff=cd-sd*mu
    q=np.clip(np.rint((wg-beff[:,None])/sd[:,None]),0,15)
    rec=q*sd[:,None]+beff[:,None]
    num=((wg-rec)**2).sum(); den=(wg**2).sum()
    print(name,"0-iter rel",np.sqrt(num/den))
# full qb_lib
r=Q.run_scheme(wg,bits_s=6,bits_b=6,center=7.5,q_recompute=True,b_mag=False)
print("qb_lib rel", r["rel"])
# qb init + my iterations
mu=7.5
s,c=s0.copy(),b0+7.5*s0
for it in range(3):
    d=q2-mu
    q=np.clip(np.rint((wg-c[:,None])/s[:,None]+mu),0,15)
    d=q-mu
    s,c=H._lsq_sc(wg,d)
    s=np.maximum(s,1e-12)
sd,_=H._enc_codes(s,6,8,False); sd=np.maximum(sd,1e-9)
cd,_=H._enc_codes(c,6,8,True); beff=cd-sd*mu
q=np.clip(np.rint((wg-beff[:,None])/sd[:,None]),0,15)
rec=q*sd[:,None]+beff[:,None]
print("qb-init + 3 ls iters rel",np.sqrt(((wg-rec)**2).sum()/(wg**2).sum()))
