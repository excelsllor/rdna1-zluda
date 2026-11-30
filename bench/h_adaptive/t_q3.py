import numpy as np, ha_lib as H, qb_lib as Q, fcommon as F
w = H.load("q","model.layers.10.mlp.gate_proj.weight",256)
wg = np.ascontiguousarray(w.reshape(-1,32)).astype(np.float64); mu=7.5
den=(wg**2).sum()
def enc(s,c,s_bits=6,c_bits=6,sb=8):
    sd,bs=H._enc_codes(s,s_bits,sb,False); sd=np.maximum(sd,1e-9)
    cd,bc=H._enc_codes(c,c_bits,sb,True)
    return sd, cd-sd*mu
def rel(sd,beff):
    q=np.clip(np.rint((wg-beff[:,None])/sd[:,None]),0,15)
    rec=q*sd[:,None]+beff[:,None]
    return float(np.sqrt(((wg-rec)**2).sum()/den))
s,b=Q.fit_sb(wg.astype(np.float32)); s=np.maximum(s,1e-12); c=b+mu*s
for it in range(3):
    q=np.clip(np.rint((wg-c[:,None])/s[:,None]+mu),0,15); s,c=H._lsq_sc(wg,q-mu); s=np.maximum(s,1e-12)
print("A fit_sb+3it cont:", rel(*enc(s,c)))
s,b=Q.fit_sb(wg.astype(np.float32)); s=np.maximum(s,1e-12); c=b+mu*s
for it in range(3):
    sd,beff=enc(s,c); q=np.clip(np.rint((wg-beff[:,None])/sd[:,None]),0,15); s,c=H._lsq_sc(wg,q-mu); s=np.maximum(s,1e-12)
print("C fit_sb+3ref  :", rel(*enc(s,c)))
_,_,s0,b0,q,_,_=H.qasym(w,4,iters=6,starts=3); s=np.maximum(s0.astype(float),1e-12); c=b0+mu*s
for it in range(3):
    sd,beff=enc(s,c); q=np.clip(np.rint((wg-beff[:,None])/sd[:,None]),0,15); s,c=H._lsq_sc(wg,q-mu); s=np.maximum(s,1e-12)
print("B qasym6+3ref  :", rel(*enc(s,c)))
sh=F.fit_sym_half(wg.astype(np.float32),4); sd,_=H._enc_codes(sh,6,8,False); sd=np.maximum(sd,1e-9)
print("nocent symhalf :", rel(sd, -sd*mu), "bpw 4.25")
print("pure 4bit      :", H.qasym(w,4,4,3)[1])
