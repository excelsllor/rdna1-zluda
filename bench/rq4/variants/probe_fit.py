import numpy as np, sys
sys.path.insert(0,r"D:\Ai_Progs\Zluda\bench\rq4\variants")
from acc_variants import fit_asym, fit_sym, req_asym, req_sym, rel
np.random.seed(1)
# synthetic: Gaussian groups of 32
wg = np.random.randn(20000,32).astype(np.float32)
s,b = fit_asym(wg,4); _,ra = req_asym(wg,s,b,4)
ss = fit_sym(wg); _,rs = req_sym(wg,ss)
print("SYNTH Gaussian: asym %.4f sym %.4f ratio %.2f"%(rel(wg,ra),rel(wg,rs),rel(wg,rs)/rel(wg,ra)))
# brute force asym (s,b) grid
def brute_asym(wg,levels=16):
    best=np.full(len(wg),np.inf); bs=np.zeros(len(wg))
    lo=wg.min(1); hi=wg.max(1); rg=np.maximum(hi-lo,1e-9)
    for k in np.linspace(0.4,1.2,17):
        s=rg/15*k; b=lo.copy()
        for _ in range(3):
            q=np.clip(np.rint((wg-b[:,None])/s[:,None]),0,15)
            qm=q.mean(1); wm=wg.mean(1); dq=q-qm[:,None]
            s=np.where((dq*dq).sum(1)>0,(dq*(wg-wm[:,None])).sum(1)/np.maximum((dq*dq).sum(1),1e-30),s)
            s=np.abs(s)+1e-12; b=wm-s*qm
        q=np.clip(np.rint((wg-b[:,None])/s[:,None]),0,15)
        e=((wg-(q*s[:,None]+b[:,None]))**2).sum(1)
        m=e<best; best=np.where(m,e,best); bs=np.where(m,s,bs)
    return np.sqrt(best.sum()/ (wg.astype(np.float64)**2).sum())
def brute_sym(wg):
    best=np.full(len(wg),np.inf)
    amax=np.abs(wg).max(1)
    for k in np.linspace(0.4,1.4,26):
        s=amax/7.5*k
        q=np.clip(np.rint(wg/s[:,None])+8,0,15)
        e=((wg-((q-8)*s[:,None]))**2).sum(1)
        best=np.minimum(best,e)
    return np.sqrt(best.sum()/(wg.astype(np.float64)**2).sum())
print("SYNTH brute: asym %.4f sym %.4f"%(brute_asym(wg),brute_sym(wg)))
