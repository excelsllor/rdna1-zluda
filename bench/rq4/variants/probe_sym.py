import numpy as np, sys
sys.path.insert(0,r"D:\Ai_Progs\Zluda\bench\rq4")
sys.path.insert(0,r"D:\Ai_Progs\Zluda\bench\rq4\variants")
import rq4_requant as R
from pathlib import Path
import acc_variants as A
srcs,_ = R.open_gguf(Path(A.GGUF)); by={t.name:t for t in srcs}
for nm in ("token_embd.weight","blk.10.ffn_down.weight"):
    w,q0,s0,b0 = A.gemma_groups(by[nm],24)
    amax=np.abs(w).max(1); rms=np.sqrt((w**2).mean(1))
    k=amax/np.maximum(rms,1e-12)
    print(f"{nm}: max/rms median {np.median(k):.2f} p90 {np.percentile(k,90):.2f} max {k.max():.1f}; frac>3: {np.mean(k>3)*100:.1f}% frac>4: {np.mean(k>4)*100:.1f}%")
    # symmetric brute force with wide s scan + LSQ
    best=np.full(len(w),np.inf); bs=np.zeros(len(w))
    for c in np.linspace(0.25,1.3,53):
        s=amax/7.5*c
        for _ in range(3):
            q=np.clip(np.rint(w/s[:,None])+8.0,0,15); d=q-8.0
            den=(d*d).sum(1)
            s=np.where(den>0,(d*w).sum(1)/np.maximum(den,1e-30),s)
            s=np.abs(s)+1e-12
        q=np.clip(np.rint(w/s[:,None])+8.0,0,15)
        e=((w-((q-8)*s[:,None]))**2).sum(1)
        m=e<best; best=np.where(m,e,best); bs=np.where(m,s,bs)
    print("   sym brute(wide) %.4f   [current fit_sym %.4f]"%(np.sqrt(best.sum()/(w.astype(np.float64)**2).sum()), A.rel(w,A.req_sym(w,A.m_sym_fp16(A.fit_sym(w))[0])[1])))
    # asymmetric with same wide freedom
    lo=w.min(1); hi=w.max(1); rg=np.maximum(hi-lo,1e-9)
    best=np.full(len(w),np.inf)
    for c in np.linspace(0.25,1.2,39):
        s=rg/15*c; b=lo.copy()
        for _ in range(3):
            q=np.clip(np.rint((w-b[:,None])/s[:,None]),0,15)
            qm=q.mean(1); wm=w.mean(1); dq=q-qm[:,None]
            den=(dq*dq).sum(1)
            s=np.where(den>0,(dq*(w-wm[:,None])).sum(1)/np.maximum(den,1e-30),s); s=np.abs(s)+1e-12
            b=wm-s*qm
        q=np.clip(np.rint((w-b[:,None])/s[:,None]),0,15)
        e=((w-(q*s[:,None]+b[:,None]))**2).sum(1)
        best=np.minimum(best,e)
    print("   asym brute(wide) %.4f"%np.sqrt(best.sum()/(w.astype(np.float64)**2).sum()))
    # symmetric with one fp16 outlier per 32 (RQ4-O mechanism)
    idx=np.argmax(np.abs(w),1); mask=np.ones_like(w,bool); mask[np.arange(len(w)),idx]=False
    wm_=np.where(mask,w,0.0); am=np.abs(wm_).max(1)
    best=np.full(len(w),np.inf)
    for c in np.linspace(0.25,1.3,53):
        s=am/7.5*c
        for _ in range(3):
            q=np.clip(np.rint(wm_/s[:,None])+8.0,0,15); d=q-8.0; den=(d*d).sum(1)
            s=np.where(den>0,(d*wm_).sum(1)/np.maximum(den,1e-30),s); s=np.abs(s)+1e-12
        q=np.clip(np.rint(wm_/s[:,None])+8.0,0,15)
        rec=(q-8)*s[:,None]; rec[np.arange(len(w)),idx]=w[np.arange(len(w)),idx]
        e=((w-rec)**2).sum(1); best=np.minimum(best,e)
    print("   sym+1outlier/32  %.4f"%np.sqrt(best.sum()/(w.astype(np.float64)**2).sum()))
