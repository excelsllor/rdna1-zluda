import numpy as np, ha_lib as H, time
w = H.load("q","model.layers.10.mlp.gate_proj.weight",256)
Wg=w.reshape(-1,32)
qmax=15.0
lo,hi=Wg.min(1),Wg.max(1); wm=Wg.mean(1)
for sc in (1.0,0.95,0.9,0.85,0.8,0.75,0.7):
  for it in (4,6):
    s=((hi-lo)/qmax*sc).astype(np.float32); s=np.where(s>0,s,np.float32(1e-8)); b=lo.copy()
    for _ in range(it):
        q=np.rint((Wg-b[:,None])/s[:,None]); np.clip(q,0,qmax,out=q)
        qm=q.mean(1); dq=q-qm[:,None]
        den=(dq*dq).sum(1)
        s=np.where(den>0,(dq*(Wg-wm[:,None])).sum(1)/np.maximum(den,1e-30),s).astype(np.float32)
        np.maximum(s,1e-9,out=s); b=(wm-s*qm).astype(np.float32)
    q=np.rint((Wg-b[:,None])/s[:,None]); np.clip(q,0,qmax,out=q)
    sd=s.astype(np.float16).astype(np.float32); bd=b.astype(np.float16).astype(np.float32)
    rec=q*sd[:,None]+bd[:,None]; rel=np.sqrt(((Wg-rec)**2).sum()/(Wg**2).sum())
    print(f"sc={sc} it={it}: {rel:.6f}")
