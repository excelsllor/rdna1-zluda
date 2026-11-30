import numpy as np, ha_lib as H, time
w = H.load("q","model.layers.10.mlp.gate_proj.weight",192)
Xh = H.fwht_block(w,128)
K=w.shape[1]
print("no rot", H.qasym(w,4,4,3)[1])
print("H     ", H.qasym(Xh,4,4,3)[1])
t=time.time(); rels=[]
for sd in range(32):
    d=H.signs(sd,K); p=H.perm(sd,K)
    Y=H.rotate(Xh,d,None); rels.append(H.qasym(Y,4,3,3)[1])
print(f"32 seeds D only: min {min(rels):.6f} max {max(rels):.6f} mean {np.mean(rels):.6f} std {np.std(rels):.6f} ({time.time()-t:.1f}s)")
t=time.time(); rels2=[]
for sd in range(32):
    d=H.signs(sd,K); p=H.perm(sd,K)
    Y=H.rotate(Xh,d,p); rels2.append(H.qasym(Y,4,3,3)[1])
print(f"32 seeds D+P   : min {min(rels2):.6f} max {max(rels2):.6f} mean {np.mean(rels2):.6f} std {np.std(rels2):.6f} ({time.time()-t:.1f}s)")
print("frac3 none", H.frac3(w), "H", H.frac3(Xh))
