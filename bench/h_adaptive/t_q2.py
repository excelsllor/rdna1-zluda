import numpy as np, ha_lib as H
w = H.load("q","model.layers.10.mlp.gate_proj.weight",256)
wg = np.ascontiguousarray(w.reshape(-1,32))
for lab,kw in (("code6 4b",dict(bits=4,mode="code6",mu_mode=7.5)),
               ("mean 4b",dict(bits=4,mode="mean",mu_mode="mean")),
               ("shared 4b",dict(bits=4,mode="shared",s_bits=6)),
               ("cb 4b s8",dict(bits=4,mode="cb",s_bits=8,n_weights=w.size)),
               ("code6 3b",dict(bits=3,mode="code6",mu_mode=3.5)),
               ("nocent 4b s8",dict(bits=4,mode="nocent",mu_mode=7.5,s_bits=8))):
    r=H.q_center(wg,**kw); print(f"{lab:14s} rel {r['rel']:.6f} bpw {r['bpw']:.4f}")
print("pure 3bit", H.qasym(w,3,6,3)[1], " pure 4bit", H.qasym(w,4,4,3)[1])
