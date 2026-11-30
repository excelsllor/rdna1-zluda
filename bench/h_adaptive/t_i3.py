import numpy as np, ha_lib as H
w = H.load("q","model.layers.10.mlp.gate_proj.weight",384)
X = H.fwht_block(w,128)
Xg = np.ascontiguousarray(X.reshape(-1,32))
for st,it in ((3,6),(3,8)):
    r=H.qasym(X,3,it,st); print(f"pure 3bit free s,b starts={st} it={it}: {r[1]:.5f}")
print("pure 4bit free s,b:", H.qasym(X,4,4,3)[1])
r4=H.q_center(Xg,bits=4,mode="code6",mu_mode=7.5,s_bits=6,c_bits=6)
r3=H.q_center(Xg,bits=3,mode="code6",mu_mode=3.5,s_bits=6,c_bits=6)
print("q_center 4bit:",r4["rel"],"3bit:",r3["rel"])
# init from 4-bit fit scaled
r3b=H.q_center(Xg,bits=3,mode="code6",mu_mode=3.5,s_bits=6,c_bits=6,iters=8)
print("q_center 3bit iters=8:",r3b["rel"])
# what does the 3-bit metadata do at G16?
print("ratio sse3/sse4 median", np.median(r3["sse"]/r4["sse"]))
