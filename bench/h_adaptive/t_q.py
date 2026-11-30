import numpy as np, ha_lib as H, time
w = H.load("q","model.layers.10.mlp.gate_proj.weight",256)
wg = np.ascontiguousarray(w.reshape(-1,32))
t=time.time(); r=H.q_center(wg, mode="shared", s_bits=6); print(f"shared rel {r['rel']:.5e} bpw {r['bpw']:.4f}  {time.time()-t:.2f}s")
t=time.time(); r=H.q_center(wg,mode="code6",mu_mode=7.5); print(f"code6  rel {r['rel']:.5e} bpw {r['bpw']:.4f}  {time.time()-t:.2f}s")
t=time.time(); r=H.q_center(wg,mode="mean",mu_mode="mean"); print(f"mean   rel {r['rel']:.5e} bpw {r['bpw']:.4f}  {time.time()-t:.2f}s")
t=time.time(); r=H.q_center(wg,mode="cb",s_bits=8,n_weights=w.size); print(f"cb16 s8 rel {r['rel']:.5e} bpw {r['bpw']:.4f}  {time.time()-t:.2f}s")
r=H.q_center(wg,mode="cb",s_bits=7,n_weights=w.size); print(f"cb16 s7 rel {r['rel']:.5e} bpw {r['bpw']:.4f}")
r=H.q_center(wg,mode="shared",s_bits=9); print(f"shared s9 rel {r['rel']:.5e} bpw {r['bpw']:.4f}")
