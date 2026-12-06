import statistics as st
PEAK=421.0
D=[("Q2_K",2.625,0.8286553,170.15),("Q3_K",3.4375,1.0831808,167.20),("Q4_K",4.5,1.4160217,141.30),
   ("Q5_K",5.5,1.7292838,127.71),("Q6_K",6.5625,2.0621248,121.28),("Q8_0",8.5,2.6690700,105.09)]
n=len(D); xs=[d[2] for d in D]; ys=[1000/d[3] for d in D]
mx=st.mean(xs); my=st.mean(ys)
b=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
a=my-b*mx
ss_res=sum((y-(a+b*x))**2 for x,y in zip(xs,ys)); ss_tot=sum((y-my)**2 for y in ys)
print(f"K-quant fit t(ms) = {a:.3f} + {b:.4f}*GB   R2={1-ss_res/ss_tot:.4f}   marginal {1000/b:.0f} GB/s")
print(f"  pure-DRAM slope would be {1000/PEAK:.4f} ms/GB ({1/PEAK*1000:.4f})")
print()
for nm,bpw,gb,ts in D:
    t=1000/ts; fragbw=gb*ts
    print(f"  {nm:6} t={t:6.3f} ms  fit={a+b*gb:6.3f}  resid={t-(a+b*gb):+.3f} ms  BW={fragbw:6.1f} GB/s ({100*fragbw/PEAK:4.1f}%)")
print()
# what a 3.5bpw / 2.6bpw model would do under the fit (same 2.506e9 weights)
P=2.5061e9
for bpw in (4.5,3.5,2.6,2.2,2.0):
    gb=P*bpw/8/1e9
    t=a+b*gb
    print(f"  hypothetical {bpw:4.1f} bpw -> {gb:6.4f} GB/token, fit {t:6.3f} ms -> {1000/t:6.1f} tok/s, eff {100*gb/(t/1000)/PEAK:4.1f}%")
