"""Sanity check: q_sum_constrained vs exact DP on small groups."""
import sys
sys.path.insert(0, r'bench\qb_implicit')
import numpy as np
import qi_lib as Q

rng = np.random.default_rng(0)
ng, gn = 64, 8
x = rng.uniform(-1, 16, size=(ng, gn))
T = 60.0

q = Q.q_sum_constrained(x, T, 0.0)
print('sums ok:', np.all(q.sum(1) == int(T)))
cost_g = ((q - x) ** 2).sum(1)

# exact DP over sum
def dp_exact(xi, T):
    n = len(xi)
    INF = 1e18
    # f[s] = min cost after k items
    f = np.full((n * 15 + 1,), INF)
    f[0] = 0.0
    for v in xi:
        g = np.full_like(f, INF)
        c = [(v - k) ** 2 for k in range(16)]
        for s in range(f.size):
            if f[s] < INF:
                for k in range(16):
                    t = s + k
                    if t < g.size and f[s] + c[k] < g[t]:
                        g[t] = f[s] + c[k]
        f = g
    return f[int(T)]

bad = 0
for i in range(8):
    e = dp_exact(x[i], T)
    if abs(e - cost_g[i]) > 1e-9:
        bad += 1
        print(f'  MISMATCH row {i}: greedy {cost_g[i]:.6f} vs DP {e:.6f}')
print('rows with mismatch:', bad, '/ 8')

# tol window: |sum-T|<=32*tol
for tol in (0.0, 0.5, 1.0):
    qq = Q.q_sum_constrained(x, T, tol)
    dev = np.abs(qq.sum(1) - T)
    print(f'tol={tol}: max|sum-T|={dev.max()} (window {32*tol}), cost={((qq-x)**2).sum(1).mean():.4f}')
