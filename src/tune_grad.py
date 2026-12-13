"""Tune the step size of the gradient-restoration baseline on validation samples (not test)."""
import sys, numpy as np, torch
sys.argv = ['exp11.py', sys.argv[1], '0', '1', '1', '0']
src = open('exp11.py').read().split('# ------------------------------------------------------------------ evaluation')[0]
src = src.replace("vnet = fit(", "vnet = None and fit(").replace("ldnet = fit(", "ldnet = ldnet and None and fit(")
exec(src)
import pandas as pd
def pred(x):
    with torch.no_grad():
        return lo_u + mlp(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0] * span
res = []
for lr in [1.0, 10.0, 100.0, 1000.0]:
    for r in va[:25]:
        x = np.concatenate([r['Pd'][lb], r['Qd'][lb]]); u0 = pred(x)
        t = time.perf_counter(); u, V, k = restore_grad(g0, r['Pd'], r['Qd'], u0, steps=100, lr=lr)
        tt = time.perf_counter() - t
        if V is None: res.append(dict(lr=lr, feas=0, t=tt, k=k)); continue
        v, Pg, _ = g0.violations(r['Pd'], r['Qd'], u, V); mv = max(v[c] for c in ('vm', 'pg', 'qg', 'sf', 'ang'))
        res.append(dict(lr=lr, feas=int(mv <= 1e-3), mv=mv, gap=100 * (g0.cost(Pg) - r['f']) / r['f'], t=tt, k=k))
df = pd.DataFrame(res); print(df.groupby('lr').agg(feas=('feas', 'mean'), mv=('mv', 'median'), gap=('gap', 'median'), t=('t', 'median'), k=('k', 'median')))
