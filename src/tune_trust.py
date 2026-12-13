"""Validation-only check of TRUST design variants (no test data used)."""
import sys, numpy as np, torch, pandas as pd
name = sys.argv[1]; NV = int(sys.argv[2])
sys.argv = ['exp11.py', name, '0', '1', '1', '0']
src = open('exp11.py').read().split('# ------------------------------------------------------------------ evaluation')[0]
src = src.replace("vnet = fit(", "vnet = None and fit(").replace("ldnet = fit(", "ldnet = ldnet and None and fit(")
exec(src)
VAR = {'v2 (6 it)': dict(), 'v2 eps1e-5 nopolish': dict(qp_eps=1e-5, polish=False), '12 it eps1e-5 nopolish': dict(iters=12, qp_eps=1e-5, polish=False),
       '12 it': dict(iters=12)}
RES_ = []
for r in va[:NV]:
    x = np.concatenate([r['Pd'][lb], r['Qd'][lb]])
    with torch.no_grad(): u0 = lo_u + mlp(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0] * span
    for k, kw in VAR.items():
        t = time.perf_counter(); u, V, it, tr_ = restore_trust(g0, r['Pd'], r['Qd'], u0, **kw); tt = time.perf_counter() - t
        mv, c = (np.nan, np.nan) if V is None else (lambda v: (max(v[0][q] for q in ('vm','pg','qg','sf','ang')), g0.cost(v[1])))(g0.violations(r['Pd'], r['Qd'], u, V))
        RES_.append(dict(var=k, feas=int(mv <= 1e-3), feas4=int(mv <= 1e-4), gap=100 * (c - r['f']) / r['f'], t=1e3 * tt, it=it))
print(len(va)); print(pd.DataFrame(RES_).groupby('var').agg(feas=('feas', 'mean'), feas4=('feas4', 'mean'), gap=('gap', 'median'), t=('t', 'median'), it=('it', 'mean')).round(4))
