"""Starting-point ablation: the TRUST restoration started from the MLP prediction, from the DC-OPF dispatch
with the case voltage set-points, and from a load-independent start (training-mean set-points).
Same splits, test instances and settings as exp11.py. Usage: python start_ablation.py CASE SEED NTEST NTOPO"""
import sys, time, numpy as np, pandas as pd, torch
name, seed, NT, NP = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.argv = ['exp11.py', name, str(seed), NT, NP, '0']
src = open('exp11.py').read().split('# ------------------------------------------------------------------ evaluation')[0]
src = src.replace("vnet = fit(", "vnet = None and fit(").replace("ldnet = fit(", "ldnet = ldnet and None and fit(")
exec(src)
KMAX = {'case30_ieee': 6, 'case118_ieee': 6, 'case300_ieee': 12}[name]
GR = {}
def grid_for(r):
    if r['topo'] == 0: return g0
    if r['line'] not in GR:
        st = np.ones(ppc['branch'].shape[0]); st[r['line']] = 0; GR[r['line']] = Grid(ppc, st)
    return GR[r['line']]
umean = U(tr).mean(0); rows = []
for tag, S_ in (('base', te), ('N-1', tp)):
    for i, r in enumerate(S_):
        g = grid_for(r); Pd, Qd = r['Pd'], r['Qd']; x = np.concatenate([Pd[lb], Qd[lb]])
        with torch.no_grad():
            u_mlp = lo_u + mlp(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0] * span
        u_dc = dcopf_pf(g, Pd, Qd)[0]
        for lab, u0 in (('MLP', u_mlp), ('DC-OPF', u_dc), ('training mean', umean)):
            t = time.perf_counter(); u, V, k, trc = restore_trust(g, Pd, Qd, u0, iters=KMAX); t = 1e3 * (time.perf_counter() - t)
            d = dict(system=name, seed=seed, set=tag, i=i, start=lab, steps=max(len(trc) - 1, 0), t_ms=t, feas3=0, feas4=0, gap=np.nan, maxv0=trc[0] if trc else np.nan)
            if V is not None:
                v, Pg, _ = g.violations(Pd, Qd, u, V); mv = max(v[c] for c in ('vm', 'pg', 'qg', 'sf', 'ang'))
                d.update(feas3=int(mv <= 1e-3), feas4=int(mv <= 1e-4), gap=100 * (g.cost(Pg) - r['f']) / r['f'])
            rows.append(d)
D_ = pd.DataFrame(rows); D_.to_csv(f'../results/start_{name}_s{seed}.csv', index=False)
print(D_.groupby(['set', 'start'])[['feas3', 'feas4', 'gap', 'steps', 't_ms']].agg({'feas3': 'mean', 'feas4': 'mean', 'gap': 'median', 'steps': 'median', 't_ms': 'median'}).round(4).to_string(), flush=True)
