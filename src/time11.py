"""Run-time breakdown of TRUST and predictor accuracy (seed 0)."""
import sys, numpy as np, torch, pandas as pd, time
name = sys.argv[1]; NS = int(sys.argv[2])
sys.argv = ['exp11.py', name, '0', '400', '1', '0']
src = open('exp11.py').read().split('# ------------------------------------------------------------------ evaluation')[0]
src = src.replace("vnet = fit(", "vnet = None and fit(").replace("ldnet = fit(", "ldnet = ldnet and None and fit(")
exec(src)
import osqp, scipy.sparse as sp
def pred(x):
    with torch.no_grad(): return lo_u + mlp(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0] * span
# predictor accuracy on test samples
U_hat = np.stack([pred(np.concatenate([r['Pd'][lb], r['Qd'][lb]])) for r in te]); U_true = U(te); ngn = len(g0.gnr)
predq = dict(system=name, mae_Pg_MW=np.abs(U_hat[:, :ngn] - U_true[:, :ngn]).mean() * g0.base, mae_Vm=np.abs(U_hat[:, ngn:] - U_true[:, ngn:]).mean(),
             max_Vm=np.abs(U_hat[:, ngn:] - U_true[:, ngn:]).max(), n=len(te), nparams=sum(p.numel() for p in mlp.parameters()))
rows = []
for r in te[:NS]:
    Pd, Qd = r['Pd'], r['Qd']; x = np.concatenate([Pd[lb], Qd[lb]])
    t = time.perf_counter(); u = np.clip(pred(x), lo_u, hi_u); tnn = time.perf_counter() - t
    t = time.perf_counter(); V = g0.pf(Pd, Qd, u); tpf = time.perf_counter() - t
    t = time.perf_counter(); y, G, lo, hi, dc = g0.sens(Pd, Qd, u, V); tse = time.perf_counter() - t
    rng_ = np.where(np.isfinite(lo), hi - lo, np.abs(hi)); scale = np.concatenate([np.full(ngn, 0.05), np.full(len(g0.vb), 0.01)])
    A = sp.vstack([sp.csc_matrix(G * scale[None]), sp.eye(g0.nu, format='csc')]).tocsc()
    l = np.concatenate([np.maximum(np.where(np.isfinite(lo), lo + 2e-4 * rng_, -np.inf) - y, -1e20), (lo_u - u) / scale])
    uu = np.concatenate([np.minimum(hi - 2e-4 * rng_ - y, 1e20), (hi_u - u) / scale])
    t = time.perf_counter(); pr = osqp.OSQP(); pr.setup(sp.eye(g0.nu, format='csc'), dc * scale / abs(g0.cost(g0.outputs(Pd, Qd, u, V)[0])) * 100, A, l, uu, verbose=False, eps_abs=1e-7, eps_rel=1e-7, max_iter=4000, polish=True); pr.solve(); tqp = time.perf_counter() - t
    t = time.perf_counter(); g0.opf(Pd, Qd); topf = time.perf_counter() - t
    rows.append(dict(system=name, nn=1e3 * tnn, pf=1e3 * tpf, sens=1e3 * tse, qp=1e3 * tqp, opf=1e3 * topf, rows=G.shape[0], nu=g0.nu))
B = pd.DataFrame(rows).median(numeric_only=True).to_dict(); B['system'] = name
import os
for f, d in [('../results/breakdown.csv', B), ('../results/predq.csv', predq)]:
    df = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    df = pd.concat([df[df.system != name] if len(df) else df, pd.DataFrame([d])]); df.to_csv(f, index=False)
print(B, predq)
