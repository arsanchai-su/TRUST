"""Paper 11 experiments: train predictors, evaluate restoration methods on base and N-1 test sets."""
import sys, time, json, pickle, numpy as np, pandas as pd, torch, torch.nn as nn
from opflib import *
from proxy import *

name = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NTEST = int(sys.argv[3]) if len(sys.argv) > 3 else 400
NTOPO = int(sys.argv[4]) if len(sys.argv) > 4 else 400
OUT = f'../results/{name}_s{seed}'
import os; os.makedirs('../results', exist_ok=True)

ppc = load_case(name); g0 = Grid(ppc)
R = load_data(name)
base = [r for r in R if r['topo'] == 0]; topo = [r for r in R if r['topo'] > 0]
rng = np.random.default_rng(seed); perm = rng.permutation(len(base))
ntr = int(0.7 * len(base)); nva = int(0.1 * len(base))
tr = [base[i] for i in perm[:ntr]]; va = [base[i] for i in perm[ntr:ntr + nva]]; te = [base[i] for i in perm[ntr + nva:]]
te = te[:NTEST]
tp = [topo[i] for i in rng.permutation(len(topo))[:NTOPO]]
lb = np.where((np.abs(g0.Pd0) > 0) | (np.abs(g0.Qd0) > 0))[0]
X = lambda S: np.hstack([np.stack([r['Pd'][lb] for r in S]), np.stack([r['Qd'][lb] for r in S])])
lo_u, hi_u = g0.u_bounds(); span = np.maximum(hi_u - lo_u, 1e-9)
U = lambda S: np.stack([g0.u_from(r['Pg'], r['Vm']) for r in S])
sx = Scaler(X(tr))
Xtr, Xva = sx(X(tr)), sx(X(va))
Ytr, Yva = (U(tr) - lo_u) / span, (U(va) - lo_u) / span
print(name, 'train', len(tr), 'val', len(va), 'test', len(te), 'topo', len(tp), 'nu', g0.nu, flush=True)

# ------------------------------------------------------------------ predictors
t0 = time.time()
mlp = fit(MLP(Xtr.shape[1], Ytr.shape[1]), Xtr, Ytr, Xva, Yva, epochs=300, seed=seed)
print('mlp trained', round(time.time() - t0), flush=True)

# DeepOPF-V style: predict Vm (all buses) and Va (all non-ref buses); generation recovered from injections
nb = g0.nb; nonref = np.array([b for b in range(nb) if b != g0.ref])
Vlo, Vhi = g0.Vmin, g0.Vmax
def vstate(S):
    Vm = np.stack([r['Vm'] for r in S]); Va = np.stack([r['Va'] - r['Va'][g0.ref] for r in S])
    return np.hstack([(Vm - Vlo) / (Vhi - Vlo), Va[:, nonref]])
Vtr, Vva = vstate(tr), vstate(va)
va_s = Vtr[:, nb:].std(0) + 1e-6; va_m = Vtr[:, nb:].mean(0)
def vnorm(Z): Z = Z.copy(); Z[:, nb:] = (Z[:, nb:] - va_m) / va_s; return Z
class VNet(nn.Module):
    def __init__(s, nin):
        super().__init__(); s.m = MLP(nin, nb + len(nonref), sig=False)
    def forward(s, x):
        z = s.m(x); return torch.cat([torch.sigmoid(z[:, :nb]), z[:, nb:]], 1)
vnet = fit(VNet(Xtr.shape[1]), Xtr, vnorm(Vtr), Xva, vnorm(Vva), epochs=300, seed=seed)
print('deepopf-v trained', round(time.time() - t0), flush=True)

# Lagrangian-dual full-state predictor (controls + voltages) with violation penalties (power balance, limits)
Yb = torch.tensor(g0.Ybus.toarray(), dtype=torch.complex64)
Cg = torch.tensor(g0.Cg.toarray(), dtype=torch.float32)
gnr = torch.tensor(g0.gnr); nvb = len(g0.vb)
lbt = torch.tensor(lb)
Pmax = torch.tensor(g0.Pmax, dtype=torch.float32); Pmin = torch.tensor(g0.Pmin, dtype=torch.float32)
Qmax = torch.tensor(g0.Qmax, dtype=torch.float32); Qmin = torch.tensor(g0.Qmin, dtype=torch.float32)
xm = torch.tensor(sx.m, dtype=torch.float32); xs = torch.tensor(sx.s, dtype=torch.float32)
nl = len(lb)
class LDNet(nn.Module):
    def __init__(s, nin):
        super().__init__(); s.m = MLP(nin, nb + len(nonref) + 2 * g0.ng, sig=False)
    def forward(s, x):
        z = s.m(x)
        Vm = torch.sigmoid(z[:, :nb]); Va = z[:, nb:nb + len(nonref)]
        Pg = torch.sigmoid(z[:, nb + len(nonref):nb + len(nonref) + g0.ng])
        Qg = torch.sigmoid(z[:, nb + len(nonref) + g0.ng:])
        return torch.cat([Vm, Va, Pg, Qg], 1)
def ld_state(S):
    Vs = vstate(S); Vs[:, nb:] = (Vs[:, nb:] - va_m) / va_s
    Pg = np.stack([r['Pg'] for r in S]); Qg = np.stack([r['Qg'] for r in S])
    pg = (Pg - g0.Pmin) / np.maximum(g0.Pmax - g0.Pmin, 1e-9); qg = (Qg - g0.Qmin) / np.maximum(g0.Qmax - g0.Qmin, 1e-9)
    return np.hstack([Vs, np.clip(pg, 0, 1), np.clip(qg, 0, 1)])
LAM = {'eq': 0.1}
def ld_loss(p, y, x):
    mse = ((p - y) ** 2).mean()
    Vm = torch.tensor(Vlo, dtype=torch.float32) + p[:, :nb] * torch.tensor(Vhi - Vlo, dtype=torch.float32)
    Va = torch.zeros(p.shape[0], nb); Va[:, torch.tensor(nonref)] = p[:, nb:nb + len(nonref)] * torch.tensor(va_s, dtype=torch.float32) + torch.tensor(va_m, dtype=torch.float32)
    Pg = Pmin + p[:, nb + len(nonref):nb + len(nonref) + g0.ng] * (Pmax - Pmin)
    Qg = Qmin + p[:, nb + len(nonref) + g0.ng:] * (Qmax - Qmin)
    V = torch.polar(Vm, Va).to(torch.complex64)
    S = V * torch.conj(V @ Yb.T)
    xr = x * xs + xm
    Pd = torch.zeros(p.shape[0], nb); Qd = torch.zeros(p.shape[0], nb)
    Pd[:, lbt] = xr[:, :nl]; Qd[:, lbt] = xr[:, nl:]
    mis = S - torch.complex(Pg @ Cg.T - Pd, Qg @ Cg.T - Qd)
    eq = (mis.real ** 2 + mis.imag ** 2).mean()
    return mse + LAM['eq'] * eq
Ltr, Lva = ld_state(tr), ld_state(va)
ldnet = LDNet(Xtr.shape[1])
for stage in range(3):                                   # dual ascent on the multiplier of the balance penalty
    ldnet = fit(ldnet, Xtr, Ltr, Xva, Lva, epochs=100, seed=seed + stage, loss_fn=ld_loss)
    with torch.no_grad():
        LAM['eq'] *= 10.0
print('ld trained', round(time.time() - t0), flush=True)

# ------------------------------------------------------------------ evaluation
def grid_for(r):
    if r['topo'] == 0: return g0
    if r['line'] not in GR:
        st = np.ones(ppc['branch'].shape[0]); st[r['line']] = 0; GR[r['line']] = Grid(ppc, st)
    return GR[r['line']]
GR = {}

def pred_u(x):
    with torch.no_grad():
        y = mlp(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0]
    return lo_u + y * span

def rec(method, g, r, u, V, t, extra=None):
    d = dict(method=method, topo=r['topo'], t_ms=1e3 * t)
    if V is None:
        d.update(pf_ok=0, feas3=0, feas4=0, gap=np.nan, maxv=np.nan)
    else:
        v, Pg, Qg = g.violations(r['Pd'], r['Qd'], u, V)
        mv = max(v[c] for c in ('vm', 'pg', 'qg', 'sf', 'ang'))
        c = g.cost(Pg)
        d.update(pf_ok=1, maxv=mv, eq=v['eq'], gap=100 * (c - r['f']) / r['f'],
                 feas3=int(mv <= 1e-3 and v['eq'] <= 1e-6), feas4=int(mv <= 1e-4 and v['eq'] <= 1e-6),
                 **{'v_' + k: v[k] for k in ('vm', 'pg', 'qg', 'sf', 'ang')})
    if extra: d.update(extra)
    return d

def state_violation(method, g, r, Vm, Va, Pg, Qg, t):
    """Evaluate a full-state prediction directly (no power flow)."""
    V = Vm * np.exp(1j * Va)
    S = V * np.conj(g.Ybus @ V)
    mis = S - (g.Cg @ Pg - r['Pd']) - 1j * (g.Cg @ Qg - r['Qd'])
    Sf = V[g.f] * np.conj(g.Yf @ V); St = V[g.t] * np.conj(g.Yt @ V)
    lim = g.rate > 0
    mv = max(0, np.max(Vm - g.Vmax), np.max(g.Vmin - Vm), np.max(Pg - g.Pmax), np.max(g.Pmin - Pg),
             np.max(Qg - g.Qmax), np.max(g.Qmin - Qg),
             np.max(np.abs(Sf[lim]) - g.rate[lim]), np.max(np.abs(St[lim]) - g.rate[lim]))
    eq = float(np.max(np.abs(mis)))
    c = g.cost(Pg)
    return dict(method=method, topo=r['topo'], t_ms=1e3 * t, pf_ok=1, maxv=mv, eq=eq, gap=100 * (c - r['f']) / r['f'],
                feas3=int(mv <= 1e-3 and eq <= 1e-6), feas4=int(mv <= 1e-4 and eq <= 1e-6))

rows = []
def run_all(S, tag):
    for i, r in enumerate(S):
        n0 = len(rows)
        g = grid_for(r); Pd, Qd = r['Pd'], r['Qd']
        x = np.concatenate([Pd[lb], Qd[lb]])
        # MLP prediction
        t = time.perf_counter(); u0 = pred_u(x); tnn = time.perf_counter() - t
        # (1) DC-OPF + AC PF
        u, V, tdc, ok = dcopf_pf(g, Pd, Qd); rows.append(rec('DC-OPF+PF', g, r, u, V, tdc))
        # (2) DeepOPF-V
        t = time.perf_counter()
        with torch.no_grad():
            z = vnet(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0]
        Vm = Vlo + z[:nb] * (Vhi - Vlo); Va = np.zeros(nb); Va[nonref] = z[nb:] * va_s + va_m
        V = Vm * np.exp(1j * Va); Sinj = V * np.conj(g.Ybus @ V)
        Pg = np.zeros(g.ng); Qg = np.zeros(g.ng)
        for b in g.vb:
            gs = np.where(g.gbus == b)[0]; Pg[gs] = (Sinj[b].real + Pd[b]) / len(gs); Qg[gs] = (Sinj[b].imag + Qd[b]) / len(gs)
        rows.append(state_violation('DeepOPF-V', g, r, Vm, Va, Pg, Qg, time.perf_counter() - t))
        # (3) Lagrangian-dual full state, raw and + PF
        t = time.perf_counter()
        with torch.no_grad():
            z = ldnet(torch.tensor(sx(x[None]), dtype=torch.float32)).numpy()[0]
        Vm = Vlo + z[:nb] * (Vhi - Vlo); Va = np.zeros(nb); Va[nonref] = z[nb:nb + len(nonref)] * va_s + va_m
        Pg = g0.Pmin + z[nb + len(nonref):nb + len(nonref) + g0.ng] * (g0.Pmax - g0.Pmin)
        Qg = g0.Qmin + z[nb + len(nonref) + g0.ng:] * (g0.Qmax - g0.Qmin)
        tld = time.perf_counter() - t
        rows.append(state_violation('LD-OPF', g, r, Vm, Va, Pg, Qg, tld))
        uld = g.u_from(Pg, Vm)
        t = time.perf_counter(); V = g.pf(Pd, Qd, uld); rows.append(rec('LD-OPF+PF', g, r, uld, V, tld + time.perf_counter() - t))
        # (4) MLP + PF
        t = time.perf_counter(); V = g.pf(Pd, Qd, np.clip(u0, lo_u, hi_u)); tpf = time.perf_counter() - t
        rows.append(rec('MLP+PF', g, r, np.clip(u0, lo_u, hi_u), V, tnn + tpf))
        # (5) DC3-style gradient restoration
        if i % GRAD_EVERY == 0:
            t = time.perf_counter(); u, V, k = restore_grad(g, Pd, Qd, u0, steps=GRAD_STEPS, lr=GRAD_LR)
            rows.append(rec('Gradient restoration', g, r, u, V, tnn + time.perf_counter() - t, dict(iters=k)))
        # (6) TRUST
        t = time.perf_counter(); u, V, k, tr_ = restore_trust(g, Pd, Qd, u0, iters=KMAX); tt = time.perf_counter() - t
        rows.append(rec('TRUST', g, r, u, V, tnn + tt, dict(iters=k, trace=';'.join(f'{z:.3e}' for z in tr_))))
        # ablations
        for lab, kw in ABL.items():
            kw = dict(dict(iters=KMAX), **kw)
            t = time.perf_counter(); u, V, k, _ = restore_trust(g, Pd, Qd, u0, **kw)
            rows.append(rec(lab, g, r, u, V, tnn + time.perf_counter() - t, dict(iters=k)))
        if name != 'case300_ieee':
            t = time.perf_counter(); u, V, k, _ = restore_trust(g, Pd, Qd, uld, iters=KMAX)
            rows.append(rec('TRUST (LD predictor)', g, r, u, V, tld + time.perf_counter() - t, dict(iters=k)))
        # (7) warm-started AC-OPF from the MLP + PF point, and cold AC-OPF timing
        if WARM_EVERY and i % WARM_EVERY == 0:
            V = g.pf(Pd, Qd, np.clip(u0, lo_u, hi_u))
            if V is not None:
                Pg, Qg, _, _ = g.outputs(Pd, Qd, np.clip(u0, lo_u, hi_u), V)
                w = opf_warm(g, Pd, Qd, Pg, Qg, V)
                rows.append(dict(method='Warm-start AC-OPF', topo=r['topo'], t_ms=1e3 * (w['t'] + tnn + tpf), pf_ok=int(w['ok']),
                                 feas3=int(w['ok']), feas4=int(w['ok']), gap=100 * (w['f'] - r['f']) / r['f'], maxv=0.0 if w['ok'] else np.nan))
            c = g.opf(Pd, Qd)
            rows.append(dict(method='AC-OPF (cold)', topo=r['topo'], t_ms=1e3 * c['t'], pf_ok=int(c['ok']), feas3=int(c['ok']),
                             feas4=int(c['ok']), gap=100 * (c['f'] - r['f']) / r['f'], maxv=0.0 if c['ok'] else np.nan))
        for d in rows[n0:]:
            d['i'] = i; d['tag'] = tag; d['alpha'] = r['alpha']; d['line'] = r['line']
        if (i + 1) % 50 == 0:
            print(tag, i + 1, round(time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv(OUT + '_eval_partial.csv', index=False)

GRAD_STEPS = 100
GRAD_LR = {'case30_ieee': 10.0, 'case118_ieee': 100.0, 'case300_ieee': 100.0}[name]   # tuned on validation samples
GRAD_EVERY = int(sys.argv[6]) if len(sys.argv) > 6 else 2
ABL = {'TRUST w/o cost term': dict(wcost=0.0), 'TRUST single iteration': dict(iters=1),
       'TRUST w/o margin': dict(margin=0.0), 'TRUST two iterations': dict(iters=2),
       'TRUST w/o step acceptance': dict(accept=False), 'TRUST active band 5%': dict(band=0.05)}
KMAX = {'case30_ieee': 6, 'case118_ieee': 6, 'case300_ieee': 12}[name]       # iteration cap, chosen on validation samples
if name == 'case300_ieee':                      # reduced ablation set for the largest case (run time)
    ABL = {}
WARM_EVERY = int(sys.argv[5]) if len(sys.argv) > 5 else 4
run_all(te, 'base'); run_all(tp, 'topo')
df = pd.DataFrame(rows); df['system'] = name; df['seed'] = seed
df.to_csv(OUT + '_eval.csv', index=False)
print(df.groupby(['topo' if False else 'method']).agg(feas3=('feas3', 'mean'), gap=('gap', 'median'), t=('t_ms', 'median')).round(4))
