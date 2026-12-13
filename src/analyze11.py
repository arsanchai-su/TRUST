"""Aggregate Paper 11 evaluation files into summary tables and paired bootstrap tests."""
import glob, numpy as np, pandas as pd
RES = '../results'
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{RES}/*_eval.csv'))], ignore_index=True)
df['set'] = np.where(df.topo == 0, 'base', 'N-1')
ORDER = ['DC-OPF+PF', 'DeepOPF-V', 'LD-OPF', 'LD-OPF+PF', 'MLP+PF', 'Gradient restoration', 'Warm-start AC-OPF',
         'TRUST', 'AC-OPF (cold)', 'TRUST w/o cost term', 'TRUST w/o margin', 'TRUST single iteration',
         'TRUST two iterations', 'TRUST (LD predictor)']

def summ(g):
    return pd.Series(dict(n=len(g), pf_ok=100 * g.pf_ok.mean(), feas3=100 * g.feas3.mean(), feas4=100 * g.feas4.mean(),
                          gap_med=g.gap.median(), gap_mean=g.gap.mean(), gap_p95=g.gap.quantile(0.95),
                          absgap_med=g.gap.abs().median(), maxv_med=g.maxv.median(), maxv_p95=g.maxv.quantile(0.95),
                          t_med=g.t_ms.median(), t_p95=g.t_ms.quantile(0.95),
                          iters=g['iters'].mean() if 'iters' in g else np.nan))
S = df.groupby(['system', 'set', 'method']).apply(summ).reset_index()
# speed-up relative to the cold AC-OPF on the same system and set
cold = S[S.method == 'AC-OPF (cold)'].set_index(['system', 'set']).t_med
S['speedup'] = [cold.get((a, b), np.nan) / t for a, b, t in zip(S.system, S.set, S.t_med)]
S['ord'] = S.method.map({m: i for i, m in enumerate(ORDER)})
S = S.sort_values(['system', 'set', 'ord']).drop(columns='ord')
S.to_csv(f'{RES}/summary.csv', index=False)

# per-seed summary for variability
P = df.groupby(['system', 'set', 'method', 'seed']).apply(summ).reset_index()
P.to_csv(f'{RES}/summary_seed.csv', index=False)

# paired bootstrap: TRUST vs each comparator on feasibility rate (same samples)
rng = np.random.default_rng(0); B = 2000; rows = []
key = ['system', 'seed', 'set']
df['sid'] = df['i']
for (sysn, st), g in df.groupby(['system', 'set']):
    tr = g[g.method == 'TRUST'].set_index(['seed', 'sid'])
    for m in ORDER:
        if m in ('TRUST', 'AC-OPF (cold)'): continue
        o = g[g.method == m].set_index(['seed', 'sid'])
        if len(o) == 0: continue
        # align on samples evaluated by both (some baselines run on a subset)
        common = tr.index.intersection(o.index)
        a = tr.loc[common, 'feas3'].values.astype(float); b = o.loc[common, 'feas3'].values.astype(float)
        d = a - b; bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); p = max(p, 1 / B)
        rows.append(dict(system=sysn, set=st, comparison=f'TRUST vs {m}', n=len(d), diff=100 * d.mean(),
                         lo=100 * np.quantile(bs, 0.025), hi=100 * np.quantile(bs, 0.975), p=p))
BT = pd.DataFrame(rows)
if len(BT):
    from statsmodels.stats.multitest import multipletests
    MAINC = ['TRUST vs ' + m for m in ORDER[:7]]
    BT['p_holm'] = np.nan
    for _, g in BT.groupby(['system', 'set']):
        g = g[g.comparison.isin(MAINC)]                     # Holm over the seven comparators within a case and topology set
        BT.loc[g.index, 'p_holm'] = multipletests(g.p, method='holm')[1]
BT.to_csv(f'{RES}/bootstrap.csv', index=False)
print(S[S.method.isin(ORDER[:9])][['system', 'set', 'method', 'n', 'feas3', 'feas4', 'gap_med', 'maxv_med', 't_med', 'speedup']].round(4).to_string())
