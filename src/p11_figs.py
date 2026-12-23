"""Figures for Paper 11 (IEEE Access style, 700 dpi). Usage: python p11_figs.py OUTDIR"""
import os, sys, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'TeX Gyre Termes', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#d9d9d9', 'grid.linewidth': 0.4,
                     'legend.frameon': True, 'legend.framealpha': 1.0, 'legend.edgecolor': '#999999', 'savefig.dpi': 700, 'savefig.bbox': 'tight',
                     'axes.linewidth': 0.6})
NAVY, BLUE, CYAN, PALE, ORANGE = '#A3195B', '#6C4AB6', '#F5932E', '#45A5E5', '#E8A200'       # TRUST, warm start, gradient, MLP, N-1 accent
MC = {'DC-OPF+PF': '#E0AC00', 'DeepOPF-V': '#8C6D62', 'LD-OPF': '#9AA5B1', 'LD-OPF+PF': '#1F4E9E', 'MLP+PF': PALE, 'Gradient restoration': CYAN,
      'Warm-start AC-OPF': BLUE, 'TRUST': NAVY, 'AC-OPF (cold)': '#4A4A4A'}
CC = ['#3D348B', '#2EA7C9', '#F2745F']                        # 30-, 118- and 300-bus case
LS = {'DC-OPF+PF': (0, (6, 1.5)), 'MLP+PF': (0, (1.2, 1.2)), 'LD-OPF+PF': (0, (4, 1.5, 1, 1.5)), 'Gradient restoration': (0, (3, 1.5)), 'TRUST': '-'}
SYS = ['case30_ieee', 'case118_ieee', 'case300_ieee']; SN = {'case30_ieee': '30-bus', 'case118_ieee': '118-bus', 'case300_ieee': '300-bus'}
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('../results/*_eval.csv'))], ignore_index=True)
D['set'] = np.where(D.topo == 0, 'base', 'N-1')
SYS = [s for s in SYS if s in set(D.system)]
LAB = {'DC-OPF+PF': 'DC-OPF + PF', 'LD-OPF': 'LD network', 'LD-OPF+PF': 'LD network + PF', 'MLP+PF': 'MLP + PF',
       'Warm-start AC-OPF': 'Warm-started AC-OPF', 'AC-OPF (cold)': 'AC-OPF (reference)'}
lb_ = lambda m: LAB.get(m, m)
def load_raw(name):
    one = f'../data/{name}.npy'                             # the 300-bus file may be stored in parts
    parts = [one] if os.path.exists(one) else sorted(glob.glob(f'../data/{name}_part*.npy'))
    return [r for p in parts for r in np.load(p, allow_pickle=True)]
def save700(fig, path, width):
    """Save so that the file has exactly 700 dpi at its printed width in the paper (7.0 in, or 3.4 in for one column)."""
    import io; from PIL import Image
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()); w = bb.width + 2 * plt.rcParams['savefig.pad_inches']
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=700 * width / w); b.seek(0); im = Image.open(b).convert('RGB')
    W = round(700 * width)
    if im.width != W: im = im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
    im.save(path, dpi=(700, 700))
NUM = {'data': 'Fig2', 'groups': 'Fig3', 'viol': 'Fig4', 'topo': 'Fig5', 'gap': 'Fig6', 'alpha': 'Fig7', 'conv': 'Fig8', 'iters': 'Fig9',
       'pareto': 'Fig10', 'feas': 'Extra', 'ablation': 'Extra'}     # 'Extra': not in the manuscript (same data as Tables VI, VII and XI)
def save(fig, n):
    k = n[4:-4]; save700(fig, f'{OUT}/{NUM[k]}_{k}.png', 3.4 if k == 'iters' else 7.0); plt.close(fig); print(NUM[k], k)

# ---------------------------------------------------------------- data: feasible fraction vs load factor
# Methods: fig_data.png
# 1. Reference AC-OPF (PIPS) solved for every sampled load; samples binned by global load factor.
# 2. (a) share of samples with a converged (feasible) reference solution; (b) reference solve time of converged samples.
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
cols = CC; mks = ['o', 's', '^']
for s, c, mk in zip(['case30_ieee', 'case118_ieee', 'case300_ieee'], cols, mks):
    R = load_raw(s)
    a = np.array([r['alpha'] for r in R if r['topo'] == 0]); ok = np.array([r['ok'] for r in R if r['topo'] == 0])
    bins = np.arange(0.85, 1.151, 0.025); mid = (bins[:-1] + bins[1:]) / 2
    fr = [ok[(a >= lo) & (a < hi)].mean() * 100 if ((a >= lo) & (a < hi)).sum() else np.nan for lo, hi in zip(bins[:-1], bins[1:])]
    ax[0].plot(mid, fr, '-', marker=mk, color=c, ms=3.5, lw=1.3, label=SN[s])
    t = np.array([r['t'] for r in R if r['ok']]) * 1e3
    ax[1].hist(np.log10(t), bins=40, color=c, alpha=0.75, label=SN[s])
ax[0].set_xlabel('Global load factor α'); ax[0].set_ylabel('Samples with feasible\nAC-OPF (%)'); ax[0].set_ylim(-5, 112)
ax[0].legend(loc='lower left', bbox_to_anchor=(0.0, 0.08)); ax[0].set_title('(a)', loc='left')
ax[1].set_xlabel('log$_{10}$ reference solve time (ms)'); ax[1].set_ylabel('Samples'); ax[1].legend(loc='upper right'); ax[1].set_title('(b)', loc='left')
save(fig, 'fig_data.png')

# ---------------------------------------------------------------- feasibility rates
# Methods: fig_feas.png
# 1. Share of test samples whose restored solution satisfies all limits within 1e-3 p.u. and power balance within 1e-6 p.u.
# 2. Pooled over training seeds; base topology (top) and unseen N-1 topologies (bottom).
MAIN = ['DC-OPF+PF', 'DeepOPF-V', 'LD-OPF', 'LD-OPF+PF', 'MLP+PF', 'Gradient restoration', 'Warm-start AC-OPF', 'TRUST']
fig, axs = plt.subplots(2, 1, figsize=(7.1, 3.9), sharex=True)
w = 0.105
for ax, st in zip(axs, ['base', 'N-1']):
    for j, m in enumerate(MAIN):
        v = [100 * D[(D.system == s) & (D.set == st) & (D.method == m)].feas3.mean() for s in SYS]
        ax.bar(np.arange(len(SYS)) + (j - 3.5) * w, v, w * 0.92, color=MC[m], edgecolor='black', lw=0.3, label=lb_(m))
        for i_, v_ in enumerate(v):
            if v_ < 0.5: ax.text(i_ + (j - 3.5) * w, 1.5, '0', ha='center', va='bottom', fontsize=5.5)
    ax.set_ylabel(f'Feasible (%), {st}'); ax.set_ylim(0, 105)
axs[1].set_xticks(range(len(SYS))); axs[1].set_xticklabels([SN[s] for s in SYS])
axs[0].legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.02), frameon=True)
save(fig, 'fig_feas.png')

# ---------------------------------------------------------------- violation CDF
# Methods: fig_viol.png
# 1. Maximum inequality violation (p.u.) after each method, base-topology test samples pooled over seeds.
# 2. Empirical cumulative distribution; values below 1e-6 p.u. are shown at 1e-6.
VM = ['DC-OPF+PF', 'MLP+PF', 'LD-OPF+PF', 'Gradient restoration', 'TRUST']
fig, axs = plt.subplots(1, len(SYS), figsize=(7.1, 2.3), sharey=True)
for ax, s in zip(np.atleast_1d(axs), SYS):
    for m in VM:
        v = D[(D.system == s) & (D.set == 'base') & (D.method == m)].maxv.dropna().values
        v = np.sort(np.maximum(v, 1e-6)); ax.step(v, np.arange(1, len(v) + 1) / len(v) * 100, where='post', color=MC[m], ls=LS[m], lw=2.0 if m == 'TRUST' else 1.3, label=lb_(m))
    ax.set_xscale('log'); ax.set_xlim(5e-7, 5); ax.axvline(1e-3, color='#7f7f7f', lw=0.8, ls='--')
    ax.set_xlabel('Max. violation (p.u.)'); ax.set_title(SN[s], loc='left')
np.atleast_1d(axs)[0].set_ylabel('Instances (%)')
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color='#7f7f7f', lw=0.8, ls='--')); l.append('Tolerance 10$^{-3}$ p.u.')
fig.legend(h, l, ncol=6, loc='lower center', bbox_to_anchor=(0.5, 0.98))
save(fig, 'fig_viol.png')

# ---------------------------------------------------------------- optimality gap
# Methods: fig_gap.png
# 1. Optimality gap 100 (c - c*)/c* against the reference AC-OPF, base topology, pooled over seeds.
# 2. Box plots (median, quartiles, 1.5 IQR whiskers, outliers hidden); only samples feasible at 1e-3 p.u. for the restoration methods.
GM = ['MLP+PF', 'LD-OPF+PF', 'Gradient restoration', 'TRUST']
fig, axs = plt.subplots(1, len(SYS), figsize=(7.1, 2.4))
for ax, s in zip(np.atleast_1d(axs), SYS):
    data = []
    for m in GM:
        g = D[(D.system == s) & (D.set == 'base') & (D.method == m)]
        data.append(g[g.feas3 == 1].gap.values if m in ('Gradient restoration', 'TRUST') else g.gap.dropna().values)
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
    for b, m in zip(bp['boxes'], GM): b.set_facecolor(MC[m]); b.set_edgecolor('black'); b.set_linewidth(0.5)
    for b, x, m in zip(bp['boxes'], bp['medians'], GM):
        x.set_color('white' if m in ('LD-OPF+PF', 'TRUST') else 'black'); x.set_linewidth(1.2)
    if s == 'case30_ieee':                                  # the TRUST box is thinner than a line here: draw it in its own color
        bp['boxes'][-1].set_edgecolor(NAVY); bp['boxes'][-1].set_linewidth(2.0); bp['medians'][-1].set_color(NAVY)
    ax.set_xticks(range(1, len(GM) + 1)); ax.set_xticklabels(['MLP\n+ PF', 'LD\n+ PF', 'Grad.', 'TRUST'])
    ax.axhline(0, color='#7f7f7f', lw=0.6); ax.set_title(SN[s], loc='left')
np.atleast_1d(axs)[0].set_ylabel('Optimality gap (%)')
save(fig, 'fig_gap.png')

# ---------------------------------------------------------------- run time vs feasibility
# Methods: fig_pareto.png
# 1. Median wall-clock time per instance (log scale) against feasibility at 1e-3 p.u., base topology, pooled over seeds.
fig, axs = plt.subplots(1, len(SYS), figsize=(7.1, 2.4), sharey=True)
PM = ['DC-OPF+PF', 'MLP+PF', 'LD-OPF+PF', 'Gradient restoration', 'Warm-start AC-OPF', 'TRUST', 'AC-OPF (cold)']
MK = {'DC-OPF+PF': 's', 'MLP+PF': 'o', 'LD-OPF+PF': 'D', 'Gradient restoration': '^', 'Warm-start AC-OPF': 'v', 'TRUST': '*', 'AC-OPF (cold)': 'P'}
for ax, s in zip(np.atleast_1d(axs), SYS):
    for m in PM:
        g = D[(D.system == s) & (D.set == 'base') & (D.method == m)]
        ax.scatter(g.t_ms.median(), 100 * g.feas3.mean(), s=70 if m == 'TRUST' else 30, marker=MK[m], color=MC[m], edgecolor='black', lw=0.4, label=lb_(m), zorder=3)
    ax.set_xscale('log'); ax.set_xlabel('Median time per instance (ms)'); ax.set_title(SN[s], loc='left'); ax.set_ylim(-8, 112)
np.atleast_1d(axs)[0].set_ylabel('Feasible (%)')
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 0.98))
save(fig, 'fig_pareto.png')

# ---------------------------------------------------------------- convergence of TRUST
# Methods: fig_conv.png
# 1. Maximum violation after each TRUST iteration (iteration 0 = MLP + power flow), base and N-1 test samples pooled over seeds.
# 2. Median and interquartile range; a sample that stopped early keeps its last value.
fig, axs = plt.subplots(1, len(SYS), figsize=(7.1, 1.95), sharey=True)
for ax, s in zip(np.atleast_1d(axs), SYS):
    for st, c, mk in [('base', NAVY, 'o'), ('N-1', '#E8A200', '^')]:
        tr = D[(D.system == s) & (D.set == st) & (D.method == 'TRUST')].trace.dropna()
        T = [list(map(float, x.split(';'))) for x in tr]
        L = max(len(t) for t in T); A = np.array([t + [t[-1]] * (L - len(t)) for t in T])[:, :L]; A = np.maximum(A, 1e-7)
        md = np.median(A, 0); q1, q3 = np.quantile(A, [0.25, 0.75], 0); it = np.arange(L)
        ax.fill_between(it, q1, q3, color=c, alpha=0.18, lw=0); ax.plot(it, md, '-', marker=mk, ms=5.2 if st == 'base' else 3.4, color=c, lw=2.2 if st == 'base' else 1.2, label=f'{st} (median, IQR)')
    ax.axhline(1e-4, color='#7f7f7f', lw=0.8, ls='--'); ax.set_yscale('log'); ax.set_xlabel('TRUST iteration'); ax.set_title(SN[s], loc='left')
np.atleast_1d(axs)[0].set_ylabel('Max. violation (p.u.)')
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color='#7f7f7f', lw=0.8, ls='--')); l.append('Stopping tolerance 10$^{-4}$')
fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 0.98))
save(fig, 'fig_conv.png')

# ---------------------------------------------------------------- violation by constraint group
# Methods: fig_groups.png
# 1. Share of samples whose violation of a constraint group exceeds 1e-3 p.u., MLP + power flow vs TRUST, base and N-1 pooled.
G = [('v_vm', '|V|'), ('v_pg', 'P$_g$ (ref.)'), ('v_qg', 'Q$_g$'), ('v_sf', 'Branch flow'), ('v_ang', 'Angle diff.')]
fig, axs = plt.subplots(1, len(SYS), figsize=(7.1, 2.3), sharey=True)
for ax, s in zip(np.atleast_1d(axs), SYS):
    for j, (m, c) in enumerate([('MLP+PF', PALE), ('TRUST', NAVY)]):
        g = D[(D.system == s) & (D.method == m)]
        v = [100 * (g[k] > 1e-3).mean() for k, _ in G]
        ax.bar(np.arange(len(G)) + (j - 0.5) * 0.38, v, 0.36, color=c, edgecolor='black', lw=0.3, label=lb_(m))
    ax.set_xticks(range(len(G))); ax.set_xticklabels([n for _, n in G], rotation=35, ha='right'); ax.set_title(SN[s], loc='left')
np.atleast_1d(axs)[0].set_ylabel('Instances violating (%)')
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels(); fig.legend(h, l, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.98))
save(fig, 'fig_groups.png')

# ---------------------------------------------------------------- per-topology feasibility (N-1)
# Methods: fig_topo.png
# 1. Feasibility at 1e-3 p.u. per unseen N-1 topology (outaged branch), pooled over seeds, for MLP + power flow and TRUST.
fig, axs = plt.subplots(len(SYS), 1, figsize=(7.1, 0.98 * len(SYS) + 0.25))
for ax, s in zip(np.atleast_1d(axs), SYS):
    g = D[(D.system == s) & (D.set == 'N-1')]
    lines = sorted(g.line.unique())
    for j, (m, c) in enumerate([('MLP+PF', PALE), ('Gradient restoration', CYAN), ('TRUST', NAVY)]):
        v = [100 * g[(g.method == m) & (g.line == l)].feas3.mean() for l in lines]
        ax.bar(np.arange(len(lines)) + (j - 1) * 0.27, v, 0.25, color=c, edgecolor='black', lw=0.25, label=lb_(m))
    ax.set_xticks(range(len(lines))); ax.set_xticklabels([str(int(l) + 1) for l in lines], fontsize=6)
    ax.set_ylim(0, 110); ax.set_yticks([0, 50, 100]); ax.set_ylabel('Feasible (%)'); ax.set_title(f'{SN[s]}: outaged branch', loc='left')
np.atleast_1d(axs)[-1].set_xlabel('Branch number in the PGLib case file')
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 0.99))
fig.tight_layout(); save(fig, 'fig_topo.png')

# ---------------------------------------------------------------- ablations
# Methods: fig_ablation.png
# 1. Feasibility at 1e-4 p.u. and median optimality gap of TRUST variants, base and N-1 pooled over seeds.
AB = ['TRUST', 'TRUST w/o cost term', 'TRUST w/o margin', 'TRUST w/o step acceptance', 'TRUST active band 5%', 'TRUST two iterations', 'TRUST single iteration', 'TRUST (LD predictor)']
AL = ['TRUST', 'w/o cost', 'w/o margin', 'w/o accept.', 'band 5%', '2 iter.', '1 iter.', 'LD pred.']
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.4))
for j, (s, c) in enumerate(zip(['case30_ieee', 'case118_ieee'], CC[:2])):
    f = [100 * D[(D.system == s) & (D.method == m)].feas4.mean() for m in AB]
    gp = [D[(D.system == s) & (D.method == m) & (D.feas3 == 1)].gap.median() for m in AB]
    axs[0].bar(np.arange(len(AB)) + (j - 0.5) * 0.38, f, 0.36, color=c, edgecolor='black', lw=0.3, label=SN[s])
    axs[1].bar(np.arange(len(AB)) + (j - 0.5) * 0.38, gp, 0.36, color=c, edgecolor='black', lw=0.3, label=SN[s])
for ax, yl in zip(axs, ['Feasible at 10$^{-4}$ p.u. (%)', 'Median gap of feasible (%)']):
    ax.set_xticks(range(len(AB))); ax.set_xticklabels(AL, rotation=40, ha='right'); ax.set_ylabel(yl)
axs[0].set_ylim(0, 112); axs[0].set_title('(a)', loc='left'); axs[1].set_title('(b)', loc='left')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 0.98))
save(fig, 'fig_ablation.png')

# ---------------------------------------------------------------- gap vs load factor
# Methods: fig_alpha.png
# 1. Optimality gap of TRUST (feasible samples) and of MLP + power flow against the global load factor of the sample, base topology.
fig, axs = plt.subplots(1, len(SYS), figsize=(7.1, 2.05))
for ax, s in zip(np.atleast_1d(axs), SYS):
    for m, c, mk in [('MLP+PF', PALE, 'o'), ('TRUST', NAVY, 'D')]:
        g = D[(D.system == s) & (D.set == 'base') & (D.method == m)]
        if m == 'TRUST': g = g[g.feas3 == 1]
        ax.scatter(g.alpha, g.gap, s=6 if m == 'MLP+PF' else 4, color=c, marker=mk, label=lb_(m), alpha=0.55 if m == 'MLP+PF' else 0.9, lw=0)
    ax.set_xlabel('Global load factor α'); ax.set_title(SN[s], loc='left')
np.atleast_1d(axs)[0].set_ylabel('Optimality gap (%)')
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels(); fig.legend(h, l, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.98), markerscale=3)
save(fig, 'fig_alpha.png')

# ---------------------------------------------------------------- iterations
# Methods: fig_iters.png
# 1. Number of accepted QP steps per instance (length of the violation trace minus one), base and N-1 pooled over seeds.
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for j, (s, c) in enumerate(zip(SYS, CC)):
    g = D[(D.system == s) & (D.method == 'TRUST')]
    steps = g.trace.fillna('').str.count(';'); k = np.arange(0, 13); v = [100 * (steps == x).mean() for x in k]
    ax.bar(k + (j - 1) * 0.27, v, 0.25, color=c, edgecolor='black', lw=0.3, label=SN[s])
ax.set_xlabel('Accepted QP steps'); ax.set_ylabel('Instances (%)'); ax.set_xticks(range(0, 13)); ax.legend(loc='upper right')
save(fig, 'fig_iters.png')
