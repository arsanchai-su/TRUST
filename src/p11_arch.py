"""Framework flowchart of Paper 11 (black-and-white, IEEE style). Usage: python p11_arch.py OUT"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
OUT = sys.argv[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix", "savefig.dpi": 700, "savefig.bbox": "tight"})
# Methods: fig_framework.png
# 1. Flowchart of the study: benchmark data, predictors, restoration methods, the proposed TRUST layer and the shared evaluation.
fig, ax = plt.subplots(figsize=(7.1, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 63); ax.axis("off")
def box(x, y, w, h, title=None, text=None, ls="-", lw=1.1, fs=7.8, tfs=10):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="black", lw=lw, ls=ls))
    if title: ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=tfs)
    if text: ax.text(x + w / 2, y + h / 2 - (1.2 if title else 0), text, ha="center", va="center", fontsize=fs, linespacing=1.25)
def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))
DS, DT = (0, (5, 2.5)), (0, (1, 1.6))
box(1, 35, 29, 27, "Benchmark data")
box(3, 47, 25, 9.5, text="PGLib-OPF cases\n30, 118 and 300 buses;\nload factor 0.85–1.15", ls=DS)
box(3, 36.5, 25, 9, text="Reference AC-OPF (PIPS)\nbase topology and\nunseen N-1 outages", ls=DS)
arr(15.5, 35, 15.5, 31.6)
box(1, 6, 29, 25.5, "Learned predictors")
box(3, 18.5, 25, 8.5, text="MLP of controls u: P$_g$ and\n|V| at generator buses,\nscaled into their bounds")
box(3, 7.5, 25, 9, text="Full-state baselines:\nDeepOPF-V (voltages),\nLagrangian-dual network")
arr(15.5, 18.5, 15.5, 16.6)
box(34, 30, 65, 32, "Restoration of the prediction")
box(36, 45, 30, 11.5, text="A. Comparators\nDC-OPF + power flow;\nMLP + power flow (completion)", fs=7.6)
box(67.5, 45, 29.5, 11.5, text="B. Iterative comparators\nDC3-style gradient steps;\nwarm-started AC-OPF", fs=7.6)
box(36, 32, 61, 11, text="C. TRUST (proposed)\nNewton power flow → power-flow sensitivities → trust-region QP on the\nlinearised limits with a cost term → repeat until max. violation ≤ 10$^{-4}$ p.u.", fs=7.6, lw=1.8)
ax.plot([28, 32, 32], [12, 12, 50], color="black", lw=1.0); arr(32, 50, 35.6, 50)
box(34, 1, 65, 25.5, "Shared evaluation")
box(36, 3, 30, 18.5, text="Solution quality\nfeasibility at 10$^{-3}$ and 10$^{-4}$ p.u.,\noptimality gap, constraint\nviolation by group", ls=DT, fs=7.6)
box(67.5, 3, 29.5, 18.5, text="Cost and robustness\nrun time, speed-up, iterations;\nN-1 topologies, 2–3 seeds;\nablations, paired bootstrap", ls=DT, fs=7.6)
arr(51, 30, 51, 26.7); arr(82, 30, 82, 26.7)
hs = [Line2D([], [], color="black", ls=DS, lw=1.2), Line2D([], [], color="black", ls="-", lw=1.2), Line2D([], [], color="black", ls=DT, lw=1.2)]
ax.legend(hs, ["Data", "Model", "Analysis"], loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=3, frameon=False, fontsize=9, handlelength=3, columnspacing=3)
fig.savefig(f"{OUT}/fig_framework.png"); print("ok")
