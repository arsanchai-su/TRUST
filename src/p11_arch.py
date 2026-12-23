"""Flowchart of the TRUST restoration loop (tinted by role: data, computation, decision, output). Usage: python p11_arch.py OUT"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
OUT = sys.argv[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix", "savefig.dpi": 700, "savefig.bbox": "tight"})
def save700(fig, path, width):
    """Save so that the file has exactly 700 dpi at its printed width in the paper (7.0 in, or 3.4 in for one column)."""
    import io; from PIL import Image
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()); w = bb.width + 2 * plt.rcParams['savefig.pad_inches']
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=700 * width / w); b.seek(0); im = Image.open(b).convert('RGB')
    W = round(700 * width)
    if im.width != W: im = im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
    im.save(path, dpi=(700, 700))
# Methods: Fig1_trust_loop.png
# 1. One pass of the restoration: Newton power flow, stopping test, sensitivities, QP, trial power flow, acceptance test.
# 2. Dashed boxes: data; solid boxes: computations; dotted boxes: outputs that are analyzed.
fig, ax = plt.subplots(figsize=(7.1, 3.1)); ax.set_xlim(-0.5, 104); ax.set_ylim(-2.5, 42.5); ax.axis("off")
DS, DT = (0, (5, 2.5)), (0, (1, 1.6)); FS = 7.0
def box(x, y, w, h, t, ls="-", lw=1.1, fc="#E9E6F7", ec="#3D348B"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, ec=ec, lw=lw, ls=ls)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=FS, linespacing=1.25)
def dia(cx, cy, w, h, t):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], facecolor="#FFF3D1", ec="#C98700", lw=1.2)); ax.text(cx, cy, t, ha="center", va="center", fontsize=FS, linespacing=1.15)
def arr(p, q): ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))
def line(*p): ax.plot([a for a, _ in p], [b for _, b in p], color="black", lw=1.0)
def lab(x, y, t, ha="center"): ax.text(x, y, t, ha=ha, va="center", fontsize=FS - 0.6, style="italic")
box(0, 29, 18, 10, "Predicted set-points û\n(any predictor, trained\non the base network)", DS, fc="#E3F2FC", ec="#1F6FA8")
box(0, 14, 18, 10, "Actual network:\n$Y$, limits, loads $d$\n(outage included)", DS, fc="#E3F2FC", ec="#1F6FA8")
box(22, 29, 16, 10, "Newton power flow:\ncomplete AC state")
dia(55, 34, 23, 15.5, "max. violation\n≤ 10$^{-4}$ p.u. after\na QP step?")
box(82, 29, 18, 10, "Restored set-points $u$,\nAC state, remaining\nviolation", DT, lw=1.4, fc="#FDE9E5", ec="#C2452F")
box(46, 14, 18, 9.5, "Sensitivities $G$ of all\nlimits, cost gradient")
box(69, 14, 21, 9.5, "Convex QP: smallest cost-\naware step $z$ within the\nlinearized limits", lw=2.2, fc="#F9DCE8", ec="#A3195B")
box(69, 0.5, 21, 7.5, "Trial Newton power flow\nat $u + Sz$")
dia(54, 4.25, 21, 11.5, "violation not\nincreased?")
arr((18, 34), (22, 34)); arr((38, 34), (43.5, 34)); arr((66.5, 34), (82, 34)); lab(74, 35.8, "yes (or $K$ reached)")
arr((55, 26.25), (55, 23.5)); lab(56.2, 25, "no", "left"); arr((64, 18.75), (69, 18.75)); arr((79.5, 14), (79.5, 8)); arr((69, 4.25), (64.5, 4.25))
line((43.5, 4.25), (40.5, 4.25)); arr((40.5, 4.25), (40.5, 34)); lab(39.6, 9, "yes:\n$u$ ← $u + Sz$", "right")
line((18, 19), (30, 19)); arr((30, 19), (30, 29))
line((54, 10), (54, 11.4), (95, 11.4), (95, 18.75)); arr((95, 18.75), (90, 18.75)); lab(96, 14.6, "no: halve\nradius Δ", "left")
save700(fig, f"{OUT}/Fig1_trust_loop.png", 7.0); print("ok")
