"""Redraw Figures 1 to 4 of the paper from the saved results.
Usage: RESULTS_DIR=<folder with the .npy results> python make_figures.py"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'final_run.py')).read()
exec(src[:src.index('# ---------- final experiment')])
R = os.environ.get('RESULTS_DIR', '/content/drive/MyDrive/bus_mimo_final' if os.path.isdir('/content/drive/MyDrive') else 'bus_mimo_final')
FIGDIR = os.environ.get('FIGURE_DIR', os.path.join(HERE, '..', 'figures'))
os.makedirs(FIGDIR, exist_ok=True)
def load(v, b, pol, n=30):
    tag = pol.replace(" ", "_").replace("(", "").replace(")", "")
    return np.array([np.load(f"{R}/res_v{v}_b{b}_{tag}_site{i}.npy") for i in range(n)])
def mci(x):
    return x.mean(), stats.t.ppf(0.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
plt.rcParams.update({"font.size": 7, "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "legend.fontsize": 6, "legend.frameon": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6})
W = 3.35
ST = {"Fixed 8": ("#6e6e6e", ":", "v"), "Fixed 16": ("#8c564b", "-.", "<"), "Fixed 32": ("#1f77b4", "-.", "s"),
      "Fixed 64": ("#000000", "--", "^"), "Adaptive (outdated)": ("#e08a00", "--", "x"),
      "Proposed (Kalman)": ("#d62728", "-", "o"), "Oracle": ("#2ca02c", "-", "D")}
# Fig 1
pl, los = make_site(3)
fig, ax = plt.subplots(figsize=(W, 2.2))
ax.plot(x, pl, color="#333", lw=0.8, label="One site, with shadowing")
ax.plot(x, PL_los, "--", color="#d62728", label="RMa LOS mean")
ax.plot(x, PL_nl, "-.", color="#1f77b4", label="RMa NLOS mean")
ax.set(xlabel="Position along road (m)", ylabel="Path loss (dB)")
ax.invert_yaxis(); ax.grid(alpha=.3, lw=.4); ax.legend(loc="lower center")
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(FIGDIR, "fig1.png"), dpi=600); fig.savefig(os.path.join(FIGDIR, "fig1.pdf"))
# Fig 2
fig, ax = plt.subplots(figsize=(W, 2.5))
for p in ["Fixed 8", "Fixed 16", "Fixed 32", "Fixed 64", "Adaptive (outdated)", "Proposed (Kalman)", "Oracle"]:
    a = load(40, 3000, p); e, o = mci(a[:, 0]), mci(a[:, 1]); c, ls, m = ST[p]
    ax.errorbar(e[0], o[0], yerr=o[1], fmt=m, color=c, capsize=2, ms=4.5, label=p, lw=0.8, mfc=c if m != "x" else None)
ax.axhline(5, ls="--", color="gray", lw=0.7); ax.text(0.84, 5.12, "5% target", fontsize=6, color="gray")
ax.set(xlabel="Energy (kWh/day)", ylabel="Mean outage (%)", xlim=(0.8, 2.8), ylim=(0, 6))
ax.grid(alpha=.3, lw=.4); ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 0.80))
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(FIGDIR, "fig2.png"), dpi=600); fig.savefig(os.path.join(FIGDIR, "fig2.pdf"))
# Fig 3
sp = [20, 40, 60, 80]
fig, ax = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True)
for p in ["Fixed 8", "Fixed 32", "Fixed 64", "Adaptive (outdated)", "Proposed (Kalman)", "Oracle"]:
    arr = [load(v, 3000, p) for v in sp]; c, ls, m = ST[p]
    for j in [0, 1]:
        mm = [mci(a[:, j]) for a in arr]
        ax[j].errorbar(sp, [t[0] for t in mm], yerr=[t[1] for t in mm], color=c, ls=ls, marker=m, ms=3.5,
                       capsize=1.5, lw=1.5 if "Proposed" in p else 0.9, label=p)
ax[0].set_ylabel("Energy (kWh/day)"); ax[1].set_ylabel("Mean outage (%)"); ax[1].set_xlabel("Bus speed (km/h)")
ax[1].axhline(5, ls="--", color="gray", lw=0.7)
for a_ in ax: a_.grid(alpha=.3, lw=.4); a_.set_xticks(sp)
ax[0].legend(ncol=2, loc="upper right")
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(FIGDIR, "fig3.png"), dpi=600); fig.savefig(os.path.join(FIGDIR, "fig3.pdf"))
# Fig 4
bt = [500, 1000, 2000, 3000]
fig, ax = plt.subplots(figsize=(W, 2.3))
for p in ["Fixed 8", "Fixed 16", "Fixed 64", "Proposed (Kalman)"]:
    mm = [mci(load(40, b, p)[:, 1]) for b in bt]; c, ls, m = ST[p]
    ax.errorbar(bt, [t[0] for t in mm], yerr=[t[1] for t in mm], color=c, ls=ls, marker=m, ms=3.5, capsize=1.5,
                lw=1.5 if "Proposed" in p else 0.9, label=p)
ax.axhline(5, ls="--", color="gray", lw=0.7)
ax.set(xlabel="Battery capacity (Wh)", ylabel="Mean outage (%)", ylim=(0, 19))
ax.grid(alpha=.3, lw=.4); ax.legend(loc="upper right")
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(FIGDIR, "fig4.png"), dpi=600); fig.savefig(os.path.join(FIGDIR, "fig4.pdf"))
print("done")
