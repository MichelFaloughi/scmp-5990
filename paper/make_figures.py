"""Figures and two extra numbers for the workshop paper, from the all-basin prediction files on disk.

Run from the repository root:  python paper/make_figures.py      (writes paper/figures/*.png, prints)
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "out", "global")
FIG = os.path.join(ROOT, "paper", "figures")
Q = [0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98]
QCOLS = [f"q{int(q * 100):02d}" for q in Q]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def load(name):
    return pd.read_csv(f"{OUT}/{name}.csv", keep_default_na=False, na_values=[""])

def fig_calibration(ax):
    for name, lab, ls in [("quantile_cv_ships", "storm-grouped CV", "-"), ("quantile_holdout_ships", "2026 season held out", "--"),
                          ("quantile_lobo_ships", "basin held out", "-."), ("quantile_holdout_ships_xbasin", "trained on NA+EP only", ":")]:
        d = load(name).dropna(subset=QCOLS)
        ax.plot(Q, [(d.bt_wind_kt <= d[c]).mean() for c in QCOLS], marker="o", ms=3.5, ls=ls, label=lab)
    ax.plot([0, 1], [0, 1], "k-", lw=0.7)
    ax.set_xlabel("nominal quantile level"); ax.set_ylabel("fraction of observations below")
    ax.set_title("(a) Calibration of the intensity quantiles"); ax.legend(fontsize=7.5, frameon=False)

def fig_reliability(ax):
    bins = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01]
    for name, lab, ls in [("riprob_cv_ships", "storm-grouped CV", "-"), ("riprob_holdout_ships", "2026 season held out", "--"),
                          ("riprob_lobo_ships", "basin held out", "-.")]:
        d = load(name); d = d[d.p_ri_dv24.notna()]
        g = d.groupby(pd.cut(d.p_ri_dv24, bins, right=False), observed=True).agg(f=("p_ri_dv24", "mean"), o=("ri", "mean"), n=("ri", "size"))
        g = g[g.n >= 20]
        ax.plot(g.f, g.o, marker="o", ms=3.5, ls=ls, label=lab)
    ax.plot([0, 0.8], [0, 0.8], "k-", lw=0.7); ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.8)
    ax.set_xlabel("forecast probability of RI"); ax.set_ylabel("observed frequency of RI")
    ax.set_title("(b) Reliability of P(RI), 24 h change model"); ax.legend(fontsize=7.5, frameon=False)

def skill_by_lead():
    print("Brier skill of P(RI) from the 24 h change model by lead band (reference: base rate of the band)")
    for name in ["riprob_cv_ships", "riprob_holdout_ships"]:
        d = load(name); d = d[d.p_ri_dv24.notna()]
        for a, b in [(24, 24), (24, 48), (54, 96), (102, 168)]:
            s = d[(d.step >= a) & (d.step <= b)]; e = s.ri.astype(float)
            bs, bc = ((s.p_ri_dv24 - e) ** 2).mean(), ((e.mean() - e) ** 2).mean()
            print(f"  {name:22s} {a:3d}-{b:3d} h  n {len(s):6d}  RI {int(e.sum()):4d}  storms with RI {s.sid[s.ri == 1].nunique():3d}  base rate {e.mean():.3f}  BSS {1 - bs / bc:+.3f}")

if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig_calibration(axes[0]); fig_reliability(axes[1])
    fig.tight_layout(); fig.savefig(f"{FIG}/calibration_reliability.png", dpi=220); plt.close(fig)
    skill_by_lead()
    print("wrote", FIG)
