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

# ---- the three findings, one figure each -----------------------------------------------------------

TWO = os.path.join(ROOT, "data", "out")
ARCH = os.path.join(ROOT, "data", "out", "archive")
C = {"a": "#3b6ea5", "b": "#c8553d", "c": "#6a994e", "grey": "#8a8a8a"}

def lc_read(kind):
    d = pd.read_csv(f"{OUT}/learning_curve_{kind}.csv").drop_duplicates(["n", "label"])
    return d[d.label.str.startswith("r")], d[d.label == "NA+EP"], d[d.label == "all"]

def lc_panel(ax, kind, col, title, ylabel, better):
    r, two, full = lc_read(kind)
    r = r[r[col].notna()]
    rng = np.random.default_rng(0)
    ax.axhline(0, color="k", lw=0.7)
    ax.scatter(r.n + rng.uniform(-2.2, 2.2, len(r)), r[col], s=9, color=C["a"], alpha=0.45, lw=0, label="random subset of storms")
    g = r.groupby("n")[col]
    ax.plot(g.median().index, g.median().values, color=C["a"], lw=1.6, label="median over subsets")
    ax.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=C["a"], alpha=0.15, lw=0)
    if len(full):
        f = full.iloc[0]
        ax.errorbar([f.n], [f[col]], yerr=[[f[col] - f[col + "_lo"]], [f[col + "_hi"] - f[col]]], fmt="s", ms=5, color="k", capsize=2.5, lw=1, label="all 150 storms")
    if kind == "eta":
        # fixed 600 iterations, and the 52 storms of NA + EP refitted with eight sets of network seeds
        g6 = r.groupby("n")["d_eta600"].median()
        ax.plot(g6.index, g6.values, color=C["grey"], lw=1.2, ls="--", label="median, fixed 600 iterations")
        sd = pd.read_csv(f"{TWO}/learning_curve_eta_seeds.csv")
        ax.scatter(np.full(len(sd), 52) + np.linspace(-1.5, 1.5, len(sd)), sd[col], marker="D", s=13, color=C["b"], lw=0, zorder=5,
                   label="NA + EP (52), eight seed sets")
    elif len(two):
        t = two.iloc[0]
        ax.errorbar([t.n], [t[col]], yerr=[[t[col] - t[col + "_lo"]], [t[col + "_hi"] - t[col]]], fmt="D", ms=5, color=C["b"], capsize=2.5, lw=1,
                    label="the 52 storms of NA + EP")
    ax.set_xlabel("storms in the dataset"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
    ax.set_xticks([15, 40, 75, 100, 125, 150])
    top = kind == "eta"
    ax.annotate(better, xy=(0.98, 0.95 if top else 0.03), xycoords="axes fraction", ha="right", va="top" if top else "bottom", fontsize=7, color=C["grey"])

def fig_learning_curve():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))
    lc_panel(axes[0], "eta", "d_eta", "(a) Eta-learning minus tuned MLP", "MAE difference (kt)", "below zero: eta better")
    lc_panel(axes[1], "gbm", "d_ships", "(b) Environmental predictors", "MAE difference (kt)", "below zero: predictors help")
    lc_panel(axes[2], "gbm", "bss", "(c) Probability of RI", "Brier skill score", "above zero: skill")
    axes[2].set_ylim(-0.25, 0.25); axes[0].set_ylim(-6.2, 4.2)
    axes[0].legend(fontsize=5.6, frameon=False, loc="lower right", borderaxespad=0.2)
    axes[1].legend(fontsize=5.6, frameon=False, loc="upper right", borderaxespad=0.2)
    fig.tight_layout(); fig.savefig(f"{FIG}/learning_curve.png", dpi=220); plt.close(fig)
    # the numbers quoted in the text
    for kind, col, sign in (("eta", "d_eta", -1), ("gbm", "d_ships", -1), ("gbm", "bss", 1)):
        r, two, full = lc_read(kind)
        print(f"\n{col}: per size, subsets, median, quartiles, share with the sign of a gain, share whose own 95% interval excludes zero on that side")
        for n, g in r[r[col].notna()].groupby("n"):
            sig = (g[col + "_hi"] < 0) if sign < 0 else (g[col + "_lo"] > 0)
            print(f"  n={n:3d}  {len(g):2d}  {g[col].median():+.3f}  [{g[col].quantile(.25):+.3f}, {g[col].quantile(.75):+.3f}]  "
                  f"min {g[col].min():+.3f} max {g[col].max():+.3f}  gain {100 * (sign * g[col] > 0).mean():3.0f}%  significant {100 * sig.mean():3.0f}%")
        for nm, x in (("NA+EP", two), ("all", full)):
            if len(x):
                x = x.iloc[0]; print(f"  {nm:5s} n={x.n}  {x[col]:+.3f} [{x[col + '_lo']:+.3f}, {x[col + '_hi']:+.3f}]")

def fig_construction():
    """CRPS of a point GBM, of the same GBM with a conformal band, and of the quantile GBM."""
    rows = []
    for folder, sample in ((TWO, "52 storms"), (OUT, "150 storms")):
        d = pd.read_csv(f"{folder}/point_conformal_cv.csv")
        for key, test in (("storm-grouped CV", "CV"), ("temporal holdout", "2026 season")):
            e = d[d["eval"].str.startswith(key)]
            w = e[e.model.str.startswith("GBM (point, base + SHIPS) + conformal, nested")].iloc[0]
            q = e[e.model == "quantile GBM (base + SHIPS)"].iloc[0]
            rows.append((f"{sample}\n{test}", w.mae, w.crps, q.crps))
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    x = np.arange(len(rows)); wd = 0.26
    for k, (lab, col) in enumerate((("point forecast (CRPS = MAE)", C["grey"]), ("same point forecast + conformal band", C["a"]), ("quantile model", C["b"]))):
        v = [r[k + 1] for r in rows]
        ax.bar(x + (k - 1) * wd, v, wd, color=col, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 1) * wd, vi + 0.15, f"{vi:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7.5); ax.set_ylabel("CRPS (kt)"); ax.set_ylim(0, 17.5)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{FIG}/by_construction.png", dpi=220); plt.close(fig)
    print("\nCRPS: point, point + band, quantile; relative gain over the point forecast and over the banded one")
    for r in rows:
        print(f"  {r[0].replace(chr(10), ', '):24s} {r[1]:6.2f} {r[2]:6.2f} {r[3]:6.2f}   {100 * (1 - r[3] / r[1]):.0f}%   {r[2] - r[3]:.2f} kt ({100 * (1 - r[3] / r[2]):.1f}%)")

def tails(d, tag):
    y = d.bt_wind_kt
    return 100 * (y < d[f"{tag}_q10"]).mean(), 100 * (y > d[f"{tag}_q90"]).mean()

def fig_tails():
    """(a) the two sides of the 80% interval behind each coverage figure; (b) the same after online updating;
    (c) nineteen archive seasons, constant offsets against online updating."""
    tests = [("unseen\nstorms\n(150)", OUT, "cv"), ("unseen\nseason\n(150)", OUT, "holdout"), ("unseen\nbasin\n(150)", OUT, "lobo"),
             ("NA+EP\nto other\nbasins", OUT, "xbasin"), ("unseen\nseason\n(52)", TWO, "holdout")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.35, 0.75, 1.0]})
    ax = axes[0]; x = np.arange(len(tests))
    for i, (lab, folder, split) in enumerate(tests):
        d = pd.read_csv(f"{folder}/recal_{split}.csv"); lo, hi = tails(d, "const")
        ax.bar(i - 0.19, lo, 0.38, color=C["a"], label="below the 10% level" if i == 0 else None)
        ax.bar(i + 0.19, hi, 0.38, color=C["b"], label="above the 90% level" if i == 0 else None)
        ax.text(i, max(lo, hi) + 1.0, f"{100 - lo - hi:.0f}%", ha="center", fontsize=7.5)
    ax.axhline(10, color="k", lw=0.7, ls="--"); ax.set_xticks(x); ax.set_xticklabels([t[0] for t in tests], fontsize=6.3)
    ax.set_ylabel("share of observations (%)"); ax.set_ylim(0, 30); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.set_title("(a) Constant offsets: coverage (labels)\nand its two sides", fontsize=8.5)
    ax = axes[1]
    for i, (lab, folder) in enumerate((("150\nstorms", OUT), ("52\nstorms", TWO))):
        d = pd.read_csv(f"{folder}/recal_holdout.csv")
        for k, (tag, alpha) in enumerate((("const", 0.35), ("online", 1.0))):
            lo, hi = tails(d, tag)
            ax.bar(i + (k - 0.5) * 0.44 - 0.1, lo, 0.2, color=C["a"], alpha=alpha); ax.bar(i + (k - 0.5) * 0.44 + 0.1, hi, 0.2, color=C["b"], alpha=alpha)
    ax.axhline(10, color="k", lw=0.7, ls="--"); ax.set_xticks([0, 1]); ax.set_xticklabels(["150\nstorms", "52\nstorms"], fontsize=6.5)
    ax.set_ylim(0, 30); ax.set_title("(b) Unseen season:\nconstant (pale), online (full)", fontsize=8.5)
    ax = axes[2]
    for name, col, mk, lab in (("constant_per_lead_band", C["grey"], "o", "constant offsets"), ("online_tracking_step_0p1", C["c"], "s", "online updating")):
        s = pd.read_csv(f"{ARCH}/seasons_B_1_{name}.csv")
        ax.scatter(100 * s.below, 100 * s.above, s=16, color=col, marker=mk, label=lab, alpha=0.85, lw=0)
    ax.plot([0, 27], [0, 27], color="k", lw=0.5, ls=":"); ax.scatter([10], [10], marker="+", color="k", s=60, lw=1)
    ax.set_xlim(0, 27); ax.set_ylim(0, 27); ax.set_xlabel("below the 10% level (%)"); ax.set_ylabel("above the 90% level (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", borderaxespad=0.1); ax.set_title("(c) NHC archive, 19 test seasons", fontsize=8.5)
    fig.tight_layout(); fig.savefig(f"{FIG}/two_tails.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig_calibration(axes[0]); fig_reliability(axes[1])
    fig.tight_layout(); fig.savefig(f"{FIG}/calibration_reliability.png", dpi=220); plt.close(fig)
    skill_by_lead()
    fig_construction()
    fig_tails()
    fig_learning_curve()
    print("wrote", FIG)
