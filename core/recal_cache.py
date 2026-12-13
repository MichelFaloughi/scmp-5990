"""Cache the pieces the recalibration study needs, so that every recalibration method can be tried
without refitting a model.

For each split of an evaluation (storm-grouped CV, the temporal holdout, and on the all-basin set
leave-one-basin-out and the cross-basin holdout) this stores the raw (uncalibrated) residual quantiles
of the test rows and the out-of-fold raw residual quantiles of the training rows, from the same inner
storm-grouped 5-fold that quantile.py uses for its conformal offsets. With the constant offsets per lead
band applied, the cached pieces reproduce quantile.py's saved predictions exactly (checked at the end).

Run from core/:  python recal_cache.py            (SCMP_DATA=global for the all-basin set)
Writes data/out[/global]/recal_cache_{cv,holdout,lobo,xbasin}.npz
"""
import os, sys, time
import numpy as np, pandas as pd
import quantile as qm
from quantile import Q, QCOLS, OUT
from common import DATASET

def build(df, feats, splits, label):
    X = df[feats].values; y = df.res_v.values; w = np.ones(len(df)); g = df.sid.values
    out = {"n_splits": len(splits)}
    for s, (tr, te) in enumerate(splits):
        t0 = time.time()
        tr = np.where(tr)[0] if np.asarray(tr).dtype == bool else np.asarray(tr)
        te = np.where(te)[0] if np.asarray(te).dtype == bool else np.asarray(te)
        out[f"tr{s}"] = tr; out[f"te{s}"] = te
        out[f"Pte{s}"] = qm.fit_quantiles(X[tr], y[tr], w[tr], X[te])
        out[f"Pin{s}"] = qm.inner_oof(X[tr], y[tr], w[tr], g[tr])
        print(f"{label} split {s + 1}/{len(splits)}: {len(tr)} train, {len(te)} test rows, {time.time() - t0:.0f} s", flush=True)
    return out

def check(df, c, saved):
    """Constant offsets per lead band on the cached pieces against quantile.py's saved file."""
    y = df.res_v.values; st = df.step.values; v = df.vmax_kt.values
    P = np.full((len(df), len(Q)), np.nan)
    for s in range(int(c["n_splits"])):
        tr, te = c[f"tr{s}"], c[f"te{s}"]
        P[te] = qm.apply_offsets(c[f"Pte{s}"], qm.offsets_from(c[f"Pin{s}"], y[tr], st[tr]), st[te]) + v[te, None]
    d = df[["init", "sid", "step"]].copy()
    for j, q in enumerate(QCOLS):
        d[q + "_new"] = P[:, j]
    m = saved.merge(d, on=["init", "sid", "step"], how="left")
    return max(np.abs(m[q] - m[q + "_new"]).max() for q in QCOLS)

if __name__ == "__main__":
    df, feats = qm.load(True, False)
    nb = [f for f in feats if f not in qm.BASIN_FLAGS]
    runs = [("cv", feats, qm.cv_splits(df), "quantile_cv_ships"), ("holdout", feats, qm.holdout_splits(df), "quantile_holdout_ships")]
    if DATASET == "global":
        runs.append(("lobo", nb, qm.lobo_splits(df), "quantile_lobo_ships"))
        qm.BASIN_HOLDOUT = True
        runs.append(("xbasin", nb, qm.holdout_splits(df), "quantile_holdout_ships_xbasin"))
        qm.BASIN_HOLDOUT = False
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    for name, ft, sp, ref in runs:
        if only and name not in only:
            continue
        c = build(df, ft, sp, name)
        np.savez_compressed(f"{OUT}/recal_cache_{name}.npz", **c)
        saved = pd.read_csv(f"{OUT}/{ref}.csv", keep_default_na=False, na_values=[""])
        print(f"{name}: largest difference from {ref}.csv after constant offsets {check(df, c, saved):.2e} kt", flush=True)
