"""Two checks added after the December 2026 review, both from prediction files already on disk.

1. Persistence baselines by lead. Persistence holds the observed initial intensity (obs0_wind) for the
   whole forecast; persistence of the initial bias adds the initial observed-minus-AIFS gap to the raw
   forecast. Both are compared with the point GBMs, the quantile median and eta, lead by lead and in
   lead bands, with paired storm-bootstrap intervals.
2. One-sided calibration. For each saved quantile file: the share of observations below the 10% level
   and above the 90% level, the two-sided coverage, and the mean width of the 10-90% interval, so that
   a coverage near 80% made of two unequal sides is visible.

Run from core/:  python diagnostics.py      (prints only; SCMP_DATA=global for the all-basin set)
"""
import os
import numpy as np, pandas as pd
from common import OUT, data_file
from quantile import storm_boot, fmt

KEY = ["init", "sid", "step"]

def read(name):
    return pd.read_csv(f"{OUT}/{name}.csv", keep_default_na=False, na_values=[""])

def persistence():
    ref = pd.read_csv(data_file("reference"), keep_default_na=False, na_values=[""])
    d = ref[KEY + ["bt_wind_kt", "vmax_kt", "obs0_wind", "aifs0_vmax"]].copy()
    d["persistence"] = d.obs0_wind
    d["persistence of bias"] = d.vmax_kt + (d.obs0_wind - d.aifs0_vmax)
    d["raw AIFS"] = d.vmax_kt
    cols = ["raw AIFS", "persistence", "persistence of bias"]
    for name, f, c in [("GBM base", "quantile_cv_base", "point"), ("GBM SHIPS", "quantile_cv_ships", "point"),
                       ("quantile median", "quantile_cv_ships", "q50"), ("eta in-fold", "fair_baseline_cv", "eta_es"),
                       ("tuned MLP", "fair_baseline_cv", "erm_tuned")]:
        if os.path.exists(f"{OUT}/{f}.csv"):
            d = d.merge(read(f)[KEY + [c]].rename(columns={c: name}), on=KEY, how="left"); cols.append(name)
    d = d.dropna(subset=cols).reset_index(drop=True)
    y, g = d.bt_wind_kt.values, d.sid.values
    err = {c: np.abs(d[c].values - y) for c in cols}
    print(f"\n=== persistence baselines, storm-grouped CV predictions: {len(d)} cases, {d.sid.nunique()} storms ===")
    print("MAE (kt) by lead")
    print(f"{'lead':>6s} {'n':>6s} " + " ".join(f"{c:>20s}" for c in cols))
    for s in [6, 12, 18, 24, 30, 36, 48, 72, 96, 120, 144, 168]:
        m = d.step.values == s
        if m.any():
            print(f"{s:6d} {m.sum():6d} " + " ".join(f"{err[c][m].mean():20.2f}" for c in cols))
    print(f"{'all':>6s} {len(d):6d} " + " ".join(f"{err[c].mean():20.2f}" for c in cols))
    print("\npaired differences from persistence (negative favours the model), storm bootstrap 95% CI")
    bands = [("6-12 h", (d.step <= 12).values), ("6-24 h", (d.step <= 24).values), ("18-24 h", ((d.step >= 18) & (d.step <= 24)).values),
             ("30-48 h", ((d.step >= 30) & (d.step <= 48)).values), ("all", np.ones(len(d), bool))]
    for c in cols:
        if c == "persistence":
            continue
        print(f"  {c:20s} " + "   ".join(f"{b} {fmt((err[c] - err['persistence'])[m].mean(), storm_boot((err[c] - err['persistence'])[m], g[m]))}" for b, m in bands))
    print("\nfirst lead at which each model's MAE is below persistence:")
    for c in cols:
        if c != "persistence":
            first = next((s for s in sorted(d.step.unique()) if err[c][d.step.values == s].mean() < err["persistence"][d.step.values == s].mean()), None)
            print(f"  {c:20s} {first} h")

def sides():
    print("\n=== one-sided calibration of the 10-90% interval ===")
    print(f"{'file':36s} {'n':>6s} {'below q10':>10s} {'above q90':>10s} {'inside':>8s} {'below q50':>10s} {'mean width':>11s}")
    for f in ["quantile_cv_base", "quantile_cv_ships", "quantile_holdout_base", "quantile_holdout_ships",
              "quantile_lobo_ships", "quantile_holdout_ships_xbasin"]:
        if not os.path.exists(f"{OUT}/{f}.csv"):
            continue
        d = read(f).dropna(subset=["q10", "q90"]); y = d.bt_wind_kt
        print(f"{f:36s} {len(d):6d} {100 * (y < d.q10).mean():9.1f}% {100 * (y > d.q90).mean():9.1f}% "
              f"{100 * ((y >= d.q10) & (y <= d.q90)).mean():7.1f}% {100 * (y < d.q50).mean():9.1f}% {(d.q90 - d.q10).mean():11.1f}")
        if "basin" not in d.columns and f.startswith("quantile_holdout_ships") and os.path.exists(data_file("reference")):
            b = d.merge(pd.read_csv(data_file("reference"), usecols=KEY + ["basin"], keep_default_na=False, na_values=[""]), on=KEY, how="left")
            b["grp"] = np.where(b.basin.isin(["NA", "EP"]), "NA+EP", "other basins")
            for k, s in b.groupby("grp"):
                if b.grp.nunique() > 1:
                    print(f"{'  ' + k:36s} {len(s):6d} {100 * (s.bt_wind_kt < s.q10).mean():9.1f}% {100 * (s.bt_wind_kt > s.q90).mean():9.1f}% "
                          f"{100 * ((s.bt_wind_kt >= s.q10) & (s.bt_wind_kt <= s.q90)).mean():7.1f}% {100 * (s.bt_wind_kt < s.q50).mean():9.1f}% {(s.q90 - s.q10).mean():11.1f}")

if __name__ == "__main__":
    persistence()
    sides()
