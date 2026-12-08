"""Point models wrapped in the same conformal residual distribution (advisor, 2026-11-23).

The CRPS of a point forecast is its absolute error, so the quantile GBM wins the headline CRPS
comparison partly by construction. The fair comparison gives every point model a predictive
distribution built the same way: one offset per quantile level and lead band (0-48, 54-96,
102-168 h) from the model's out-of-sample errors on the training storms, added to its forecast on
the test storms. This is the recipe of quantile.py with the model's own quantiles replaced by a
constant residual shape.

Two versions of "out-of-sample errors on the training storms":
  nested      an inner storm-grouped 5-fold inside each training fold, exactly as quantile.py
              calibrates the quantile model. Used for the point GBMs (refitted here) and for the
              quantile model's own median (columns mw* saved by quantile.py).
  not nested  the saved cross-validated predictions of the training storms. Those models had the
              test fold's storms in their training set, so the errors are not strictly independent
              of the test storms, and they come from fits on more data, which makes the band a
              little too narrow. Used for the networks of fair_baseline.py, which would need 25
              refits each to nest; the GBM is shown both ways so the shortcut can be sized.

On the temporal holdout every calibration error comes from the 2025 rows only: raw AIFS has no
model, the point GBM gets an inner 5-fold on 2025, and the quantile median uses its mw* columns.
(Until 2026-11-30 the holdout offsets came from the 2025 rows of the all-years CV file, whose
models had trained on 2026 storms.)

Run from core/:  python point_conformal.py        (SCMP_DATA=global for the all-basin run)
Writes data/out[/global]/point_conformal_cv.csv.
"""
import os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
import quantile as qm
from quantile import Q, QCOLS, OUT, BANDS, band_of, crps_from_quantiles, twcrps, storm_boot, fmt
from common import tropical_mask

MWCOLS = [c.replace("q", "mw") for c in QCOLS]
KEYS = ["init", "sid", "step"]

def offsets(r, step):
    bands = band_of(step)
    return np.array([[np.quantile(r[bands == k], q) for q in Q] for k in range(len(BANDS))])

def wrap_cv(p, y, g, step):
    """Not nested: offsets from the saved out-of-fold errors of the training storms."""
    P = np.full((len(p), len(Q)), np.nan)
    for tr, te in GroupKFold(5).split(p, y, g):
        P[te] = p[te, None] + offsets(y[tr] - p[tr], step[tr])[band_of(step[te])]
    return np.sort(P, axis=1)

def wrap_nested(df, feats, p, splits):
    """Nested: for each split, the point GBM is refitted in an inner storm-grouped 5-fold on the training
    rows and its out-of-fold errors there give the offsets for the test rows' forecasts p."""
    y, st = df.bt_wind_kt.values, df.step.values
    P = np.full((len(df), len(Q)), np.nan)
    for tr, te in splits:
        dtr = df[tr].reset_index(drop=True) if getattr(tr, "dtype", None) == bool else df.iloc[tr].reset_index(drop=True)
        p_in = qm.point_gbm_splits(dtr, feats, qm.cv_splits(dtr))
        P[te] = p[te, None] + offsets(dtr.bt_wind_kt.values - p_in, dtr.step.values)[band_of(st[te])]
    return np.sort(P, axis=1)

def score(P, pt, y):
    return (crps_from_quantiles(P, y), twcrps(P, y, 96), (y >= P[:, 2]) & (y <= P[:, 6]), np.abs(y - pt))

def table(tag, d, models, ref):
    y, g = d.bt_wind_kt.values, d.sid.values
    print(f"\n=== {tag}: {len(d)} cases, {d.sid.nunique()} storms ===")
    print(f"{'model':44s} {'MAE':>6s} {'CRPS':>6s} {'vs ref':>24s} {'twCRPS>=96':>10s} {'vs ref':>22s} {'cover':>6s}")
    print(f"reference: {ref}")
    sc = {name: score(P, pt, y) for name, P, pt in models}
    cr, tr = sc[ref][0], sc[ref][1]
    rows = []
    for name, _, _ in models:
        c, t, cov, ae = sc[name]
        dc, dt = c - cr, t - tr
        print(f"{name:44s} {ae.mean():6.2f} {c.mean():6.2f} {fmt(dc.mean(), storm_boot(dc, g)) if name != ref else '':>24s} "
              f"{t.mean():10.2f} {fmt(dt.mean(), storm_boot(dt, g)) if name != ref else '':>22s} {cov.mean():6.1%}")
        rows.append(dict(eval=tag, model=name, mae=ae.mean(), crps=c.mean(), twcrps96=t.mean(), cover80=cov.mean()))
    qname = models[-1][0]   # the quantile GBM is always the last row
    print(f"{qname} minus each wrapped model (negative favours the quantile model):")
    trop = tropical_mask(d)
    for name, _, _ in models[:-1]:
        dc, dt = sc[qname][0] - sc[name][0], sc[qname][1] - sc[name][1]
        line = f"  vs {name:44s} CRPS {fmt(dc.mean(), storm_boot(dc, g))}   twCRPS {fmt(dt.mean(), storm_boot(dt, g))}"
        if not trop.all():
            line += f"   CRPS, tropical cases only ({trop.sum()}) {fmt(dc[trop].mean(), storm_boot(dc[trop], g[trop]))}"
        print(line)
    return rows

def main():
    feat = "ships" if os.path.exists(f"{OUT}/quantile_cv_ships.csv") else "base"
    rd = lambda n: pd.read_csv(f"{OUT}/{n}.csv", keep_default_na=False, na_values=[""])
    fb = rd("fair_baseline_cv"); qc = rd(f"quantile_cv_{feat}")
    qb = rd("quantile_cv_base")[KEYS + ["point"]].rename(columns={"point": "point_base"})
    d = fb.merge(qc, on=KEYS, suffixes=("", "_q")).merge(qb, on=KEYS)
    y, g, st = d.bt_wind_kt.values, d.sid.values, d.step.values
    lab = f"base{' + SHIPS' if feat == 'ships' else ''}"
    # the datasets with their features, in the row order of the prediction files, for the nested refits
    df_b, feats_b = qm.load(False); df_f, feats_f = qm.load(feat == "ships")
    for x in (df_b, df_f):
        assert len(x) == len(d) and (x.sid.values == g).all() and (x.step.values == st).all() and (x.init.values == d.init.values).all()
    pts = [("raw AIFS", "vmax_kt"), ("GBM (point, base features)", "point_base"), ("plain MLP", "erm600"),
           ("tuned MLP", "erm_tuned"), ("tuned MLP + quantile mapping", "erm_tuned_qm"), ("eta", "eta")]
    if "eta_es" in d.columns:
        pts.append(("eta, iterations chosen in-fold", "eta_es"))
    if feat == "ships":
        pts.append((f"GBM (point, {lab})", "point"))
    models = [(f"{n} + conformal", wrap_cv(d[c].values, y, g, st), d[c].values) for n, c in pts]
    sp = qm.cv_splits(df_b)
    models.append(("GBM (point, base features) + conformal, nested", wrap_nested(df_b, feats_b, d.point_base.values, sp), d.point_base.values))
    if feat == "ships":
        models.append((f"GBM (point, {lab}) + conformal, nested", wrap_nested(df_f, feats_f, d.point.values, sp), d.point.values))
    if "mw50" in d.columns:
        models.append(("quantile GBM median + conformal, nested", d[MWCOLS].values, d.q50.values))
    models.append((f"quantile GBM ({lab})", d[QCOLS].values, d.q50.values))
    rows = table("storm-grouped CV, conformal residual distribution for every point model", d, models,
                 ref="GBM (point, base features) + conformal")
    if os.path.exists(f"{OUT}/quantile_holdout_{feat}.csv"):
        h = rd(f"quantile_holdout_{feat}")
        hd = df_f.merge(h[KEYS], on=KEYS, how="left", indicator=True)
        assert len(hd) == len(df_f)
        te = (hd._merge == "both").values; tr = qm.train_mask(df_f)
        assert te.sum() == len(h) and not (te & tr).any()
        hx = df_f[te].reset_index(drop=True)
        h = hx[KEYS + ["vmax_kt"]].merge(h, on=KEYS)   # holdout rows in the dataset's order, with the raw forecast
        yt, stt = df_f.bt_wind_kt.values[tr], df_f.step.values[tr]
        raw = np.sort(h.vmax_kt.values[:, None] + offsets(yt - df_f.vmax_kt.values[tr], stt)[band_of(h.step.values)], axis=1)
        p_all = np.full(len(df_f), np.nan); p_all[te] = h.point.values
        gbm = wrap_nested(df_f, feats_f, p_all, [(tr, te)])[te]
        hm = [("raw AIFS + conformal (2025 errors)", raw, h.vmax_kt.values),
              (f"GBM (point, {lab}) + conformal, nested (2025 only)", gbm, h.point.values)]
        if "mw50" in h.columns:
            hm.append(("quantile GBM median + conformal, nested (2025 only)", h[MWCOLS].values, h.q50.values))
        hm.append((f"quantile GBM ({lab})", h[QCOLS].values, h.q50.values))
        rows += table("temporal holdout 2025->2026, calibration errors from 2025 only", h, hm, ref=hm[1][0])
    pd.DataFrame(rows).to_csv(f"{OUT}/point_conformal_cv.csv", index=False)

if __name__ == "__main__":
    main()
