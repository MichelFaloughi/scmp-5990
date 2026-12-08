"""Temporal holdout: train on 2025 inits, test on 2026 (point 4 of the
2026-09-16 checklist). This is the operational number: random storm folds let a
model train on storms from the season it is tested on; a forecaster cannot.

It is also the version-transfer probe (the bonus question): the 2025 runs are
AIFS-Single 1.0 and 1.1 and the 2026 hurricane season is 2.0 (switch 2026-05-12), so
"train 2025, test 2026" asks whether a correction learned on one base-model
version survives the next. The aifs_v2 feature is constant within each side, so
no model can learn it here. The trees never split on it; for the networks it is
set to zero on the test side too (see mlp_predict). Until 2026-11-30 it was not:
the test rows fed a 1 into first-layer weights that had never received a gradient,
which added seed-dependent noise to both networks (ERM 22.3 instead of 21.1 kt).

Usage: python pipeline/holdout.py [--iters 600]
"""
import os, sys, time

import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import correct_eta as ce
from correct import build_features, FEATURES, RI_WEIGHT
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ce.ITERS = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 600
GBM_SEEDS, MLP_SEEDS = (0, 1, 2, 3, 4), (0, 1, 2)


def gbm_predict(tr_d, te_d):
    X, y = tr_d[FEATURES].values, tr_d.res_v.values
    w = np.where(tr_d.ri.values == 1, RI_WEIGHT, 1.0)
    p = np.zeros(len(te_d))
    for s in GBM_SEEDS:
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=s)
        m.fit(X, y, sample_weight=w)
        p += m.predict(te_d[FEATURES].values) / len(GBM_SEEDS)
    return p


def mlp_predict(tr_d, te_d, use_eta):
    X_tr, X_te = tr_d[FEATURES].values.astype(np.float64), te_d[FEATURES].values.astype(np.float64)
    med = np.nanmedian(X_tr, axis=0)
    X_tr, X_te = np.where(np.isnan(X_tr), med, X_tr), np.where(np.isnan(X_te), med, X_te)
    mu, sd = X_tr.mean(0), X_tr.std(0)
    const = sd < 1e-6     # constant-in-train features (aifs_v2): their weights are never trained,
    sd[const] = 1.0       # so the input must stay at its training value (zero) on the test side too
    X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd
    X_te[:, const] = 0.0
    p = np.zeros(len(te_d))
    for s in MLP_SEEDS:
        m = ce.fit(X_tr, tr_d.res_v.values, tr_d.vmax_kt.values, tr_d.bt_wind_kt.values, s, use_eta)
        p += ce.predict(m, X_te) / len(MLP_SEEDS)
    return p


if __name__ == "__main__":
    tr = pd.read_csv(f"{ROOT}/data/tc/aifs_tracks.csv", parse_dates=["init", "valid"], keep_default_na=False, na_values=[""])
    bt = pd.read_csv(f"{ROOT}/data/tc/besttrack.csv", parse_dates=["ISO_TIME"], keep_default_na=False, na_values=[""])
    lab = build_features(tr, bt).dropna(subset=["bt_wind_kt", "obs0_wind"]).copy()
    lab = lab[lab.step > 0].reset_index(drop=True)
    lab["res_v"] = lab.bt_wind_kt - lab.vmax_kt

    tr_d = lab[lab.init.dt.year == 2025]
    te_d = lab[lab.init.dt.year == 2026].copy()
    print(f"train 2025: {len(tr_d)} cases, {tr_d.sid.nunique()} storms, RI {tr_d.ri.sum()}")
    print(f"test  2026: {len(te_d)} cases, {te_d.sid.nunique()} storms, RI {te_d.ri.sum()}"
          f"  (v2.0 inits: {(te_d.aifs_v2 == 1).mean() * 100:.0f}%)")

    t0 = time.time()
    te_d["gbm"] = te_d.vmax_kt + gbm_predict(tr_d, te_d)
    te_d["erm"] = te_d.vmax_kt + mlp_predict(tr_d, te_d, use_eta=False)
    te_d["eta"] = te_d.vmax_kt + mlp_predict(tr_d, te_d, use_eta=True)
    print(f"trained + predicted ({time.time() - t0:.0f}s)  iters={ce.ITERS}")
    te_d[["sid", "init", "step", "ri", "bt_wind_kt", "vmax_kt", "gbm", "erm", "eta"]] \
        .to_csv(f"{ROOT}/data/tc/holdout.csv", index=False)
    print("wrote data/tc/holdout.csv")

    cols = {"AIFS raw": "vmax_kt", "GBM": "gbm", "MLP ERM": "erm", "MLP eta": "eta"}
    for title, mask in [("all 2026 cases", np.ones(len(te_d), bool)), ("2026 RI cases", te_d.ri.values == 1)]:
        d = te_d[mask]
        print(f"\n--- MAE kt, {title} (n={len(d)}) ---")
        for name, c in cols.items():
            print(f"  {name:>9}: {(d[c] - d.bt_wind_kt).abs().mean():5.1f}")
    def boot(d, groups, n=2000, seed=0):   # 95% interval for the mean of d, resampling storms (as core/quantile.py)
        r = np.random.default_rng(seed); u = np.unique(groups)
        idx = {x: np.where(groups == x)[0] for x in u}
        return np.percentile([d[np.concatenate([idx[x] for x in r.choice(u, len(u))])].mean() for _ in range(n)], [2.5, 97.5])
    print("\n--- paired MAE differences (kt), storm bootstrap 95% interval ---")
    y, g = te_d.bt_wind_kt.values, te_d.sid.values
    for a, b in [("eta", "gbm"), ("eta", "erm"), ("erm", "gbm")]:
        for title, mask in [("all", np.ones(len(te_d), bool)), ("RI", te_d.ri.values == 1)]:
            d = (np.abs(y - te_d[a].values) - np.abs(y - te_d[b].values))[mask]; ci = boot(d, g[mask])
            print(f"  {a} - {b} {title:3s} {d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  ({len(np.unique(g[mask]))} storms)")
    print(f"\n--- tail: q0.99 of forecast vmax on 2026 (obs {te_d.bt_wind_kt.quantile(0.99):.0f} kt) ---")
    for name, c in cols.items():
        print(f"  {name:>9}: {te_d[c].quantile(0.99):5.1f}")
