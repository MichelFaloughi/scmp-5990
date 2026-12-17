"""Controls for the archive test of recal_archive.py (set-up B, one training season), asked for in review.

  null      what within-season tail error and how many lopsided seasons would the constant offsets show if
            there were no season effect at all: the storms are shuffled across seasons (season sizes kept)
  random    the same quantile GBM trained on a random set of storms from the other years, as many as the
            previous season had: is the lopsidedness a shift from one season to the next, or the noise of
            fitting model and offsets on about 35 storms?
  others    online tracking in which a storm's forecasts ignore the updates from its own earlier cases

Run from core/:  OMP_NUM_THREADS=1 python recal_controls.py   (fits 19 small models once, a few minutes)
"""
import os
import numpy as np, pandas as pd
import quantile as qm, recal
import recal_archive as ra
from recal_archive import OUT, YEARS, FEATS, LO, HI, piece, load, gfs_cases
from quantile import crps_from_quantiles, storm_boot, fmt

def season_tails(P, y, yr):
    per = np.array([(recal.lt(y[yr == t], P[yr == t, LO]).mean(), recal.lt(-y[yr == t], -P[yr == t, HI]).mean()) for t in np.unique(yr)])
    tail = (np.abs(per[:, 0] - 0.1) + np.abs(per[:, 1] - 0.1)) / 2
    lop = (np.maximum(per[:, 0], per[:, 1]) >= 2 * np.maximum(np.minimum(per[:, 0], per[:, 1]), 1e-9)).sum()
    return 100 * tail.mean(), 100 * tail.max(), int(lop)

def fit_random(d, yr):
    f = f"{OUT}/gfs_rand_{yr}.npz"
    if os.path.exists(f):
        return
    n = d[d.year == yr - 1].atcf_id.nunique()
    pool = np.array(sorted(d[d.year != yr].atcf_id.unique()))
    a = d[d.atcf_id.isin(np.random.default_rng(yr).choice(pool, n, replace=False))]; b = d[d.year == yr]
    X, y, g = a[FEATS].values, a.res.values, a.atcf_id.values; w = np.ones(len(a))
    np.savez_compressed(f, Pte=qm.fit_quantiles(X, y, w, b[FEATS].values), Pin=qm.inner_oof(X, y, w, g), idx=a.index.values)

if __name__ == "__main__":
    from joblib import Parallel, delayed
    fc, bt = load(); d = gfs_cases(fc, bt)
    pairs = []
    for yr in YEARS:
        f = f"{OUT}/gfs_{yr}_1.npz"
        if os.path.exists(f):
            c = np.load(f); pairs.append((yr, piece(d[d.year == yr - 1], c["Pin"]), piece(d[d.year == yr], c["Pte"])))
    y = np.concatenate([te["y"] for _, _, te in pairs]); g = np.concatenate([te["g"] for _, _, te in pairs])
    yr = np.concatenate([te["year"] for _, _, te in pairs])
    P = {"constant": np.concatenate([recal.m_const(a, b) for _, a, b in pairs]),
         "online": np.concatenate([recal.m_online(a, b) for _, a, b in pairs]),
         "online, other storms only": np.concatenate([recal.m_online(a, b, others_only=True) for _, a, b in pairs])}
    cref = crps_from_quantiles(P["constant"], y)
    print(f"set-up B, one training season: {len(pairs)} test seasons, {len(y)} cases, {len(np.unique(g))} storms")
    print(f"{'offsets':28s} {'below':>6s} {'above':>6s} {'tail error':>10s} {'worst':>6s} {'lopsided':>8s}   CRPS minus constant")
    for n, p in P.items():
        s = recal.scores(p, y); t = season_tails(p, y, yr); dd = crps_from_quantiles(p, y) - cref
        print(f"{n:28s} {100 * s['below']:6.1f} {100 * s['above']:6.1f} {t[0]:10.1f} {t[1]:6.1f} {t[2]:8d}   " + ("" if n == "constant" else fmt(dd.mean(), storm_boot(dd, g))))

    # null: no season effect
    storms, inv = np.unique(g, return_inverse=True); s_yr = pd.Series(yr).groupby(inv).first().values
    rng = np.random.default_rng(0); null = {k: [] for k in P}
    for _ in range(500):
        fake = rng.permutation(s_yr)[inv]
        for k in P:
            null[k].append(season_tails(P[k], y, fake))
    print("\nnull, storms shuffled across seasons (500 shuffles): mean tail error, lopsided seasons [2.5, 50, 97.5 percentiles]")
    for k in P:
        v = np.array(null[k]); q = lambda c: np.percentile(v[:, c], [2.5, 50, 97.5])
        print(f"{k:28s} tail error {q(0)[1]:.1f} [{q(0)[0]:.1f}, {q(0)[2]:.1f}]   lopsided {q(2)[1]:.0f} [{q(2)[0]:.0f}, {q(2)[2]:.0f}]")

    obs = season_tails(P["constant"], y, yr)[0]; v = np.array(null["constant"])[:, 0]
    print(f"share of shuffles in which the constant offsets reach the observed tail error ({obs:.1f}): {(v >= obs).mean():.3f}")

    # paired tests on the per-season tail error: the seasons are the units (resampled for the interval, signed-rank test)
    from scipy.stats import wilcoxon
    per = lambda p: np.array([season_tails(p[yr == t], y[yr == t], yr[yr == t])[0] for t in np.unique(yr)])
    base = per(P["constant"]); rng = np.random.default_rng(1)
    print("\npaired tests on the tail error per season, each set of offsets minus the constant ones (points):")
    for k in list(P)[1:]:
        diff = per(P[k]) - base
        b = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        print(f"{k:28s} {diff.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}] (seasons resampled); "
              f"lower in {(diff < 0).sum()} of {len(diff)} seasons, signed-rank p = {wilcoxon(diff).pvalue:.1e}")

    # random training storms from the other years
    Parallel(n_jobs=5)(delayed(fit_random)(d, t) for t, _, _ in pairs)
    Pr, Po = [], []
    for t, _, te in pairs:
        c = np.load(f"{OUT}/gfs_rand_{t}.npz"); a = piece(d.loc[c["idx"]], c["Pin"]); b = dict(te); b["P"] = c["Pte"]; b["R"] = b["y"][:, None] - b["P"]
        b["med"] = d[d.year == t].vmax_kt.values + c["Pte"][:, recal.MED]
        Pr.append(recal.m_const(a, b)); Po.append(recal.m_online(a, b))
    print("\nsame model trained on random storms from the other years (as many as the previous season had):")
    for n, p in (("constant", np.concatenate(Pr)), ("online", np.concatenate(Po))):
        s = recal.scores(p, y); t = season_tails(p, y, yr)
        print(f"{n:28s} {100 * s['below']:6.1f} {100 * s['above']:6.1f} {t[0]:10.1f} {t[1]:6.1f} {t[2]:8d}   CRPS {s['crps']:.2f} (previous-season training, constant: {cref.mean():.2f})")
