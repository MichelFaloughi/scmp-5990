"""The recalibration methods of recal.py on twenty seasons of NHC forecasts.

The AIFS record is eighteen months, one calibration season and one test season, which cannot tell
recalibration methods apart. The NHC ATCF archive (pipeline/fetch_nhc_archive.py) gives the same
situation nineteen times over: calibrate on one season, forecast the next.

Two set-ups, both scored on the North Atlantic and East Pacific together, 2006 to 2024 as test seasons:

A. An operational point forecast (the official forecast, Decay-SHIPS, LGEM, the consensus, HWRF, GFS)
   wrapped in a distribution of its own errors from the calibration season. Leads 12 to 120 h.
B. The analogue of this project: a quantile GBM that corrects the raw GFS intensity (the tracker output
   AVNO, as weak a starting point as raw AIFS) from features available at forecast time, trained on one
   season, with out-of-fold errors from an inner storm-grouped 5-fold, then tested on the next season.
   Initializations at 00 and 12 UTC, leads 6 to 120 h, as in the AIFS dataset.

Each recalibration method (constant offsets, storms weighted equally, offsets by intensity class,
linear in lead and intensity, online) is applied to the same raw quantiles.

Run from core/:  python recal_archive.py fit     (set-up B model fits, cached in data/out/archive/)
                 python recal_archive.py         (both set-ups, prints the tables)
"""
import os, sys
import numpy as np, pandas as pd
import quantile as qm
import recal
from quantile import Q, QCOLS, band_of, crps_from_quantiles, storm_boot, fmt
from recal import LO, HI, MED

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = os.path.join(HERE, "..", "data", "atcf_archive")
OUT = os.path.join(HERE, "..", "data", "out", "archive")
TROPICAL = {"TD", "TS", "HU", "SS", "SD"}
YEARS = range(2006, 2025)
ETAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)

def load():
    fc = pd.read_csv(f"{ARCH}/forecasts.csv"); bt = pd.read_csv(f"{ARCH}/best.csv")
    for d, c in ((fc, "init"), (bt, "time")):
        d[c] = pd.to_datetime(d[c].astype(str), format="%Y%m%d%H")
    return fc, bt

def cases(fc, bt, tech, leads, hours=None):
    """One row per (storm, init, lead) of a forecast aid with the verifying best-track wind. Kept when the
    best track has a tropical or subtropical cyclone at the init and at the valid time (NHC's rule)."""
    d = fc[(fc.tech == tech) & fc.lead.isin(leads)].copy()
    if hours is not None:
        d = d[d.init.dt.hour.isin(hours)]
    d["valid"] = d.init + pd.to_timedelta(d.lead, unit="h")
    b = bt.set_index(["atcf_id", "time"])
    at = lambda t, col: b[col].reindex(pd.MultiIndex.from_arrays([d.atcf_id, t])).values
    d["obs"] = at(d.valid, "vmax_kt"); d["obs0"] = at(d.init, "vmax_kt"); d["obs_m12"] = at(d.init - pd.to_timedelta(12, unit="h"), "vmax_kt")
    d["pres0"] = at(d.init, "pmin_hpa")
    ok = pd.Series(at(d.valid, "stage")).isin(TROPICAL).values & pd.Series(at(d.init, "stage")).isin(TROPICAL).values
    d = d[ok & d.obs.notna() & d.obs0.notna()].copy()
    f0 = fc[(fc.tech == tech) & (fc.lead == 0)].set_index(["atcf_id", "init"])
    k = pd.MultiIndex.from_arrays([d.atcf_id, d.init])
    d["f0"] = f0.vmax_kt.reindex(k).values; d["lat0"] = f0.lat.reindex(k).values
    d["year"] = d.atcf_id.str[4:8].astype(int); d["is_ep"] = (d.atcf_id.str[:2] == "EP").astype(float)
    return d.sort_values(["init", "atcf_id", "lead"]).reset_index(drop=True)

def piece(d, P):
    """The dict of arrays that recal.py's methods take."""
    y = (d.obs - d.vmax_kt).values
    return dict(P=P, y=y, R=y[:, None] - P, band=band_of(d.lead.values), step=d.lead.values.astype(float), g=d.atcf_id.values,
                med=d.vmax_kt.values + P[:, MED], init=d.init.values, valid=d.valid.values, flags=["is_ep"], is_ep=d.is_ep.values,
                use_flags=True, year=d.year.values)

def methods():
    m = [("constant per lead band", recal.m_const), ("storms weighted equally", recal.m_storm_equal),
         ("lead band x intensity class", recal.m_binned), ("linear in lead and intensity", recal.m_linear),
         ("online, pooled re-estimate", lambda a, b: recal.m_online(a, b, pool=True))]
    m += [(f"online tracking, step {e:g}", lambda a, b, e=e: recal.m_online(a, b, eta=e)) for e in ETAS]
    return m + [(f"storms equal + online, step {e:g}", lambda a, b, e=e: recal.m_equal_online(a, b, eta=e)) for e in (0.1,)]

def run(pairs, label, save=None):
    """pairs: list of (test year, training piece, test piece)."""
    ms = methods()
    res = {n: [] for n, _ in ms}; raw = []
    for yr, tr, te in pairs:
        raw.append(np.sort(te["P"], axis=1))
        for n, f in ms:
            res[n].append(f(tr, te))
    y = np.concatenate([te["y"] for _, _, te in pairs]); g = np.concatenate([te["g"] for _, _, te in pairs])
    yr = np.concatenate([te["year"] for _, _, te in pairs])
    print(f"\n=== {label}: {len(pairs)} test seasons, {len(y)} cases, {len(np.unique(g))} storms ===")
    print(f"{'method':30s} {'below':>6s} {'above':>6s} {'in':>6s} {'width':>6s} {'cal':>5s} {'CRPS':>6s}  {'CRPS minus constant':>22s}  "
          f"{'better in':>9s}  {'tail error by season: mean':>26s} {'worst':>6s}  {'seasons off by 2x':>17s}")
    ref = np.concatenate(res[ms[0][0]]); cref = crps_from_quantiles(ref, y)
    table = []
    for n in ["no recalibration"] + [n for n, _ in ms]:
        P = np.concatenate(raw) if n == "no recalibration" else np.concatenate(res[n])
        s = recal.scores(P, y); c = crps_from_quantiles(P, y)
        per = []
        for t in np.unique(yr):
            m = yr == t
            per.append((recal.lt(y[m], P[m, LO]).mean(), recal.lt(-y[m], -P[m, HI]).mean(), c[m].mean() - cref[m].mean()))
        per = np.array(per)
        tail = (np.abs(per[:, 0] - 0.1) + np.abs(per[:, 1] - 0.1)) / 2
        lop = ((np.maximum(per[:, 0], per[:, 1]) >= 2 * np.maximum(np.minimum(per[:, 0], per[:, 1]), 1e-9))).sum()
        d = c - cref
        diff = "" if n == ms[0][0] else fmt(d.mean(), storm_boot(d, g))
        wins = "" if n == ms[0][0] else f"{(per[:, 2] < 0).sum()}/{len(per)}"
        print(f"{n:30s} {100 * s['below']:6.1f} {100 * s['above']:6.1f} {100 * s['inside']:6.1f} {s['width']:6.1f} {100 * s['cal']:5.1f} "
              f"{s['crps']:6.2f}  {diff:>22s}  {wins:>9s}  {100 * tail.mean():26.1f} {100 * tail.max():6.1f}  {lop:10d}/{len(per)}")
        table.append(dict(setup=label, method=n, below=s["below"], above=s["above"], inside=s["inside"], width=s["width"], cal=s["cal"],
                          crps=s["crps"], tail_mean=tail.mean(), tail_max=tail.max(), lopsided=lop, seasons=len(per)))
        if save is not None and n in ("constant per lead band", "storms weighted equally", "online tracking, step 0.1", "online, pooled re-estimate"):
            pd.DataFrame({"year": np.unique(yr), "below": per[:, 0], "above": per[:, 1], "dcrps": per[:, 2]}).assign(method=n, setup=save) \
                .to_csv(f"{OUT}/seasons_{save}_{n.replace(' ', '_').replace(',', '').replace('.', 'p')}.csv", index=False)
    return table

# ---- set-up A: operational point forecasts ------------------------------------------------------

LEADS_A = [12, 24, 36, 48, 72, 96, 120]

def setup_a(fc, bt, techs=("OFCL", "DSHP", "LGEM", "IVCN", "HWFI", "AVNO"), nback=1):
    out = []
    for tech in techs:
        d = cases(fc, bt, tech, LEADS_A)
        pairs = []
        for yr in YEARS:
            a, b = d[(d.year < yr) & (d.year >= yr - nback)], d[d.year == yr]
            if a.atcf_id.nunique() < 10 or b.atcf_id.nunique() < 5:
                continue
            pa, pb = piece(a, np.zeros((len(a), len(Q)))), piece(b, np.zeros((len(b), len(Q))))
            # a point forecast has no lead dependence of its own, so its offsets are per lead, not per lead band
            pa["band"], pb["band"] = np.searchsorted(LEADS_A, a.lead.values), np.searchsorted(LEADS_A, b.lead.values)
            pairs.append((yr, pa, pb))
        keep = recal.BANDS; recal.BANDS = list(LEADS_A)
        out += run(pairs, f"A, {tech} wrapped in last {nback} season{'s' if nback > 1 else ''}' errors, offsets per lead", save=f"A_{tech}_{nback}")
        recal.BANDS = keep
    return out

# ---- set-up B: a learned correction of raw GFS ---------------------------------------------------

FEATS = ["lead", "lat", "lon", "is_ep", "doy_sin", "doy_cos", "vmax_kt", "f0", "dvmax", "runmax", "obs0", "pres0", "dobs12", "init_bias"]

def gfs_cases(fc, bt):
    d = cases(fc, bt, "AVNO", list(range(6, 121, 6)), hours=(0, 12))
    d = d[d.f0.notna()].copy()
    d["dvmax"] = d.vmax_kt - d.f0; d["init_bias"] = d.f0 - d.obs0; d["dobs12"] = d.obs0 - d.obs_m12
    d["runmax"] = d.groupby(["atcf_id", "init"]).vmax_kt.cummax()
    doy = d.init.dt.dayofyear.values
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    d["res"] = d.obs - d.vmax_kt
    return d.reset_index(drop=True)

def fit_year(d, yr, nback):
    a, b = d[(d.year < yr) & (d.year >= yr - nback)], d[d.year == yr]
    X, y, g = a[FEATS].values, a.res.values, a.atcf_id.values; w = np.ones(len(a))
    Pte = qm.fit_quantiles(X, y, w, b[FEATS].values)
    Pin = qm.inner_oof(X, y, w, g)
    pt = qm.HGB(random_state=0, **qm.PARAMS).fit(X, y).predict(b[FEATS].values)
    np.savez_compressed(f"{OUT}/gfs_{yr}_{nback}.npz", Pte=Pte, Pin=Pin, point=pt)
    return yr, len(a), len(b)

def setup_b_fit(fc, bt, nback=1, jobs=5):
    from joblib import Parallel, delayed
    d = gfs_cases(fc, bt)
    todo = [yr for yr in YEARS if not os.path.exists(f"{OUT}/gfs_{yr}_{nback}.npz")]
    for r in Parallel(n_jobs=jobs)(delayed(fit_year)(d, yr, nback) for yr in todo):
        print(f"fitted test season {r[0]}: {r[1]} training cases, {r[2]} test cases", flush=True)

def setup_b(fc, bt, nback=1):
    d = gfs_cases(fc, bt)
    pairs, rows = [], []
    for yr in YEARS:
        f = f"{OUT}/gfs_{yr}_{nback}.npz"
        if not os.path.exists(f):
            continue
        c = np.load(f); a, b = d[(d.year < yr) & (d.year >= yr - nback)], d[d.year == yr]
        pairs.append((yr, piece(a, c["Pin"]), piece(b, c["Pte"])))
        rows.append((yr, a.atcf_id.nunique(), b.atcf_id.nunique(), len(b), np.abs(b.res).mean(), np.abs(b.res - c["point"]).mean(),
                     np.abs(b.res - c["Pte"][:, MED]).mean(), (b.res.values < c["Pte"][:, MED]).mean()))
    r = pd.DataFrame(rows, columns=["year", "train_storms", "test_storms", "cases", "mae_raw", "mae_point", "mae_median", "below_median"])
    print(f"\nB, the learned correction of raw GFS, one row per test season (trained on the previous {nback}):")
    print(r.round(2).to_string(index=False))
    print(f"pooled MAE: raw GFS {np.average(r.mae_raw, weights=r.cases):.2f}, point GBM {np.average(r.mae_point, weights=r.cases):.2f}, "
          f"quantile median {np.average(r.mae_median, weights=r.cases):.2f}; share of observations below the raw median by season: "
          f"{100 * r.below_median.min():.0f} to {100 * r.below_median.max():.0f}%")
    return run(pairs, f"B, quantile GBM correcting raw GFS, trained on the previous {nback} season{'s' if nback > 1 else ''}", save=f"B_{nback}")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fc, bt = load()
    if "fit" in sys.argv:
        for nb in (1, 3):
            setup_b_fit(fc, bt, nb)
        sys.exit()
    t = []
    for nb in (1, 3):
        t += setup_b(fc, bt, nb)
    for nb in (1, 3):
        t += setup_a(fc, bt, nback=nb)
    pd.DataFrame(t).to_csv(f"{OUT}/recal_archive_summary.csv", index=False)
