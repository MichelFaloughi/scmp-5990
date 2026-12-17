"""Recalibration study: where the lopsided intervals come from, and what repairs them.

quantile.py recalibrates its quantile GBM with one constant offset per quantile level and lead band,
taken from out-of-fold errors on the training storms. On the 2026 holdout that gives 81% coverage of the
nominal 80% interval made of 17.5% of observations below the 10% level and 1.0% above the 90% level.
This script works from the cached raw quantiles (recal_cache.py), so no model is refitted, and asks:

1. Influence. Do the offsets hang on one or two training storms? Leave each storm out of the
   calibration set in turn, weight storms equally, and count the storms behind each tail.
2. Covariates. Let the offset depend on lead, predicted intensity and basin, either in bins or
   through a linear quantile regression of the out-of-fold error.
3. Online. Update the offsets as forecasts verify, each quantile level on its own (so the two tails
   move separately), using only cases whose valid time has passed when a forecast is issued.

Run from core/:  python recal.py                 (SCMP_DATA=global for the all-basin set)
Writes data/out[/global]/recal_{split}.csv with the quantiles of every method.
"""
import os, sys
import numpy as np, pandas as pd
import quantile as qm
from quantile import Q, QCOLS, OUT, BANDS, band_of, crps_from_quantiles, storm_boot, fmt
from common import DATASET

MED, LO, HI = 4, 2, 6          # columns of the 50, 10 and 90% levels in Q
ETA = 0.1                      # online step (kt per verified case); best CRPS on the NHC archive (recal_archive.py, set-up B)

def lt(y, q):
    """1{y < q}, with an exact tie counted as one half. Ties never occur for the learned quantiles; they are
    common when a point forecast and the best track are both on a 5 kt grid (the official forecast)."""
    return (y < q) + 0.5 * (y == q)

# ---- offsets ---------------------------------------------------------------------------------

def wquantile(x, q, w=None):
    """Quantile of x at level q with case weights w (inverse of the weighted empirical CDF, interpolated)."""
    if w is None:
        return np.quantile(x, q)
    o = np.argsort(x); x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q, c, x)

def offsets(R, bands, w=None):
    """Offsets per lead band and level: the level-q quantile of the out-of-fold error at that level."""
    return np.array([[wquantile(R[bands == k, j], q, None if w is None else w[bands == k]) for j, q in enumerate(Q)]
                     for k in range(len(BANDS))])

def storm_weights(g, bands):
    """Weights that give every storm the same total weight inside each lead band."""
    w = np.zeros(len(g))
    for k in range(len(BANDS)):
        m = bands == k
        _, inv, cnt = np.unique(g[m], return_inverse=True, return_counts=True)
        w[m] = 1.0 / cnt[inv]
    return w

def m_const(tr, te):
    return np.sort(te["P"] + offsets(tr["R"], tr["band"])[te["band"]], axis=1)

def m_storm_equal(tr, te):
    return np.sort(te["P"] + offsets(tr["R"], tr["band"], storm_weights(tr["g"], tr["band"]))[te["band"]], axis=1)

def m_binned(tr, te, nbin=3):
    """Offsets per lead band and per class of predicted intensity (classes are equal-count bins of the
    training cases' predicted median wind within the band)."""
    out = np.empty_like(te["P"])
    for k in range(len(BANDS)):
        a, b = tr["band"] == k, te["band"] == k
        cuts = np.quantile(tr["med"][a], np.arange(1, nbin) / nbin)
        ca, cb = np.digitize(tr["med"][a], cuts), np.digitize(te["med"][b], cuts)
        off = np.array([[np.quantile(tr["R"][a][ca == c, j], q) for j, q in enumerate(Q)] for c in range(nbin)])
        out[b] = te["P"][b] + off[cb]
    return np.sort(out, axis=1)

def design(d, cols):
    return np.column_stack([d[c] for c in cols])

def m_linear(tr, te, cols=("step", "med")):
    """Offset as a linear function of the covariates: for each level, a linear quantile regression of the
    out-of-fold error at that level, on lead and predicted median plus the basin indicators that vary in the
    training rows (is_ep on two basins; none on the cross-basin and leave-one-basin-out splits)."""
    from sklearn.linear_model import QuantileRegressor
    cols = list(cols) + [c for c in tr["flags"] if tr[c].std() > 0 and te[c].std() + abs(te[c].mean() - tr[c].mean()) > 0 and tr["use_flags"]]
    A, B = design(tr, cols), design(te, cols)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    A, B = (A - mu) / sd, (B - mu) / sd
    out = np.empty_like(te["P"])
    for j, q in enumerate(Q):
        r = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(A, tr["R"][:, j])
        out[:, j] = te["P"][:, j] + r.predict(B)
    return np.sort(out, axis=1)

def m_online(tr, te, eta=ETA, start=None, pool=False, others_only=False):
    """Offsets updated as forecasts verify. A forecast issued at init time T is corrected with offsets that
    have seen only the test cases whose valid time is at or before T. Each level and lead band has its own
    offset, moved by eta * (q - 1{obs < raw quantile + offset at the time of the update}) per verified case,
    the subgradient step on the pinball loss (quantile tracking; the indicator uses the current offset, not
    the quantile as it was issued); the lower and upper levels therefore adapt separately. With pool=True the
    offsets are instead re-estimated from the training errors plus all verified test errors. With others_only=True
    a storm's forecasts leave out the updates that came from its own earlier cases (a control: is the gain a
    drift shared by the season's storms, or the persistence of one storm's errors?)."""
    off = offsets(tr["R"], tr["band"]) if start is None else start.copy()
    own = {}
    out = np.empty_like(te["P"]); y = te["y"]
    order = np.argsort(te["valid"], kind="stable"); seen = 0
    Rtr = [tr["R"][tr["band"] == k] for k in range(len(BANDS))]; Rnew = [[] for _ in BANDS]
    for T in np.unique(te["init"]):
        new = []
        while seen < len(order) and te["valid"][order[seen]] <= T:
            new.append(order[seen]); seen += 1
        for i in new:
            k = te["band"][i]
            if pool:
                Rnew[k].append(y[i] - te["P"][i])
            else:
                step = eta * (Q - lt(y[i], te["P"][i] + off[k]))
                off[k] += step
                if others_only:
                    own.setdefault(te["g"][i], np.zeros_like(off))[k] += step
        if pool and new:
            for k in range(len(BANDS)):
                if Rnew[k]:
                    R = np.vstack([Rtr[k], np.array(Rnew[k])])
                    off[k] = [np.quantile(R[:, j], q) for j, q in enumerate(Q)]
        m = te["init"] == T
        out[m] = te["P"][m] + off[te["band"][m]]
        if others_only:
            for i in np.where(m)[0]:
                if te["g"][i] in own:
                    out[i] -= own[te["g"][i]][te["band"][i]]
    return np.sort(out, axis=1)

def m_equal_online(tr, te, eta=ETA):
    """Online tracking started from the offsets that weight calibration storms equally."""
    return m_online(tr, te, eta=eta, start=offsets(tr["R"], tr["band"], storm_weights(tr["g"], tr["band"])))

# ---- scoring ---------------------------------------------------------------------------------

def scores(P, y):
    """P are residual quantiles, y the observed residual."""
    below, above = lt(y, P[:, LO]).mean(), lt(-y, -P[:, HI]).mean()
    return dict(below=below, above=above, inside=1 - below - above,
                width=(P[:, HI] - P[:, LO]).mean(), crps=crps_from_quantiles(P, y).mean(),
                cal=np.abs(lt(y[:, None], P).mean(0) - Q).mean(), bias50=lt(y, P[:, MED]).mean())

def line(name, P, y, g, ref=None):
    s = scores(P, y)
    lo = storm_boot((y < P[:, LO]).astype(float), g); hi = storm_boot((y > P[:, HI]).astype(float), g)
    txt = (f"{name:34s} {100 * s['below']:5.1f} [{100 * lo[0]:4.1f},{100 * lo[1]:5.1f}]  {100 * s['above']:5.1f} [{100 * hi[0]:4.1f},{100 * hi[1]:5.1f}]  "
           f"{100 * s['inside']:5.1f}  {100 * s['bias50']:5.1f}  {s['width']:6.1f}  {100 * s['cal']:5.1f}  {s['crps']:6.2f}")
    if ref is not None:
        d = crps_from_quantiles(P, y) - crps_from_quantiles(ref, y)
        txt += "   " + fmt(d.mean(), storm_boot(d, g))
    return txt

HEAD = (f"{'method':34s} {'below q10 [95% CI]':>19s}  {'above q90 [95% CI]':>19s}  {'in':>5s}  {'<q50':>5s}  {'width':>6s}  "
        f"{'cal':>5s}  {'CRPS':>6s}   CRPS minus constant")

# ---- data ------------------------------------------------------------------------------------

def frames(df, c, s):
    """Training and test pieces of split s as dicts of arrays."""
    y = df.res_v.values; st = df.step.values; v = df.vmax_kt.values
    init = pd.to_datetime(df.init).values; valid = init + pd.to_timedelta(st, unit="h").values
    flags = [f for f in qm.BASIN_FLAGS if f in df.columns]
    out = []
    for idx, P in ((c[f"tr{s}"], c[f"Pin{s}"]), (c[f"te{s}"], c[f"Pte{s}"])):
        d = dict(P=P, y=y[idx], R=y[idx][:, None] - P, band=band_of(st[idx]), step=st[idx].astype(float), g=df.sid.values[idx],
                 med=v[idx] + P[:, MED], init=init[idx], valid=valid[idx], idx=idx, flags=flags, name=df.name.values[idx],
                 v2=df.aifs_v2.values[idx], basin=df.basin.values[idx], obs=df.bt_wind_kt.values[idx])
        for f in flags:
            d[f] = df[f].values[idx].astype(float)
        out.append(d)
    out[0]["use_flags"] = True
    return out

# ---- the three questions ---------------------------------------------------------------------

def influence(tr, te, top=6):
    """Leave one training storm out of the calibration set at a time."""
    base = scores(m_const(tr, te), te["y"])
    rows = []
    for s in np.unique(tr["g"]):
        k = tr["g"] != s
        P = np.sort(te["P"] + offsets(tr["R"][k], tr["band"][k])[te["band"]], axis=1)
        sc = scores(P, te["y"])
        rows.append((tr["name"][tr["g"] == s][0], s, (~k).sum(), tr["obs"][~k].max(), sc["below"], sc["above"], sc["width"], sc["crps"]))
    r = pd.DataFrame(rows, columns=["name", "sid", "cases", "peak_kt", "below", "above", "width", "crps"])
    print(f"  with all {len(r)} calibration storms: below q10 {100 * base['below']:.1f}%, above q90 {100 * base['above']:.1f}%, width {base['width']:.1f} kt, CRPS {base['crps']:.2f}")
    print(f"  leaving one storm out: below q10 from {100 * r.below.min():.1f} to {100 * r.below.max():.1f}%, above q90 from "
          f"{100 * r.above.min():.1f} to {100 * r.above.max():.1f}%, width from {r.width.min():.1f} to {r.width.max():.1f} kt")
    r["move"] = (r.below - base["below"]).abs() + (r.above - base["above"]).abs()
    print(f"  the {top} most influential storms (name, cases, peak kt -> below, above, width without it):")
    for _, x in r.sort_values("move", ascending=False).head(top).iterrows():
        print(f"    {x['name']:12s} {x.cases:5d} {x.peak_kt:5.0f}  -> {100 * x.below:5.1f}% {100 * x.above:5.1f}% {x.width:6.1f}")
    # how many storms sit behind each tail of the calibration errors
    off = offsets(tr["R"], tr["band"])
    for nm, j, sign in (("lower (10%)", LO, -1), ("upper (90%)", HI, 1)):
        beyond = sign * (tr["R"][:, j] - off[tr["band"], j]) > 0
        cnt = pd.Series(tr["g"][beyond]).value_counts()          # by storm id: several storms can share a name (UNNAMED)
        nm_of = dict(zip(tr["g"], tr["name"])); cnt.index = [nm_of[i] for i in cnt.index]
        sh = cnt / cnt.sum()
        print(f"  calibration errors beyond the {nm} offset: {beyond.sum()} cases from {len(cnt)} storms, effective number "
              f"{1 / (sh ** 2).sum():.1f}; largest shares " + ", ".join(f"{n} {100 * v:.0f}%" for n, v in sh.head(3).items()))
    return r

def pairs_out(tr, te):
    """Leave every pair of calibration storms out: the range of the two tail shares, and the most influential pair."""
    ids = np.unique(tr["g"]); nm = dict(zip(tr["g"], tr["name"])); rows = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            k = (tr["g"] != a) & (tr["g"] != b)
            P = te["P"] + offsets(tr["R"][k], tr["band"][k])[te["band"]]
            rows.append((nm[a], nm[b], lt(te["y"], P[:, LO]).mean(), lt(-te["y"], -P[:, HI]).mean(), (P[:, HI] - P[:, LO]).mean()))
    r = pd.DataFrame(rows, columns=["a", "b", "below", "above", "width"])
    x = r.loc[r.above.idxmax()]
    print(f"  leaving two storms out ({len(r)} pairs): below q10 from {100 * r.below.min():.1f} to {100 * r.below.max():.1f}%, above q90 from "
          f"{100 * r.above.min():.1f} to {100 * r.above.max():.1f}%; the pair that raises the upper share most is {x.a} + {x.b}: "
          f"below {100 * x.below:.1f}%, above {100 * x.above:.1f}%, width {x.width:.1f} kt")
    return r

def tail_tests(res, y, g, base="constant per lead band (current)", nboot=2000):
    """Paired storm bootstrap on the two tail shares: the asymmetry (below q10 minus above q90) of each set of offsets,
    and the tail error (mean distance of the two shares from 10%) of each alternative minus that of the constant offsets."""
    r = np.random.default_rng(0); u = np.unique(g); idx = {x: np.where(g == x)[0] for x in u}
    draws = [np.concatenate([idx[x] for x in r.choice(u, len(u))]) for _ in range(nboot)]
    ind = {k: (lt(y, P[:, LO]), lt(-y, -P[:, HI])) for k, P in res.items()}
    asym = lambda k, i: ind[k][0][i].mean() - ind[k][1][i].mean()
    terr = lambda k, i: (abs(ind[k][0][i].mean() - 0.1) + abs(ind[k][1][i].mean() - 0.1)) / 2
    al = np.arange(len(y)); ci = lambda v: np.percentile(v, [2.5, 97.5])
    print("  paired storm bootstrap on the tail shares (points): asymmetry = below q10 minus above q90; tail error against the constant offsets")
    for k in res:
        a = ci([100 * asym(k, i) for i in draws]); txt = f"    {k:48s} asymmetry {100 * asym(k, al):+5.1f} [{a[0]:+5.1f}, {a[1]:+5.1f}]"
        if k != base:
            d = np.array([100 * (terr(k, i) - terr(base, i)) for i in draws]); c = ci(d)
            txt += f"   tail error {100 * (terr(k, al) - terr(base, al)):+5.1f} [{c[0]:+5.1f}, {c[1]:+5.1f}], lower in {100 * (d < 0).mean():.0f}% of resamples"
        print(txt)

def evaluate(df, c, split, online=False):
    n = int(c["n_splits"])
    methods = [("constant per lead band (current)", m_const), ("storms weighted equally", m_storm_equal),
               ("lead band x intensity class", m_binned), ("linear in lead and intensity", m_linear)]
    if online:
        methods += [("online, pooled re-estimate", lambda a, b: m_online(a, b, pool=True))] + \
                   [(f"online tracking, step {e:g}", lambda a, b, e=e: m_online(a, b, eta=e)) for e in (0.02, 0.05, 0.1, 0.2)] + \
                   [("storms equal + online tracking", m_equal_online),
                    (f"online tracking, step {ETA:g}, other storms only", lambda a, b: m_online(a, b, others_only=True))]
    parts = [frames(df, c, s) for s in range(n)]
    for tr, te in parts:
        if split in ("lobo", "xbasin"):
            tr["use_flags"] = False
    y = np.concatenate([te["y"] for _, te in parts]); g = np.concatenate([te["g"] for _, te in parts])
    raw = np.concatenate([np.sort(te["P"], axis=1) for _, te in parts])
    res = {name: np.concatenate([f(tr, te) for tr, te in parts]) for name, f in methods}
    print(HEAD)
    print(line("no recalibration", raw, y, g))
    ref = res[methods[0][0]]
    for name, _ in methods:
        print(line(name, res[name], y, g, None if name == methods[0][0] else ref))
    # save
    idx = np.concatenate([te["idx"] for _, te in parts])
    o = df.iloc[idx][["init", "sid", "step", "bt_wind_kt", "vmax_kt", "basin"]].reset_index(drop=True)
    short = {"constant per lead band (current)": "const", "storms weighted equally": "storm", "lead band x intensity class": "binned",
             "linear in lead and intensity": "linear", "online, pooled re-estimate": "pool", f"online tracking, step {ETA:g}": "online",
             "storms equal + online tracking": "equal_online"}
    for name, tag in short.items():
        if name in res:
            for j, q in enumerate(QCOLS):
                o[f"{tag}_{q}"] = res[name][:, j] + o.vmax_kt.values
    o.to_csv(f"{OUT}/recal_{split}.csv", index=False)
    return parts, res

if __name__ == "__main__":
    df, _ = qm.load(True, False)
    splits = [("holdout", "temporal holdout 2025 -> 2026", True), ("cv", "storm-grouped CV", False)]
    if DATASET == "global":
        splits += [("lobo", "leave-one-basin-out", False), ("xbasin", "cross-basin holdout NA+EP -> other basins", False)]
    for split, label, online in splits:
        f = f"{OUT}/recal_cache_{split}.npz"
        if not os.path.exists(f):
            continue
        c = np.load(f)
        n_te = sum(len(c[f"te{s}"]) for s in range(int(c["n_splits"])))
        print(f"\n=== {label}: {n_te} test cases ===")
        parts, res = evaluate(df, c, split, online)
        if split in ("holdout", "xbasin"):
            tr, te = parts[0]
            print("influence of single calibration storms:")
            influence(tr, te)
            pairs_out(tr, te)
            if split == "holdout":
                tail_tests(res, te["y"], te["g"])
                P = res["constant per lead band (current)"]
                print("the constant-offset intervals on the test cases, by AIFS version at init:")
                for v, nm in ((0, "AIFS 1.0 inits"), (1, "AIFS 2.0 inits")):
                    m = te["v2"] == v
                    if m.sum():
                        s = scores(P[m], te["y"][m])
                        print(f"  {nm}: {m.sum()} cases, {len(np.unique(te['g'][m]))} storms, below q10 {100 * s['below']:.1f}%, above q90 "
                              f"{100 * s['above']:.1f}%, below median {100 * s['bias50']:.1f}%, mean error of the median {np.mean(te['y'][m] - P[m, MED]):+.2f} kt")
                print(f"  training cases by AIFS version: {int((tr['v2'] == 0).sum())} on 1.0, {int((tr['v2'] == 1).sum())} on 2.0")
