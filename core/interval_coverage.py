"""Do the usual confidence intervals for a difference between two intensity models hold up when the
test set is a few dozen storms?

Checked on the NHC ATCF archive, 2005 to 2024 (pipeline/fetch_nhc_archive.py), where the answer over all
storms is known. For a pair of operational models at one lead: take the paired difference in absolute
error over every homogeneous case of the archive as the truth; draw 50 storms at random; build a nominal
95% interval for the difference from those storms alone, by each method; record whether it contains the
truth; repeat 2000 times. Methods: cases treated as independent; cases thinned to an effective sample
size (one per 18 h per storm, the serial-correlation rule of NHC verification); the storm bootstrap used
in this project; and a cluster-robust t interval with degrees of freedom from the effective number of
storms (the inverse Herfindahl index of the storms' case shares).

Run from core/:  python interval_coverage.py      (prints; a few minutes)
"""
import numpy as np, pandas as pd
from scipy import stats
from recal_archive import load, TROPICAL

PAIRS = [("HWFI", "DSHP", 48), ("OFCL", "IVCN", 72), ("LGEM", "DSHP", 48), ("OFCL", "DSHP", 72)]
G, NREP, NB = 50, 2000, 1000
METHODS = ["cases independent", "18 h effective size", "storm bootstrap", "cluster t, effective storms"]

def paired(fc, bt, a, b, lead):
    """Homogeneous cases of two aids at one lead with the verifying wind, tropical or subtropical at the valid time."""
    f = fc[(fc.lead == lead) & fc.tech.isin([a, b])].pivot_table(index=["atcf_id", "init"], columns="tech", values="vmax_kt").dropna().reset_index()
    f["valid"] = f.init + pd.Timedelta(hours=int(lead))
    o = bt.set_index(["atcf_id", "time"])
    k = pd.MultiIndex.from_arrays([f.atcf_id, f.valid])
    f["obs"] = o.vmax_kt.reindex(k).values; f["stage"] = o.stage.reindex(k).values
    f["obs_m24"] = o.vmax_kt.reindex(pd.MultiIndex.from_arrays([f.atcf_id, f.valid - pd.Timedelta(hours=24)])).values
    f = f[f.obs.notna() & f.stage.isin(TROPICAL)].copy()
    f["d"] = (f[a] - f.obs).abs() - (f[b] - f.obs).abs()
    f["ri"] = (f.obs - f.obs_m24) >= 30
    return f.sort_values(["atcf_id", "init"])

def thinned(t, sep=18):
    """Number of cases left when consecutive cases of a storm must be at least sep hours apart."""
    n, last = 0, None
    for x in t:
        if last is None or (x - last) / np.timedelta64(1, "h") >= sep:
            n += 1; last = x
    return n

def run(f, storms, rng):
    """storms: every storm of the homogeneous sample (the population to draw test sets from); f may be a
    subset of its cases, so a drawn storm can contribute nothing."""
    truth = f.d.mean()
    by = {s: (g.d.values, thinned(g.init.values)) for s, g in f.groupby("atcf_id")}
    hit = dict.fromkeys(METHODS, 0); width = {m: [] for m in METHODS}; used = []; reps = 0
    for _ in range(NREP):
        cl = [by[s] for s in rng.choice(storms, G, replace=False) if s in by]
        if len(cl) < 2:
            continue
        reps += 1; g = len(cl); used.append(g)
        n_i = np.array([len(c[0]) for c in cl], float); s_i = np.array([c[0].sum() for c in cl])
        x = np.concatenate([c[0] for c in cl]); n = len(x); m = x.mean(); ci = {}
        se = x.std(ddof=1) / np.sqrt(n); ci[METHODS[0]] = (m - 1.96 * se, m + 1.96 * se)
        ne = max(sum(c[1] for c in cl), 2); se = x.std(ddof=1) / np.sqrt(ne); t = stats.t.ppf(0.975, ne - 1)
        ci[METHODS[1]] = (m - t * se, m + t * se)
        idx = rng.integers(0, g, size=(NB, g)); bm = s_i[idx].sum(1) / n_i[idx].sum(1)
        ci[METHODS[2]] = tuple(np.percentile(bm, [2.5, 97.5]))
        r = s_i - m * n_i; se = np.sqrt(g / (g - 1) * np.sum(r ** 2) / n ** 2)
        ge = max(1 / np.sum((n_i / n) ** 2), 2); t = stats.t.ppf(0.975, ge - 1)
        ci[METHODS[3]] = (m - t * se, m + t * se)
        for k, (lo, hi) in ci.items():
            hit[k] += lo <= truth <= hi; width[k].append(hi - lo)
    return truth, np.median(used), {k: (hit[k] / reps, np.median(width[k])) for k in METHODS}

if __name__ == "__main__":
    fc, bt = load()
    rng = np.random.default_rng(0)
    rows = []
    for a, b, lead in PAIRS:
        f = paired(fc, bt, a, b, lead)
        storms = np.array(sorted(f.atcf_id.unique()))
        print(f"\n=== {a} minus {b} at {lead} h: {len(f)} homogeneous cases, {len(storms)} storms; test sets of {G} storms, {NREP} draws ===")
        for name, sub in [("all cases", f), ("observed >= 100 kt", f[f.obs >= 100]), ("RI cases", f[f.ri])]:
            truth, used, res = run(sub, storms, rng)
            print(f"{name}: {len(sub)} cases from {sub.atcf_id.nunique()} storms, archive value {truth:+.2f} kt, median storms contributing per test set {used:.0f}")
            for k in METHODS:
                print(f"    {k:30s} covers {100 * res[k][0]:5.1f}%   median width {res[k][1]:5.2f} kt")
                rows.append(dict(pair=f"{a}-{b}", lead=lead, subset=name, method=k, coverage=res[k][0], width=res[k][1], storms=used))
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "out", "archive")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{out}/interval_coverage.csv", index=False)
