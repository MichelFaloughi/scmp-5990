"""Is the eta network's edge on the 52 North Atlantic and East Pacific storms about those basins or about the sample?

The learning curve (learning_curve.py) draws subsets from all basins, so its 52-storm points differ from the
two-basin 52 in both the storms and the basins. Here the size is held fixed and only the pool changes:

  pools   30 storms drawn 12 times from each of: NA+EP (52 storms), WP (49), southern hemisphere SI+SP (44), all (150)
  full    each single pool in full, with four sets of network seeds
  within  the all-basin fit (150 storms, two sets of seeds), with eta minus tuned MLP broken down by the basin of the
          test case: does eta do better on NA+EP cases when both networks have seen every basin?

Run from core/:  SCMP_DATA=global OMP_NUM_THREADS=1 python eta_basins.py [jobs]
Appends to data/out/global/eta_basins.csv (finished rows are skipped) and writes eta_basins_within.csv.
"""
import os, sys
import numpy as np, pandas as pd
from learning_curve import task_eta, boot, COLS

POOLS = {"NA+EP": ["NA", "EP"], "WP": ["WP"], "SH": ["SI", "SP"], "all": None}
N, REPS = 30, 12
TRIPLES = [tuple(range(3 * k, 3 * k + 3)) for k in range(4)]

def tasks(df):
    out = []
    for k, (pool, basins) in enumerate(POOLS.items()):
        storms = np.array(sorted(df.sid[df.basin.isin(basins)].unique() if basins else df.sid.unique()))
        for r in range(REPS):
            out.append((N, f"{pool} r{r}", np.random.default_rng(7000 + 100 * k + r).choice(storms, N, replace=False), (0, 1, 2)))
        if basins:
            out += [(len(storms), f"{pool} full, seeds {t[0]}-{t[2]}", storms, t) for t in TRIPLES]
    return out

def within(seeds, sids):
    row, c = task_eta(len(sids), f"all, seeds {seeds[0]}-{seeds[2]}", sids, seeds, detail=True)
    c["group"] = np.where(c.basin.isin(["NA", "EP"]), "NA+EP", np.where(c.basin == "WP", "WP", "other"))
    out = []
    for grp, x in c.groupby("group"):
        for col in ("eta_es", "eta600"):
            diff, g = (x[col] - x.erm_tuned).values, x.sid.values
            lo, hi = boot(lambda i: diff[i].mean(), g)
            out.append(dict(seeds=f"{seeds[0]}-{seeds[2]}", group=grp, model=col, cases=len(x), storms=x.sid.nunique(),
                            mae_tuned=x.erm_tuned.mean(), d=diff.mean(), lo=lo, hi=hi))
    return out

if __name__ == "__main__":
    from joblib import Parallel, delayed
    from common import OUT, data_file
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    df = pd.read_csv(data_file("reference"), usecols=["sid", "basin"], keep_default_na=False, na_values=[""])
    f, fw = f"{OUT}/eta_basins.csv", f"{OUT}/eta_basins_within.csv"
    done = set(pd.read_csv(f).label) if os.path.exists(f) else set()
    todo = [("row", t) for t in tasks(df) if t[1] not in done]
    if not os.path.exists(fw):
        todo = [("within", t) for t in TRIPLES[:2]] + todo      # the longest tasks first
    def run(kind, t):
        return (kind, within(t, df.sid.unique())) if kind == "within" else (kind, task_eta(*t))
    w = []
    for kind, res in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(run)(*x) for x in todo):
        if kind == "within":
            w += res; print("within done", flush=True)
            if len(w) == 12: pd.DataFrame(w).to_csv(fw, index=False)
        else:
            pd.DataFrame([res]).reindex(columns=COLS["eta"]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
            print(f"{res['label']} done", flush=True)
