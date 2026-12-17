"""Learning curves over random subsets of storms.

The report's first reading of three questions came from 52 storms (North Atlantic and East Pacific) and
changed with 150 (all basins): the eta network's edge over a tuned MLP went away, the environmental
(SHIPS-type) predictors started to help, and the probability of rapid intensification became skilful.
A single 52 against 150 comparison confounds the number of storms with the basins they come from. Here
random subsets of n storms are drawn from the 150, and the whole evaluation is repeated inside each
subset: storm-grouped 5-fold CV, paired differences, storm-bootstrap intervals. The curve shows what one
would have concluded with n storms, and how much that conclusion depends on which storms they were.

Per subset:
  ships  point GBM with base + SHIPS features minus point GBM with base features, MAE (kt)
  ri     Brier skill and AUC of P(RI) from the 24 h change model (riprob.py), against the subset's base rate
  eta    eta network minus tuned MLP, MAE (kt), both tuned in-fold as in fair_baseline.py (eta_es, erm_tuned),
         and the eta network at the notebook's 600 iterations

Run from core/:  SCMP_DATA=global OMP_NUM_THREADS=1 python learning_curve.py gbm|eta [jobs]
Appends to data/out/global/learning_curve_{gbm,eta}.csv (finished subsets are skipped on a rerun).
"""
import os, sys
import numpy as np, pandas as pd

SIZES = (15, 25, 40, 52, 75, 100, 125)
REPS = 12
NBOOT = 1000

COLS = {"gbm": ["n", "label", "cases", "mae_raw", "mae_base", "mae_ships", "d_ships", "d_ships_lo", "d_ships_hi", "ri_cases",
                "ri_storms", "bss", "bss_lo", "bss_hi", "auc"],
        "eta": ["n", "label", "cases", "ri_cases", "ri_storms", "mae_tuned", "mae_eta", "mae_eta600"]
               + [f"{a}{b}{c}" for a in ("d_eta", "d_eta600") for b in ("", "_ri") for c in ("", "_lo", "_hi")]}

def subsets(df):
    """(n, label, storm ids): REPS random draws per size, the full set, and the two-basin 52 as drawn in the report."""
    storms = np.array(sorted(df.sid.unique()))
    out = []
    for n in SIZES:
        for r in range(REPS):
            out.append((n, f"r{r}", np.random.default_rng(1000 * n + r).choice(storms, n, replace=False)))
    out.append((len(storms), "all", storms))
    na_ep = np.array(sorted(df.sid[df.basin.isin(["NA", "EP"])].unique()))
    out.append((len(na_ep), "NA+EP", na_ep))
    return out

def boot(fn, g, n=NBOOT, seed=0):
    """Storm bootstrap interval for a statistic fn(row index array)."""
    r = np.random.default_rng(seed); u = np.unique(g); idx = {x: np.where(g == x)[0] for x in u}
    v = [fn(np.concatenate([idx[x] for x in r.choice(u, len(u))])) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])

def task_gbm(n, label, sids):
    import quantile as qm, riprob as rp
    from common import FEATURES
    from sklearn.metrics import roc_auc_score
    df, feats = qm.load(True, False)
    d = df[df.sid.isin(sids)].reset_index(drop=True)
    sp = qm.cv_splits(d)
    y, g = d.bt_wind_kt.values, d.sid.values
    eb = np.abs(y - qm.point_gbm_splits(d, list(FEATURES), sp)); es = np.abs(y - qm.point_gbm_splits(d, feats, sp))
    lo, hi = boot(lambda i: (es[i] - eb[i]).mean(), g)
    row = dict(n=n, label=label, cases=len(d), mae_raw=np.abs(y - d.vmax_kt.values).mean(), mae_base=eb.mean(), mae_ships=es.mean(),
               d_ships=(es - eb).mean(), d_ships_lo=lo, d_ships_hi=hi)
    dd = rp.add_dv24(d.copy()); dd = dd[(dd.step >= 24) & dd.dv24.notna()].reset_index(drop=True)
    ri, gg = dd.ri.values.astype(float), dd.sid.values
    row.update(ri_cases=int(ri.sum()), ri_storms=int(dd.sid[ri == 1].nunique()))
    if ri.sum() > 0:
        from sklearn.model_selection import GroupKFold
        P = rp.fit_dv24(dd, feats + ["aifs_dv24"], splits=list(GroupKFold(5).split(gg, gg, gg)))
        p = 1.0 - qm.cdf_from_quantiles(P, np.full(len(dd), rp.RI_KT))
        def bss(i):
            e = ri[i]; c = ((e.mean() - e) ** 2).mean()
            return 1 - ((p[i] - e) ** 2).mean() / c if c > 0 else np.nan
        lo, hi = boot(bss, gg)
        row.update(bss=bss(np.arange(len(dd))), bss_lo=lo, bss_hi=hi, auc=roc_auc_score(ri, p))
    return row

def task_eta(n, label, sids, seeds=(0, 1, 2), detail=False):
    import torch
    torch.set_num_threads(1)
    import fair_baseline as fb
    from common import FEATURES, data_file
    from sklearn.model_selection import GroupKFold
    df = pd.read_csv(data_file("reference"), keep_default_na=False, na_values=[""])
    d = df[df.sid.isin(sids)].reset_index(drop=True)
    X_all, y_all, g, v = d[FEATURES], d.res_v.values, d.sid.values, d.vmax_kt.values
    pred = {c: np.zeros(len(d)) for c in ("erm_tuned", "eta_es", "eta600")}
    T = lambda a: torch.tensor(np.asarray(a)).float()
    for tr, te in GroupKFold(5).split(X_all, y_all, g):
        Xtr, Xte = X_all.iloc[tr], X_all.iloc[te]
        med = Xtr.median().fillna(0.0); Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1.0).fillna(1.0)       # a basin flag can be constant in a small subset
        Xtr_t, Xte_t = T(((Xtr - mu) / sd).values), T(((Xte - mu) / sd).values)
        ytr_t, vtr = T(y_all[tr]), T(v[tr]); obs = d.bt_wind_kt.values[tr]
        ref_q = torch.quantile(T(obs), fb.LEVELS)
        a, b = next(GroupKFold(5).split(Xtr, y_all[tr], g[tr]))
        ref_a = torch.quantile(T(obs[a]), fb.LEVELS)
        for seed in seeds:
            cands = [fb.train(Xtr_t[a], ytr_t[a], seed, fb.MAX_IT, wd, Xval=Xtr_t[b], yval=ytr_t[b])[1:] + (wd,) for wd in fb.WD_GRID]
            it, _, wd = min(cands, key=lambda c: c[1])
            m = fb.train(Xtr_t, ytr_t, seed, it, wd)[0]
            with torch.no_grad(): pred["erm_tuned"][te] += m(Xte_t).numpy() / len(seeds)
            it_eta = fb.train(Xtr_t[a], ytr_t[a], seed, fb.MAX_IT, eta=(vtr[a], ref_a), Xval=Xtr_t[b], yval=ytr_t[b])[1]
            m = fb.train(Xtr_t, ytr_t, seed, it_eta, eta=(vtr, ref_q))[0]
            with torch.no_grad(): pred["eta_es"][te] += m(Xte_t).numpy() / len(seeds)
            m = fb.train(Xtr_t, ytr_t, seed, 600, eta=(vtr, ref_q))[0]
            with torch.no_grad(): pred["eta600"][te] += m(Xte_t).numpy() / len(seeds)
    y = d.bt_wind_kt.values; ri = d.ri.values == 1
    e = {c: np.abs(y - (v + pred[c])) for c in pred}
    row = dict(n=n, label=label, cases=len(d), ri_cases=int(ri.sum()), ri_storms=int(d.sid[ri].nunique()),
               mae_tuned=e["erm_tuned"].mean(), mae_eta=e["eta_es"].mean(), mae_eta600=e["eta600"].mean())
    for c, nm in (("eta_es", "d_eta"), ("eta600", "d_eta600")):
        diff = e[c] - e["erm_tuned"]
        lo, hi = boot(lambda i: diff[i].mean(), g)
        row.update({nm: diff.mean(), nm + "_lo": lo, nm + "_hi": hi})
        if ri.sum() > 0:
            dr = diff[ri]; lo, hi = boot(lambda i: dr[i].mean(), g[ri]) if d.sid[ri].nunique() > 1 else (np.nan, np.nan)
            row.update({nm + "_ri": dr.mean(), nm + "_ri_lo": lo, nm + "_ri_hi": hi})
    if detail:      # absolute errors per case, for breakdowns by basin (eta_basins.py)
        return row, pd.DataFrame(dict(sid=g, basin=d.basin.values, ri=ri, **e))
    return row

if __name__ == "__main__":
    from joblib import Parallel, delayed
    from common import OUT, data_file
    kind = sys.argv[1]; jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if kind == "etaseeds":
        # the same storms and folds with other network initialisations: how much of an eta-minus-MLP difference is seed noise.
        # Run without SCMP_DATA for the two-basin 52 storms. Writes learning_curve_eta_seeds.csv.
        df = pd.read_csv(data_file("reference"), usecols=["sid"], keep_default_na=False, na_values=[""])
        sids = df.sid.unique(); triples = [tuple(range(3 * k, 3 * k + 3)) for k in range(8)]
        rows = Parallel(n_jobs=jobs)(delayed(task_eta)(len(sids), "seeds " + " ".join(map(str, t)), sids, t) for t in triples)
        pd.DataFrame(rows).reindex(columns=COLS["eta"]).to_csv(f"{OUT}/learning_curve_eta_seeds.csv", index=False)
        sys.exit()
    df = pd.read_csv(data_file("reference"), usecols=["sid", "basin"], keep_default_na=False, na_values=[""])
    f = f"{OUT}/learning_curve_{kind}.csv"
    done = set(map(tuple, pd.read_csv(f)[["n", "label"]].values)) if os.path.exists(f) else set()
    todo = [s for s in subsets(df) if (s[0], s[1]) not in done]
    todo.sort(key=lambda s: s[0] if "small-first" in sys.argv else -s[0])   # a second process can work from the other end
    fn = task_gbm if kind == "gbm" else task_eta
    for row in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(fn)(*s) for s in todo):
        pd.DataFrame([row]).reindex(columns=COLS[kind]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
        print(f"{kind} n={row['n']} {row['label']} done", flush=True)
