# scmp-5990 rebuild

Rebuilding the modeling core of this repo by hand, to own it.

## Rules

1. Write each piece from scratch before looking at the repo's version. Compare numbers
   (TARGETS.md), then compare code.
2. Exercises 1 to 4 (`gbm.py`, `eta.ipynb`, `paired_ci.ipynb`) were written by hand with an
   AI assistant acting only as a TA. From 2026-10-27 the later files (`quantile.py`,
   `fair_baseline.py`, `ens_ablation.py`, `riprob.py`, `ens_ri.py`, `headline.py`, `ships_ablation.py`) were
   written with the assistant's help, under time pressure.
3. Matching a target within ~0.2 kt = that step is owned. Move on.

## Data

- `data/reference.csv`: the labeled dataset, one row per (storm, init, lead) forecast case.
  All engineered features are already columns (see FEATURES in ../pipeline/correct.py
  for the list). Truth is `bt_wind_kt`, raw AIFS is `vmax_kt`, target residual is
  `res_v = bt_wind_kt - vmax_kt`. Also contains the repo's predictions
  (`corr_vmax_kt`, `erm_vmax_kt`, `eta_vmax_kt`, `eta1980_vmax_kt`) for comparison.
- `data/aifs_tracks.csv`, `data/besttrack.csv`: raw inputs, only needed for the optional
  feature-engineering exercise.
- `data/ships_features.csv`: SHIPS-style environmental predictors computed from AIFS
  pressure-level fields by `../pipeline/ships_features.py`, one row per case, joined on
  (`init`, `sid`, `step`).
- `data/ens_features.csv`: AIFS-ENS member spread features (mean, std, percentiles, control,
  differences from the deterministic wind) from `../pipeline/ens_features.py`, for the 3323 cases
  of RI-storm inits from 2025-07-02 at leads 6 to 120 h. Used only by `ens_ablation.py`.

## Exercises, in order
1. **eval.py** - MAE overall / by lead / RI subset (`ri == 1`), tail quantiles of forecast
   vs observed winds. Score `vmax_kt` and `corr_vmax_kt` from reference.csv. Match targets 1-2.
2. **gbm.py** - HistGradientBoostingRegressor on the residual, storm-grouped 5-fold CV
   (GroupKFold on `sid`), 2x sample weight on RI cases, 5 seeds averaged. Match target 3.
3. **eta.py** - the core. MLP on the residual, plain MSE first (match target 4), then add
   the tail penalty: corrected wind quantiles (q in [0.95, 0.999], 25 points) pulled toward
   the same quantiles of the training fold's observed winds, lambda by gradient-norm
   balancing. Match target 5.
4. **paired_ci.py** - storm bootstrap; then the paired difference version. Match target 6.
5. Optional: features from the raw inputs; a debugger walk through ../pipeline/track.py
   with one storm.

## Later scripts (after the exercises, all run from core/)

- `fair_baseline.py`: eta against a tuned MLP and tuned MLP plus quantile mapping. Two eta columns: `eta`
  (600 iterations, the notebook's setting, settled on with cross-validated scores in view) and `eta_es`
  (iteration count chosen on held-out training storms, like the tuned MLP's). Weight decay is chosen by
  validation MSE (until 2026-11-30 a tuple-ordering slip picked the earliest stopping iteration instead).
- `quantile.py`: quantile GBM with cross-conformal recalibration, CV and 2026 holdout.
  Defaults since 2026-11-18: no RI weights, constant offsets per lead band. Flags `--riweight`,
  `--scaled`, `--carq`, `--noships`, `--raw`; `--rescore` re-reports from the saved predictions
  without refitting. CRPS is the exact CRPS of the piecewise-linear distribution through the nine
  quantiles (since 2026-11-23; the earlier twice-mean-pinball shortcut understated it by a third), and the
  threshold-weighted CRPS is the same integral above the threshold (exact since 2026-11-30). The GBMs run
  with `early_stopping=False` set explicitly: scikit-learn's default turns it on above 10000 training rows
  and withholds a random tenth of them. The holdout's test side drops any storm that also has training
  rows. Output files also carry `mw*` columns, the model's median wrapped in a constant residual shape
  from the same inner fold, and the log has a row for the cases that are tropical at init and valid time.
- `riprob.py`: P(RI) from a direct quantile model of the observed 24 h change (the version
  of record). Compares with the intensity-quantile route and a classifier.
- `ens_ri.py`: P(RI) as the fraction of AIFS-ENS members that intensify, raw and corrected.
- `ens_ablation.py`: ENS spread as a feature (no gain).
- `ships_ablation.py`: Table 7, the SHIPS predictors on the point GBM, from the saved base and
  base plus SHIPS predictions.
- `headline.py`: CRPS, tail-weighted CRPS, hit rate and false alarms at 96 and 120 kt for
  every model, from the prediction files in ../data/out.
- `figures.py`: report figures.

## Learning curves and recalibration (advisor items, 2026-12-11)

- `learning_curve.py gbm|eta [jobs]`: random subsets of 15 to 125 of the 150 storms (12 per size), with the
  whole evaluation repeated inside each subset: SHIPS predictors on the point GBM, Brier skill of P(RI), and
  eta against the tuned MLP. Run with `SCMP_DATA=global OMP_NUM_THREADS=1`; appends to
  `../data/out/global/learning_curve_{gbm,eta}.csv` and skips finished subsets. Several hours.
  `python learning_curve.py etaseeds` (without `SCMP_DATA`) refits the 52 two-basin storms with eight sets of
  network seeds, to show how much of an eta-minus-MLP difference is seed and tuning noise.
- `recal_cache.py`: saves the raw test quantiles and the inner out-of-fold training quantiles of every split
  (CV, holdout, leave-one-basin-out, cross-basin) so that recalibration methods can be compared without
  refitting. Reproduces the files written by `quantile.py`.
- `recal.py`: recalibration methods on the cached quantiles: constant offsets (the current method), storms
  weighted equally, offsets by lead band and intensity class, linear quantile regression on covariates,
  online updating (pooled refit and per-level quantile tracking, step `ETA`), and the influence of single
  calibration storms. Run once plain and once with `SCMP_DATA=global`.
- `recal_archive.py`: the same methods on the NHC ATCF archive for 2005 to 2024 (needs
  `../pipeline/fetch_nhc_archive.py` first). Set-up A wraps operational point forecasts in the previous
  seasons' errors; set-up B trains a quantile GBM on raw GFS forecasts (`python recal_archive.py fit` once).
- `eta_basins.py` (`SCMP_DATA=global`): the eta comparison at a fixed size on storms drawn from one pool at a time
  (NA+EP, West Pacific, southern hemisphere, all), each pool whole with four sets of seeds, and the all-basin fit
  split by the basin of the test case. Writes `eta_basins.csv` and `eta_basins_within.csv`.
- `recal_controls.py`: controls for set-up B: storms shuffled across seasons (the tail error expected with no
  season effect), the model trained on random storms of other years, and online updating that ignores a
  storm's own earlier cases.
- `interval_coverage.py`: how often each kind of 95% interval for a paired MAE difference covers the
  archive value, on test sets of 50 storms drawn from the same archive.

The HistGradientBoosting fits are several times faster with `OMP_NUM_THREADS=1` and process-level
parallelism than with the default threading.

## All basins (advisor item 3, 2026-11-23)

`SCMP_DATA=global python <script>.py` runs any core script on the all-basin dataset (North Atlantic,
East Pacific, West Pacific, North Indian, South Indian, South Pacific; 150 storms, 22271 cases):
`core/data/*_global.csv` link to `../data/tc_global/`, FEATURES gains the basin flags `is_wp`,
`is_ni`, `is_sh`, and outputs go to `../data/out/global/`. The dataset is built by
`pipeline/catalog_global.py`, `fetch_aifs.py --boxes wp,sh`, `fetch_aifs_pl.py --boxes wp,sh`,
`track_global.py`, `build_global.py` and `ships_features_global.py`, in that order. Outside the North Atlantic and East
Pacific the labels are the real-time JTWC intensities that IBTrACS carries from TCVitals (whole m/s);
`catalog_global.py` snaps them back to 5 kt, and `build_global.py` keeps only catalogued storms (peak of
34 kt or more) and drops a regenerated system that shares an earlier storm's ATCF number.
`basin_table.py [--tag base|ships]` prints the per-basin breakdown (raw, point GBM, median, CRPS,
coverage, tail-weighted CRPS) of a saved run. `quantile.py --basin-holdout` and
`riprob.py --basin-holdout` replace the temporal holdout with a cross-basin one (train on every
North Atlantic and East Pacific init, test on the other basins; all four basin flags dropped; CV skipped),
tagged `_xbasin`. `quantile.py --lobo` and `riprob.py --lobo` run leave-one-basin-out (test on each
basin group in turn, train on the rest; file `quantile_lobo_{tag}.csv`, which basin_table.py also
reads). `diagnostics.py` prints two checks from the saved predictions: persistence baselines by lead against every model, and the one-sided calibration and mean width of the 10-90% interval. `point_conformal.py` wraps every point model (raw AIFS, GBMs, MLPs, eta, and the quantile
median) in a conformal residual distribution from its out-of-sample errors and rescores CRPS, so the
quantile model is compared with point forecasts that carry a distribution too (advisor note of
2026-11-23); runs on either dataset. The point GBMs are calibrated in a nested inner fold, exactly like
the quantile model; the networks are calibrated from their saved out-of-fold errors (not nested), and the
GBM is shown both ways. On the holdout all calibration errors come from the 2025 rows only.

## Papers

- Allen et al. 2026, AIFS-TC: arXiv 2608.09959 (what is being reproduced)
- Chang & Sapsis 2026, eta-learning: arXiv 2510.19161 (the method, esp. eq. 15)
