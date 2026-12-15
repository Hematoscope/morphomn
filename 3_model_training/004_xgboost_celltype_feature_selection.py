"""
004_xgboost_celltype_feature_selection.py
========================
Age-adjusted feature selection for per-cell-type embedding features.

For each of the 13,824 imaging features (384 dims × 3 aggs × 12 cell types),
test H0: feature has no effect on progression outcome after adjusting for age.

Method: Cox-based score (LM) test
-----------------------------------------
  1. For each cell-type group (12 groups), load ONLY that cell type's columns.
  2. Join with training clinical (age + event + time_to_event).
  3. Fit ONE null model:  Cox(event, tte ~ age)  on non-null patients.
     Compute martingale residuals M_i = event_i - H_0(t_i)*exp(beta*age_i).
  4. For each feature X_j:
       score_stat = (X_j' M)² / (X_j' diag(Lambda) X_j)   ~ χ²(1)  under H0
       norm_score = score_stat / n_patients      (≈ partial r², comparable across groups)

NOTE on p-value thresholding
-----------------------------
With 8,000–19,000 training patients per cell type, statistical power is very
high. Even at p < 1e-6 we obtain 9,673 significant features. P-value thresholding
is therefore not useful for reducing to ~1,000 features.

Instead, we rank by effect size (norm_score = score_stat / n) and select the
top TOP_K features globally. This captures the strongest predictors regardless
of cell type and normalises for unequal group sizes.

norm_score ≈ partial r² (squared partial correlation between feature and event,
after removing the age effect) — a direct measure of discriminatory value.

Input
-----
data/image_features_celltype.parquet
data/training_set_clinical.csv

Output
------
data/selected_imaging_features.json          — top TOP_K features by norm_score
data/imaging_feature_pvalues.csv             — all features with scores & p-values
results/feature_selection_summary.csv
"""

import os, json, time, gc, ctypes
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import chi2
import psutil, pyarrow.parquet as pq

_libc = ctypes.CDLL('libc.so.6')
def _trim(): _libc.malloc_trim(0)
def mem():
    m = psutil.virtual_memory()
    return f'avail={m.available//1024//1024}MB'

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

TOP_K    = 1000   # select top-K features by normalised effect size

# ── Cox null model h(t) = h_0(t)*exp(beta*age) ───────────────────────────────
def fit_cox_null(age, event, tte, max_iter=200, tol=1e-7):
    """
    Fit univariate Cox PH null model and return per-patient cumulative hazard
    Lambda_i = H_0(t_i) * exp(beta_age * age_i).

    Martingale residuals:  M_i = event_i - Lambda_i
    Score test variance:   V_j = X_j^T diag(Lambda_i) X_j  (Poisson approximation)
    """
    age   = np.asarray(age,   dtype=np.float64)
    event = np.asarray(event, dtype=np.int32)
    tte   = np.asarray(tte,   dtype=np.float64)

    # Sort ascending by time
    order  = np.argsort(tte, kind='stable')
    age_s  = age[order]; event_s = event[order]; tte_s = tte[order]

    # Newton-Raphson for beta
    beta = 0.0
    for _ in range(max_iter):
        eta      = beta * age_s
        eta_c    = eta - eta.max()           # numerical stability
        exp_eta  = np.exp(eta_c)
        # Reverse-cumsum gives risk-set sums efficiently (sorted ascending)
        S0 = np.cumsum(exp_eta[::-1])[::-1]
        S1 = np.cumsum((age_s * exp_eta)[::-1])[::-1]
        S2 = np.cumsum((age_s**2 * exp_eta)[::-1])[::-1]
        ev  = event_s == 1
        e1  = S1[ev] / S0[ev]; e2 = S2[ev] / S0[ev]
        U   = np.sum(age_s[ev] - e1)
        I   = np.sum(e2 - e1**2)
        if I < 1e-12: break
        step = U / I; beta += step
        if abs(step) < tol: break

    # Breslow baseline cumulative hazard
    exp_eta = np.exp(beta * age_s)
    S0      = np.cumsum(exp_eta[::-1])[::-1]
    h0_step = np.where(event_s == 1, 1.0 / np.maximum(S0, 1e-12), 0.0)
    H0_cum  = np.cumsum(h0_step)   # H_0(tte_s[i])

    # Map back to original order
    inv_order  = np.argsort(order)
    H0_orig    = H0_cum[inv_order]
    Lambda     = H0_orig * np.exp(beta * age)   # per-patient cumulative hazard
    return beta, Lambda

PARQUET  = os.path.join(DATA, 'image_features_celltype.parquet')

if not os.path.exists(PARQUET):
    raise FileNotFoundError(
        f"{PARQUET} not found.\n"
        "Run 003_celltype_build_celltype_features.py first to generate it."
    )

# ── Load training clinical data ───────────────────────────────────────────────
print(f'Start: {mem()}')
print('Loading training clinical data …')
clin = pd.read_csv(
    os.path.join(DATA, 'training_set_clinical.csv'),
    dtype={'year': str, 'album_id': str}
)
clin['year']     = clin['year'].str.strip()
clin['album_id'] = clin['album_id'].astype(str).str.strip()
clin['time_to_event'] = pd.to_numeric(clin['time_to_event'], errors='coerce')
clin = clin[['year', 'album_id', 'age', 'event', 'time_to_event']].dropna(
    subset=['age', 'event', 'time_to_event']
)
print(f'  Training patients: {len(clin)} | event rate: {clin["event"].mean():.3f}')

# ── Discover cell types from parquet schema ───────────────────────────────────
schema = pq.read_schema(PARQUET)
all_cols = schema.names
EMBED_COLS   = [f'X{i}' for i in range(384)]
AGG_SUFFIXES = ['_mean', '_p95', '_p05']

CELL_TYPES = sorted(set(
    c.replace('X0_', '').replace('_mean', '')
    for c in all_cols if c.startswith('X0_') and c.endswith('_mean')
))
print(f'Cell types ({len(CELL_TYPES)}): {CELL_TYPES}')
print(f'Total features: {len(EMBED_COLS) * len(AGG_SUFFIXES) * len(CELL_TYPES)}')

# ── Score test, one cell type at a time ──────────────────────────────────────
t0 = time.time()
all_rows = []      # (feature, cell_type, agg, n_patients, score_stat, norm_score, p_value)
summary_rows = []

for ct in CELL_TYPES:
    t_ct = time.time()
    print(f'\n[{ct}]  {mem()}')

    feat_cols = [f'{x}_{ct}{suf}' for x in EMBED_COLS for suf in AGG_SUFFIXES]

    ct_pl = pl.read_parquet(PARQUET, columns=['year', 'album_id'] + feat_cols)
    ct_pl = ct_pl.with_columns([
        pl.col('year').cast(pl.Utf8).str.strip_chars(),
        pl.col('album_id').cast(pl.Utf8).str.strip_chars(),
    ])
    clin_pl = pl.from_pandas(clin)
    merged  = clin_pl.join(ct_pl, on=['year', 'album_id'], how='inner').to_pandas()
    del ct_pl, clin_pl; gc.collect(); _trim()

    sentinel = f'X0_{ct}_mean'
    mask = merged[sentinel].notna()
    idx  = np.where(mask.values)[0]
    n    = len(idx)
    print(f'  Patients with {ct}: {n}')

    if n < 30:
        del merged; gc.collect(); _trim()
        continue

    y   = merged['event'].values[idx].astype(np.float64)
    age = merged['age'].values[idx].astype(np.float64)
    tte = merged['time_to_event'].values[idx].astype(np.float64)

    # Null model: Cox(event, tte ~ age) — martingale residuals as score
    _, Lambda = fit_cox_null(age, y.astype(int), tte)
    r = y - Lambda          # martingale residuals
    w = np.maximum(Lambda, 1e-12)   # Poisson-approximation variance weights

    X = merged[feat_cols].values[idx].astype(np.float64)
    del merged; gc.collect(); _trim()

    # Impute intra-group NaN with column median
    col_medians = np.nanmedian(X, axis=0)
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])

    # Standardize
    col_std = X.std(axis=0); col_std[col_std == 0] = 1.0
    X = (X - X.mean(axis=0)) / col_std

    # Score statistics
    Xr  = X.T @ r
    XwX = np.maximum((X ** 2).T @ w, 1e-12)
    score_stats = Xr ** 2 / XwX
    pvals       = chi2.sf(score_stats, df=1)
    norm_scores = score_stats / n   # ≈ partial r², comparable across groups

    # Store results
    for feat, ss, ns, pv in zip(feat_cols, score_stats, norm_scores, pvals):
        for suf in AGG_SUFFIXES:
            if feat.endswith(f'_{ct}{suf}'):
                agg = suf.lstrip('_'); break
        else:
            agg = 'unknown'
        all_rows.append({'feature': feat, 'cell_type': ct, 'agg': agg,
                         'n_patients': n, 'score_stat': float(ss),
                         'norm_score': float(ns), 'p_value': float(pv)})

    top50_norm = float(np.sort(norm_scores)[-50]) if len(norm_scores) >= 50 else 0.0
    summary_rows.append({
        'cell_type':    ct,
        'n_patients':   n,
        'n_features':   len(feat_cols),
        'p<0.001':      int((pvals < 0.001).sum()),
        'p<1e-6':       int((pvals < 1e-6).sum()),
        'top50_norm_score': round(top50_norm, 6),
    })
    print(f'  p<0.001={int((pvals<0.001).sum())}  p<1e-6={int((pvals<1e-6).sum())}  '
          f'max norm_score={norm_scores.max():.4f}  ({time.time()-t_ct:.1f}s)')

    del X, Xr, XwX, score_stats, pvals, norm_scores
    gc.collect(); _trim()

print(f'\nTotal time: {time.time()-t0:.0f}s')

# ── Save all scores ───────────────────────────────────────────────────────────
pval_df = pd.DataFrame(all_rows).sort_values('norm_score', ascending=False)
pval_csv = os.path.join(DATA, 'imaging_feature_pvalues.csv')
pval_df.to_csv(pval_csv, index=False)
print(f'Saved all scores: {pval_csv}  ({len(pval_df)} features)')

# ── Threshold exploration ─────────────────────────────────────────────────────
print('\nP-value threshold exploration (why thresholding alone fails for ~1000 features):')
for thr in [0.05, 0.001, 1e-5, 1e-10, 1e-20, 1e-50]:
    n = (pval_df['p_value'] < thr).sum()
    print(f'  p < {thr:.0e}: {n:5d} features')

print('\nTop-K by normalised effect size (score_stat / n_patients ≈ partial r²):')
for k in [500, 750, 1000, 1500, 2000]:
    min_ns = float(pval_df.head(k)['norm_score'].min())
    print(f'  Top {k:4d}: min norm_score = {min_ns:.5f}')

# ── Select top TOP_K features ─────────────────────────────────────────────────
top_feats = pval_df.head(TOP_K)['feature'].tolist()
print(f'\nSelected top {TOP_K} features by norm_score:')
ct_counts = pval_df.head(TOP_K).groupby('cell_type').size()
print(ct_counts.to_string())
agg_counts = pval_df.head(TOP_K).groupby('agg').size()
print(f'\nBy aggregation: {agg_counts.to_dict()}')

out_json = os.path.join(DATA, 'selected_imaging_features.json')
with open(out_json, 'w') as fh:
    json.dump(sorted(top_feats), fh, indent=2)
print(f'Saved: {out_json}')

# ── Summary CSV ───────────────────────────────────────────────────────────────
summary_df = pd.DataFrame(summary_rows)
out_csv = os.path.join(RESULTS, 'feature_selection_summary.csv')
summary_df.to_csv(out_csv, index=False)
print(f'Saved: {out_csv}')
print()
print(summary_df.to_string(index=False))
