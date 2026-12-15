"""
015_xgboost_celltype_final_predictions.py
=========================
Assemble per-sample XGBoost predictions from the saved probability arrays
produced by 015_xgboost_celltype_model_training.py (per-cell-type p95/p05 features, top-1000
age-adjusted imaging features).

For each of the three models (all / clinical / morphology) the F10 threshold
is re-derived on the validation set and then applied to both splits.
One row per patient per split is written to a single CSV.

Output
------
results/xgboost/xgboost_predictions.csv

Columns
-------
year, album_id, split, true_label
prob_all,   pred_all    — clinical + top-1000 imaging features
prob_clin,  pred_clin   — clinical features only
prob_morph, pred_morph  — top-1000 imaging features only

Usage (from project root):
    python scripts/015_xgboost_celltype_final_predictions.py
"""

import os
import numpy as np
import pandas as pd

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results/xgboost')

BETA2 = 10


# ── Threshold helpers ──────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0


def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.005, 0.995, n):
        yp = y_score >= t
        tp = int(( yp & (y_true == 1)).sum())
        fp = int(( yp & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0:
            continue
        v = _f_beta(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, t
    return best_t


# ── Load clinical metadata (IDs + labels) ─────────────────────────────────────
def load_meta(fname):
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    return df[['year', 'album_id', 'event']].rename(columns={'event': 'true_label'})


print('Loading metadata...')
val_meta  = load_meta('validation_set_clinical.csv')
test_meta = load_meta('test_set_clinical.csv')

val_labels  = val_meta['true_label'].values.astype(int)
test_labels = test_meta['true_label'].values.astype(int)

print(f'  Val:  {len(val_meta)} patients  (pos={val_labels.sum()})')
print(f'  Test: {len(test_meta)} patients  (pos={test_labels.sum()})')


# ── Models to process ─────────────────────────────────────────────────────────
# 015: binary celltype — probability arrays (.npy), threshold scanned over [0,1]
# 013b: Cox celltype    — prediction CSVs (thresholds already applied)

RESULTS_COX = os.path.join(BASE, 'results', 'xgboost_cox')

MODELS_015 = [
    ('xgb_celltype_all',        'all',   'Binary — Clinical + imaging'),
    ('xgb_celltype_clinical',   'clin',  'Binary — Clinical only'),
    ('xgb_celltype_morphology', 'morph', 'Binary — Morphology only'),
]

for file_stem, col_suffix, label in MODELS_015:
    npy_va = os.path.join(RESULTS, f'{file_stem}_val_probs.npy')
    npy_te = os.path.join(RESULTS, f'{file_stem}_test_probs.npy')
    if not os.path.exists(npy_va):
        print(f'\n[skip] {label}: {npy_va} not found'); continue

    val_probs  = np.load(npy_va)
    test_probs = np.load(npy_te)

    thr = find_f10_threshold(val_labels, val_probs)

    tp = int(((val_probs >= thr) & (val_labels == 1)).sum())
    fp = int(((val_probs >= thr) & (val_labels == 0)).sum())
    fn = int(((val_probs <  thr) & (val_labels == 1)).sum())
    print(f'\n[{label}]  threshold={thr:.4f}  '
          f'val F10={_f_beta(tp, fp, fn):.4f}  '
          f'val Recall={tp/(tp+fn):.4f}  val Prec={tp/(tp+fp):.4f}')

    val_meta[f'prob_{col_suffix}']  = val_probs.round(6)
    val_meta[f'pred_{col_suffix}']  = (val_probs >= thr).astype(int)
    test_meta[f'prob_{col_suffix}'] = test_probs.round(6)
    test_meta[f'pred_{col_suffix}'] = (test_probs >= thr).astype(int)

# 013b Cox celltype — load from pre-saved prediction CSVs
MODELS_013B = [
    ('_celltype',            'cox_all',   'Cox — Clinical + celltype'),
    ('_celltype_clinical',   'cox_clin',  'Cox — Clinical only'),
    ('_celltype_morphology', 'cox_morph', 'Cox — Morphology only'),
]

for sfx, col_suffix, label in MODELS_013B:
    va_path = os.path.join(RESULTS_COX, f'xgb_cox{sfx}_validation_predictions.csv')
    te_path = os.path.join(RESULTS_COX, f'xgb_cox{sfx}_test_predictions.csv')
    if not os.path.exists(va_path):
        print(f'\n[skip] {label}: {va_path} not found'); continue

    va_df = pd.read_csv(va_path, dtype={'year': str, 'album_id': str})
    te_df = pd.read_csv(te_path, dtype={'year': str, 'album_id': str})
    for d in (va_df, te_df):
        d['year']     = d['year'].str.strip()
        d['album_id'] = d['album_id'].astype(str).str.strip()

    # Keep only the matching split to avoid fanout on duplicate year+album_id
    # (prediction CSVs may contain train/val/test rows all in one file)
    if 'split' in va_df.columns:
        va_df = va_df[va_df['split'] == 'validation'].copy()
    if 'split' in te_df.columns:
        te_df = te_df[te_df['split'] == 'test'].copy()

    # Deduplicate just in case
    va_df = va_df.drop_duplicates(subset=['year', 'album_id'])
    te_df = te_df.drop_duplicates(subset=['year', 'album_id'])

    # Merge prob/pred onto metadata frames by year+album_id
    va_merge = val_meta[['year', 'album_id']].merge(
        va_df[['year', 'album_id', 'prob', 'pred']], on=['year', 'album_id'], how='left')
    te_merge = test_meta[['year', 'album_id']].merge(
        te_df[['year', 'album_id', 'prob', 'pred']], on=['year', 'album_id'], how='left')

    tp = int(((va_merge['pred'] == 1) & (val_labels == 1)).sum())
    fp = int(((va_merge['pred'] == 1) & (val_labels == 0)).sum())
    fn = int(((va_merge['pred'] == 0) & (val_labels == 1)).sum())
    print(f'\n[{label}]  val F10={_f_beta(tp, fp, fn):.4f}  '
          f'val Recall={tp/(tp+fn):.4f}  val Prec={tp/(tp+fp+1e-9):.4f}')

    val_meta[f'prob_{col_suffix}']  = va_merge['prob'].round(6).values
    val_meta[f'pred_{col_suffix}']  = va_merge['pred'].fillna(-1).astype(int).values
    test_meta[f'prob_{col_suffix}'] = te_merge['prob'].round(6).values
    test_meta[f'pred_{col_suffix}'] = te_merge['pred'].fillna(-1).astype(int).values


# ── Combine and export ─────────────────────────────────────────────────────────
val_meta['split']  = 'validation'
test_meta['split'] = 'test'

out = pd.concat([val_meta, test_meta], ignore_index=True)

_all_suffixes = ([s for _, s, _ in MODELS_015] +
                 [s for _, s, _ in MODELS_013B])
col_order = (
    ['year', 'album_id', 'split', 'true_label']
    + [f'{p}_{s}' for p in ('prob', 'pred') for s in _all_suffixes]
)
out = out[col_order]

out_path = os.path.join(RESULTS, 'xgboost_predictions.csv')
out.to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
print(f'Rows: {len(out)}  (val={len(val_meta)}, test={len(test_meta)})')
print(out.head(3).to_string(index=False))
