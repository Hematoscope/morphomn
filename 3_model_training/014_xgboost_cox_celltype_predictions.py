"""
014_xgboost_cox_celltype_predictions.py
========================================
Assemble per-sample XGBoost Cox celltype predictions from the per-variant
CSVs produced by 013b_xgboost_cox_celltype.py into a single wide CSV.

Each variant CSV already contains the post-merge (year, album_id) rows with
prob, pred, true_label and split columns.

Also adds time_to_event and horizon-specific binary labels for 1 / 2 / 3 / 5
years.  Labels follow the standard survival censoring rule:
  label_Hy = 1  if event == 1 and time_to_event <= H * 365
  label_Hy = 0  if time_to_event > H * 365  (survived / censored after H)
  label_Hy = NaN if event == 0 and time_to_event < H * 365
              (censored before H — outcome unknown, must be excluded from
               horizon-specific AUROC / F-score analysis)

Output
------
results/xgboost_cox/xgb_cox_celltype_predictions.csv

Columns
-------
year, album_id, split, true_label, time_to_event
prob_all,   pred_all    — clinical + celltype features (013b 'all')
prob_clin,  pred_clin   — clinical only  (013b 'clinical')
prob_morph, pred_morph  — celltype morphology only (013b 'morphology')
label_1y, label_2y, label_3y, label_5y  — horizon-specific binary labels

Usage (from project root):
    python scripts/remote/014_xgboost_cox_celltype_predictions.py
"""

import os
import numpy as np
import pandas as pd

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'xgboost_cox')

HORIZONS = {        # label column → days
    'label_1y': 1 * 365,
    'label_2y': 2 * 365,
    'label_3y': 3 * 365,
    'label_5y': 5 * 365,
}

# 013b saves predictions for train / validation / test per variant.
# We collect all three splits so downstream scripts can filter as needed.
VARIANTS = [
    ('_celltype',            'all',  'All features (clin + celltype)'),
    ('_celltype_clinical',   'clin', 'Clinical only'),
    ('_celltype_morphology', 'morph','Morphology only (celltype)'),
]

SPLITS = ['train', 'validation', 'test']

print('Loading 013b Cox celltype prediction CSVs...')
merged = None

for sfx, col_suffix, label in VARIANTS:
    frames = []
    for split in SPLITS:
        path = os.path.join(RESULTS, f'xgb_cox{sfx}_{split}_predictions.csv')
        if not os.path.exists(path):
            print(f'  [WARN] missing: {os.path.basename(path)}')
            continue
        df = pd.read_csv(path, dtype={'year': str, 'album_id': str})
        df['year']     = df['year'].str.strip()
        df['album_id'] = df['album_id'].astype(str).str.strip()
        frames.append(df)

    if not frames:
        print(f'  [skip] {label}: no CSVs found'); continue

    variant_df = pd.concat(frames, ignore_index=True)
    variant_df = variant_df.rename(columns={
        'prob': f'prob_{col_suffix}',
        'pred': f'pred_{col_suffix}',
    })
    keep = ['year', 'album_id', 'split', 'true_label',
            f'prob_{col_suffix}', f'pred_{col_suffix}']
    variant_df = variant_df[keep]

    n_val  = len(variant_df[variant_df['split'] == 'validation'])
    n_test = len(variant_df[variant_df['split'] == 'test'])
    print(f'  [{label}] {len(variant_df)} rows  (val={n_val}, test={n_test})')

    if merged is None:
        merged = variant_df
    else:
        merged = merged.merge(
            variant_df,
            on=['year', 'album_id', 'split', 'true_label'],
            how='inner',
        )

if merged is None:
    raise RuntimeError('No prediction CSVs found — run 013b first.')

print(f'\nCombined: {len(merged)} rows')

# ── Join time_to_event from clinical CSVs ─────────────────────────────────────
def _load_tte(fname):
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    return df[['year', 'album_id', 'time_to_event', 'event']]

tte = pd.concat([
    _load_tte('training_set_clinical.csv'),
    _load_tte('validation_set_clinical.csv'),
    _load_tte('test_set_clinical.csv'),
], ignore_index=True).drop_duplicates(subset=['year', 'album_id'])

merged = merged.merge(tte, on=['year', 'album_id'], how='left')
n_missing = merged['time_to_event'].isna().sum()
if n_missing:
    print(f'  [WARN] {n_missing} rows missing time_to_event after join')

# ── Horizon-specific binary labels ───────────────────────────────────────────
# label_Hy = 1  : event within H years
# label_Hy = 0  : survived / still censored after H years
# label_Hy = NaN: censored *before* H years (exclude from horizon analysis)
for col, days in HORIZONS.items():
    event   = merged['event'].values
    tte_val = pd.to_numeric(merged['time_to_event'], errors='coerce').values
    label   = np.where(
        (event == 1) & (tte_val <= days), 1.0,          # event before horizon
        np.where(tte_val > days,          0.0,          # followed past horizon
                 np.nan))                                # censored before horizon
    merged[col] = label
    n1  = int(np.nansum(label == 1))
    n0  = int(np.nansum(label == 0))
    nna = int(np.isnan(label).sum())
    print(f'  {col}: pos={n1}  neg={n0}  excluded(censored early)={nna}')

# ── Add event column (alias for true_label) ───────────────────────────────────
# true_label is the binary event indicator (1 = event occurred, 0 = censored).
# Downstream scripts (012, 013) expect an 'event' column; expose it explicitly.
merged['event'] = merged['true_label']

# ── Reorder columns ───────────────────────────────────────────────────────────
col_order = (
    ['year', 'album_id', 'split', 'true_label', 'event', 'time_to_event']
    + [f'{p}_{s}' for p in ('prob', 'pred') for _, s, _ in VARIANTS]
    + list(HORIZONS.keys())
)
merged = merged[[c for c in col_order if c in merged.columns]]

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(RESULTS, 'xgb_cox_celltype_predictions.csv')
merged.to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
print(merged.head(3).to_string(index=False))
