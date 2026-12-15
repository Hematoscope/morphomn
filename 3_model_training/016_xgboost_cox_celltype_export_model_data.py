"""
016_xgboost_cox_celltype_export_model_data.py
===============================================
Export the exact feature matrices used by 013b_xgboost_cox_celltype.py for
all three model variants (all / clinical / morphology) across all splits.

One parquet is written per variant × split, plus a combined file per variant.

Feature sets mirror 013b exactly:
    all        : 18 clinical + ~12,110 selected per-cell-type p95/mean/p05 + frac_*
    clinical   : 18 clinical only
    morphology : ~12,110 selected per-cell-type p95/mean/p05 + frac_*

Outputs → results/xgboost_cox/
    xgb_cox_celltype_{all,clinical,morphology}_data_{train,val,test}.parquet
    xgb_cox_celltype_{all,clinical,morphology}_data.parquet   ← all splits combined

Each file contains:
    year, album_id, split, true_label, [feature columns]

Usage (from project root):
    python scripts/remote/016_xgboost_cox_celltype_export_model_data.py
"""

import os, gc, json
import numpy as np
import pandas as pd
import polars as pl

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'xgboost_cox')
os.makedirs(RESULTS, exist_ok=True)

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]

META_COLS = ['year', 'album_id', 'split', 'true_label']

# ── Load selected imaging features ────────────────────────────────────────────
print('Loading selected imaging features...')
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f'  {len(SIG_COLS)} selected features (p95/mean/p05 per cell type)')

# ── Load clinical CSVs ────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    return df

print('Loading clinical CSVs...')
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')
print(f'  Train {len(train_df)}  Val {len(val_df)}  Test {len(test_df)}')

# ── Load fractions ────────────────────────────────────────────────────────────
print('Loading cell-type fractions...')
_img = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
_img['year']     = _img['year'].astype(str).str.strip()
_img['album_id'] = _img['album_id'].astype(str).str.strip()
frac_cols = [c for c in _img.columns if c.startswith('frac_') and c != 'frac_blast']
frac_df   = _img[['year', 'album_id'] + frac_cols].copy()
del _img; gc.collect()
print(f'  {len(frac_cols)} fraction columns')

# ── Load per-cell-type features (selected columns only) ───────────────────────
print('Loading per-cell-type imaging features (polars)...')
ct_df = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'] + SIG_COLS)
ct_df = ct_df.with_columns([
    pl.col('year').cast(pl.Utf8).str.strip_chars(),
    pl.col('album_id').cast(pl.Utf8).str.strip_chars(),
]).to_pandas()
print(f'  {ct_df.shape[0]:,} rows × {ct_df.shape[1]} cols')

# ── Merge splits ──────────────────────────────────────────────────────────────
def merge_split(clin_df, split_name):
    df = clin_df.merge(frac_df, on=['year', 'album_id'], how='left')
    df = df.merge(ct_df,       on=['year', 'album_id'], how='left')
    df.insert(2, 'split',      split_name)
    df.insert(3, 'true_label', df['event'].astype(int))
    return df.reset_index(drop=True)

print('\nMerging splits...')
tr = merge_split(train_df, 'train')
va = merge_split(val_df,   'validation')
te = merge_split(test_df,  'test')
del frac_df, ct_df; gc.collect()
print(f'  Train {len(tr)}  Val {len(va)}  Test {len(te)}')

# ── Feature sets ──────────────────────────────────────────────────────────────
clin_cols  = [c for c in CLINICAL_COLS if c in tr.columns]
morph_cols = [c for c in SIG_COLS + frac_cols if c in tr.columns]

MODE_FEATURES = {
    'all':       clin_cols + morph_cols,
    'clinical':  clin_cols,
    'morphology': morph_cols,
}

SPLIT_FRAMES = [('train', tr), ('val', va), ('test', te)]

# ── Export ────────────────────────────────────────────────────────────────────
for mode, feat_cols in MODE_FEATURES.items():
    print(f'\n── Mode: {mode.upper()}  ({len(feat_cols)} features) ──')
    all_splits = []

    for split_name, df in SPLIT_FRAMES:
        out_cols = META_COLS + feat_cols
        present  = [c for c in out_cols if c in df.columns]
        missing  = [c for c in out_cols if c not in df.columns]
        if missing:
            print(f'  [WARN] {split_name}: {len(missing)} cols missing, filled with NaN')
            out_df = df[present].copy()
            for c in missing:
                out_df[c] = np.nan
            out_df = out_df[out_cols]
        else:
            out_df = df[out_cols].copy()

        fname = os.path.join(RESULTS, f'xgb_cox_celltype_{mode}_data_{split_name}.parquet')
        out_df.to_parquet(fname, index=False, compression='snappy')
        size_mb = os.path.getsize(fname) / 1024**2
        print(f'  Saved: xgb_cox_celltype_{mode}_data_{split_name}.parquet  '
              f'({len(out_df):,} rows × {len(out_cols)} cols, {size_mb:.1f} MB)')
        all_splits.append(out_df)

    combined  = pd.concat(all_splits, ignore_index=True)
    comb_path = os.path.join(RESULTS, f'xgb_cox_celltype_{mode}_data.parquet')
    combined.to_parquet(comb_path, index=False, compression='snappy')
    size_mb = os.path.getsize(comb_path) / 1024**2
    print(f'  Saved: xgb_cox_celltype_{mode}_data.parquet  '
          f'({len(combined):,} rows × {len(combined.columns)} cols, {size_mb:.1f} MB)')
    del combined, all_splits; gc.collect()

print('\nDone.')
