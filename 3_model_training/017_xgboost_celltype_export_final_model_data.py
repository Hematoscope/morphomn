"""
017_xgboost_celltype_export_final_model_data.py
=======================
Export the exact feature matrices used by 015_xgboost_celltype_model_training.py for
model training (train split) and inference (validation + test splits).

Feature sets mirror 015_xgboost_celltype_model_training.py exactly:
    all   : 18 clinical + top-1000 age-adjusted imaging features + 11 fracs
    clin  : 18 clinical + 11 fracs
    morph : top-1000 age-adjusted imaging features + 11 fracs

The top-1000 imaging features are loaded from
data/selected_imaging_features.json (written by 005_xgboost_celltype_feature_selection.py).
Each feature is a per-cell-type mean / p95 / p05 of one embedding dimension.

Imaging features are read from data/image_features_celltype.parquet and
joined to clinical data via year + album_id.

Output → results/xgboost/
    xgb_all_data_{train,val,test}.parquet  + xgb_all_data.parquet
    xgb_clin_data_{train,val,test}.parquet + xgb_clin_data.parquet
    xgb_morph_data_{train,val,test}.parquet+ xgb_morph_data.parquet

Each file contains:
    year, album_id, split, true_label
    … feature columns for that mode …

Usage (from project root):
    python scripts/017_xgboost_celltype_export_final_model_data.py
"""

import os, json
import numpy as np
import pandas as pd
import polars as pl

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results/xgboost')
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(os.path.join(RESULTS, 'parquet'), exist_ok=True)

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')
META_COLS  = ['year', 'album_id', 'split', 'true_label']


# ── Load selected imaging features ────────────────────────────────────────────
print('Loading selected imaging features …')
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f'  {len(SIG_COLS)} imaging features selected')


# ── Load clinical CSVs ────────────────────────────────────────────────────────
def load_clin(fname, split_name):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = (df['gender'].astype(str).str.upper()
                        .str.startswith('M').astype(float))
    df.insert(2, 'split',      split_name)
    df.insert(3, 'true_label', df['event'].astype(int))
    return df

print('Loading clinical CSVs …')
train_df = load_clin('training_set_clinical.csv',   'train')
val_df   = load_clin('validation_set_clinical.csv', 'validation')
test_df  = load_clin('test_set_clinical.csv',       'test')
print(f'  Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}')


# ── Load fractions ────────────────────────────────────────────────────────────
print('Loading fractions …')
img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()
frac_cols = [c for c in img_nb.columns if c.startswith('frac_') and c != 'frac_blast']
frac_df   = img_nb[['year', 'album_id'] + frac_cols].copy()
del img_nb
print(f'  frac cols: {len(frac_cols)} → {frac_cols}')


# ── Load imaging features (selected columns only) ─────────────────────────────
print('Loading per-cell-type imaging features (selected columns) …')
ct_df = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'] + SIG_COLS)
ct_df = ct_df.with_columns([
    pl.col('year').cast(pl.Utf8).str.strip_chars(),
    pl.col('album_id').cast(pl.Utf8).str.strip_chars(),
]).to_pandas()
print(f'  CT feature table: {ct_df.shape[0]:,} rows × {ct_df.shape[1]} cols')


# ── Merge all three data sources for each split ───────────────────────────────
def build_split(clin_df):
    df = clin_df.merge(frac_df, on=['year', 'album_id'], how='left')
    df = df.merge(ct_df,       on=['year', 'album_id'], how='left')
    return df

print('\nBuilding merged splits …')
tr = build_split(train_df)
va = build_split(val_df)
te = build_split(test_df)
print(f'  Train: {len(tr)}  Val: {len(va)}  Test: {len(te)}')


# ── Column sets per mode ───────────────────────────────────────────────────────
MODE_FEATURES = {
    'all':   CLINICAL_COLS + SIG_COLS + frac_cols,
    'clin':  CLINICAL_COLS + frac_cols,
    'morph': SIG_COLS + frac_cols,
}

SPLIT_FRAMES = [
    ('train',      tr),
    ('val',        va),
    ('test',       te),
]


# ── Export ────────────────────────────────────────────────────────────────────
for mode, feat_cols in MODE_FEATURES.items():
    print(f'\n── Mode: {mode.upper()}  ({len(feat_cols)} features) ──')
    all_splits = []

    for split_name, df in SPLIT_FRAMES:
        out_cols = META_COLS + feat_cols

        present = [c for c in out_cols if c in df.columns]
        missing = [c for c in out_cols if c not in df.columns]
        if missing:
            print(f'  [WARN] {split_name}: {len(missing)} cols missing → '
                  f'filled with NaN: {missing[:5]}{"…" if len(missing) > 5 else ""}')
            out_df = df[present].copy()
            for c in missing:
                out_df[c] = np.nan
            out_df = out_df[out_cols]
        else:
            out_df = df[out_cols].copy()

        fname = os.path.join(RESULTS, f'xgb_{mode}_data_{split_name}.parquet')
        out_df.to_parquet(fname, index=False, compression='snappy')
        size_mb = os.path.getsize(fname) / 1024**2
        print(f'  Saved: xgb_{mode}_data_{split_name}.parquet  '
              f'({len(out_df):,} rows × {len(out_cols)} cols, {size_mb:.1f} MB)')
        all_splits.append(out_df)

    combined = pd.concat(all_splits, ignore_index=True)
    comb_path = os.path.join(RESULTS, "parquet", f'xgb_{mode}_data.parquet')
    combined.to_parquet(comb_path, index=False, compression='snappy')
    size_mb = os.path.getsize(comb_path) / 1024**2
    print(f'  Saved: xgb_{mode}_data.parquet  '
          f'({len(combined):,} rows × {len(combined.columns)} cols, {size_mb:.1f} MB)')

print('\nDone.')
