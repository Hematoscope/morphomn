# ---------------------------------------------------------------------------
# 11. Export feature matrices (parquet) used by the mean/max XGBoost ablation.
#
# Inputs:  clinical CSVs, image_features.parquet (mean/max + fractions)
# Outputs: per-mode + per-split parquet files plus combined parquet in results/
# ---------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

# ── Feature column lists (must match 13_xgboost_ablation.py exactly) ──────────
CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
X_COLS = [f'X{i}' for i in range(384)]

META_COLS = ['year', 'album_id', 'split', 'true_label']


# ── Data loading ───────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = (df['gender'].astype(str).str.upper()
                        .str.startswith('M').astype(float))
    return df


print('Loading clinical CSVs...')
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

print('Loading image features parquet...')
img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()

# Derive column lists dynamically (same logic as script 13)
mean_cols = [f'{c}_mean' for c in X_COLS if f'{c}_mean' in img_nb.columns]
max_cols  = [f'{c}_max'  for c in X_COLS if f'{c}_max'  in img_nb.columns]
frac_cols = [c for c in img_nb.columns
             if c.startswith('frac_') and c != 'frac_blast']

print(f'  mean cols: {len(mean_cols)}  max cols: {len(max_cols)}  '
      f'frac cols: {len(frac_cols)}')
print(f'  frac_cols: {frac_cols}')


# ── Merge clinical + image features ───────────────────────────────────────────
def merge_split(clin_df, split_name):
    df = clin_df.merge(img_nb, on=['year', 'album_id'], how='left')
    df.insert(2, 'split',      split_name)
    df.insert(3, 'true_label', df['event'].astype(int))
    return df


print('\nMerging splits with image features...')
tr = merge_split(train_df, 'train')
va = merge_split(val_df,   'validation')
te = merge_split(test_df,  'test')

print(f'  Train: {len(tr)}  Val: {len(va)}  Test: {len(te)}')


# ── Column sets per mode ───────────────────────────────────────────────────────
MODE_FEATURES = {
    'all':   CLINICAL_COLS + mean_cols + max_cols + frac_cols,
    'clin':  CLINICAL_COLS,
    'morph': mean_cols + max_cols + frac_cols,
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

        # Keep only columns that actually exist (safety for any schema drift)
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

        # Write per-split parquet
        fname = os.path.join(RESULTS, f'xgb_{mode}_data_{split_name}.parquet')
        out_df.to_parquet(fname, index=False, compression='snappy')
        size_mb = os.path.getsize(fname) / 1024**2
        print(f'  Saved: xgb_{mode}_data_{split_name}.parquet  '
              f'({len(out_df):,} rows × {len(out_cols)} cols, {size_mb:.1f} MB)')

        all_splits.append(out_df)

    # Combined file (all splits stacked)
    combined = pd.concat(all_splits, ignore_index=True)
    comb_path = os.path.join(RESULTS, f'xgb_{mode}_data.parquet')
    combined.to_parquet(comb_path, index=False, compression='snappy')
    size_mb = os.path.getsize(comb_path) / 1024**2
    print(f'  Saved: xgb_{mode}_data.parquet  '
          f'({len(combined):,} rows × {len(combined.columns)} cols, {size_mb:.1f} MB)')

print('\nDone.')
