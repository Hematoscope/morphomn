"""
023_xgboost_SHAP_extraction.py
================================
SHAP extraction for the XGBoost Cox celltype "morphology" model (013b).

Feature set matches 013b exactly (morphology variant):
  selected per-cell-type p95/mean/p05 features + cell-type fractions
  (no clinical features)

Cell counts (n_cells, etc.) are intentionally excluded — only proportions (frac_*)
are included.

Inputs
------
  data/training_set_clinical.csv           ← year/album_id/event keys
  data/image_features.parquet             ← frac_* columns only
  data/image_features_celltype.parquet    ← p95/mean/p05 per cell type
  data/selected_imaging_features.json
  results/xgboost_cox/xgb_cox_celltype_morphology_model.json   ← trained by 013b

Outputs → results/xgboost_cox/
-------------------------------
  top_25_shap_morphology.csv
  SHAP_score_morphology.csv
  shap_importance_morphology.png
  shap_beeswarm_morphology.png
"""

import os, gc, json
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'xgboost_cox')
os.makedirs(RESULTS, exist_ok=True)

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')
MODEL_PATH = os.path.join(RESULTS, 'xgb_cox_celltype_morphology_model.json')   # 013b morphology model

TOP_N      = 25
CHUNK_SIZE = 2000

FEAT_LABELS = {
    'hb':                   'HB',
    'band':                 'Band neutrophils (%)',
    'frac_band_neutrophil': 'Band neutrophils (image, %)',
}

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]

print("=" * 65)
print("028: XGBoost Cox celltype 'morphology' model — SHAP extraction")
print(f"  model : {MODEL_PATH}")
print("=" * 65)

# ── Load selected imaging features ────────────────────────────────────────────
print("\nLoading selected imaging features...")
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f"  {len(SIG_COLS)} features (p95/mean/p05 per cell type)")

# ── Load clinical data (for year/album_id/event keys only) ────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    return df

print("Loading training data...")
train_df = load_clin('training_set_clinical.csv')
print(f"  {len(train_df)} training samples")

# ── Load fractions (proportions only, no counts) ──────────────────────────────
_img     = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
_img['year']     = _img['year'].astype(str).str.strip()
_img['album_id'] = _img['album_id'].astype(str).str.strip()
frac_cols = [c for c in _img.columns if c.startswith('frac_') and c != 'frac_blast']
frac_df   = _img[['year', 'album_id'] + frac_cols].copy()
del _img; gc.collect()
print(f"  {len(frac_cols)} fraction columns (proportions)")

# ── Load per-cell-type features (selected columns only) ───────────────────────
print("Loading per-cell-type imaging features (polars)...")
ct_df = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'] + SIG_COLS)
ct_df = ct_df.with_columns([
    pl.col('year').cast(pl.Utf8).str.strip_chars(),
    pl.col('album_id').cast(pl.Utf8).str.strip_chars(),
]).to_pandas()
print(f"  {ct_df.shape[0]:,} rows × {ct_df.shape[1]} cols")

# ── Merge and build MORPHOLOGY-only feature matrix ────────────────────────────
df = train_df.merge(frac_df, on=['year','album_id'], how='left')
df = df.merge(ct_df,       on=['year','album_id'], how='left')
del frac_df, ct_df, train_df; gc.collect()

# Morphology only: p95/mean/p05 features + fractions (no clinical)
feat_cols = [c for c in SIG_COLS + frac_cols if c in df.columns]

X        = df[feat_cols].values.astype(np.float32)
y_binary = df['event'].values.astype(int) if 'event' in df.columns else np.zeros(len(df), int)

meta_df = df[['year', 'album_id']].copy()
meta_df['split']      = 'train'
meta_df['true_label'] = y_binary
meta_df = meta_df.reset_index(drop=True)
del df; gc.collect()

print(f"  Feature matrix: {X.shape[0]:,} samples × {X.shape[1]} features")

# ── Load model ────────────────────────────────────────────────────────────────
print("\nLoading model...")
model = xgb.Booster()
model.load_model(MODEL_PATH)
print("  Model loaded.")

# ── Compute SHAP in chunks ────────────────────────────────────────────────────
print(f"\nComputing SHAP values in chunks of {CHUNK_SIZE}...")
n, chunks = len(X), []
for start in range(0, n, CHUNK_SIZE):
    end     = min(start + CHUNK_SIZE, n)
    Dchk    = xgb.DMatrix(X[start:end], feature_names=feat_cols)
    contrib = model.predict(Dchk, pred_contribs=True)[:, :-1]
    chunks.append(contrib.astype(np.float32))
    del Dchk, contrib; gc.collect()
    if (start // CHUNK_SIZE) % 5 == 0:
        print(f"  chunk {start//CHUNK_SIZE + 1}/{(n + CHUNK_SIZE - 1)//CHUNK_SIZE}")

shap_vals = np.vstack(chunks)
del chunks; gc.collect()
print(f"  SHAP matrix assembled: {shap_vals.shape}")

# ── Top N features by mean |SHAP| ─────────────────────────────────────────────
mean_abs  = np.abs(shap_vals).mean(axis=0)
top_idx   = np.argsort(mean_abs)[::-1][:TOP_N]
top_feats = [feat_cols[i] for i in top_idx]
print(f"\nTop {TOP_N} features: {top_feats[:5]} ...")

# ── Save top feature names ────────────────────────────────────────────────────
pd.DataFrame({'variable': top_feats}).to_csv(
    os.path.join(RESULTS, 'top_25_shap_morphology.csv'), index=False)
print("  Saved top_25_shap_morphology.csv")

# ── SHAP_score_morphology.csv ─────────────────────────────────────────────────
feat_df     = pd.DataFrame(X, columns=feat_cols)
top_shap_df = pd.DataFrame(shap_vals[:, top_idx],
                            columns=[f'SHAP_{f}' for f in top_feats])
out_df = pd.concat([meta_df, feat_df, top_shap_df], axis=1)
out_df.to_csv(os.path.join(RESULTS, 'SHAP_score_morphology.csv'), index=False)
print(f"  Saved SHAP_score_morphology.csv  ({out_df.shape[0]:,} rows × {out_df.shape[1]} cols)")
del out_df, feat_df; gc.collect()

# ── Plot 1: mean |SHAP| bar chart ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, max(5, TOP_N * 0.35 + 1)))
vals = mean_abs[top_idx]
ax.barh(range(TOP_N), vals[::-1], color='darkorange')
ax.set_yticks(range(TOP_N)); ax.set_yticklabels([FEAT_LABELS.get(f, f) for f in top_feats[::-1]], fontsize=8)
ax.set_xlabel('Mean |SHAP value| (log-hazard units)', fontsize=11)
ax.set_title(f'XGBoost Cox Celltype (morphology) — Top {TOP_N} Features\n'
             'Mean Absolute SHAP (train set)', fontsize=12)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'shap_importance_morphology.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(RESULTS, 'shap_importance_morphology.svg'), bbox_inches='tight')

plt.close()
print("  Saved shap_importance_morphology.png")

# ── Plot 2: SHAP beeswarm ─────────────────────────────────────────────────────
rng  = np.random.default_rng(42)
cmap = plt.cm.RdBu_r

fig, ax = plt.subplots(figsize=(9, max(5, TOP_N * 0.4 + 1)))
for rank, (fi, feat) in enumerate(zip(top_idx, top_feats)):
    y_pos   = TOP_N - 1 - rank
    sv      = shap_vals[:, fi]
    fv      = X[:, fi]
    p1, p99 = np.nanpercentile(fv, [1, 99])
    fnorm   = np.clip((fv-p1)/(p99-p1+1e-9), 0, 1) if p99>p1 else np.full_like(fv, 0.5)
    jitter  = rng.uniform(-0.35, 0.35, len(sv))
    ax.scatter(sv, y_pos+jitter, c=fnorm, cmap=cmap,
               alpha=0.25, s=4, vmin=0, vmax=1, linewidths=0)

ax.axvline(0, color='k', lw=0.8, ls='--')
ax.set_yticks(range(TOP_N)); ax.set_yticklabels([FEAT_LABELS.get(f, f) for f in top_feats[::-1]], fontsize=8)
ax.set_xlabel('SHAP value (impact on log-hazard)', fontsize=11)
ax.set_title(f'XGBoost Cox Celltype (morphology) — SHAP Summary (top {TOP_N})\n'
             'dot = one patient  |  colour = feature value (blue=low, red=high)', fontsize=11)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0,1)); sm.set_array([])
fig.colorbar(sm, ax=ax, label='Normalised feature value', shrink=0.6)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'shap_beeswarm_morphology.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(RESULTS, 'shap_beeswarm_morphology.svg'), bbox_inches='tight')

plt.close()
print("  Saved shap_beeswarm_morphology.png")

print("\n" + "=" * 65)
print("028 DONE")
print("=" * 65)
