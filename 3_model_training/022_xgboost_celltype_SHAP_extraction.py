"""
022_xgboost_celltype_SHAP_extraction.py
========================================
SHAP extraction for the XGBoost Cox celltype "all" model (013b).

Feature set matches 013b exactly (all variant):
  18 clinical + selected per-cell-type p95/mean/p05 features + cell-type fractions

Cell counts (n_cells, etc.) are intentionally excluded — only proportions (frac_*)
are included.

Inputs
------
  data/training_set_clinical.csv
  data/image_features.parquet             ← frac_* columns only
  data/image_features_celltype.parquet    ← p95/mean/p05 per cell type
  data/selected_imaging_features.json     ← selected feature names
  results/xgboost_cox/xgb_cox_celltype_model.json   ← trained by 013b

Outputs → results/xgboost_cox/
-------------------------------
  top_25_shap.csv           — top-25 feature names by mean |SHAP|
  SHAP_score.csv            — patient table: meta + features + SHAP_{top25}
  shap_importance.png       — mean |SHAP| bar chart
  shap_beeswarm.png         — SHAP summary dot plot (colour = feature value)
"""

import os, gc, json
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# ── Paths ─────────────────────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'xgboost_cox')
os.makedirs(RESULTS, exist_ok=True)

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')
MODEL_PATH = os.path.join(RESULTS, 'xgb_cox_celltype_model.json')   # 013b "all" model

TOP_N      = 25
CHUNK_SIZE = 2000

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]

print("=" * 65)
print("027: XGBoost Cox celltype 'all' model — SHAP extraction")
print(f"  model : {MODEL_PATH}")
print("=" * 65)

# ── Load selected imaging features ────────────────────────────────────────────
print("\nLoading selected imaging features...")
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f"  {len(SIG_COLS)} features (p95/mean/p05 per cell type)")

# ── Load clinical data ────────────────────────────────────────────────────────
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

# ── Merge and build feature matrix ───────────────────────────────────────────
df = train_df.merge(frac_df, on=['year','album_id'], how='left')
df = df.merge(ct_df,       on=['year','album_id'], how='left')
del frac_df, ct_df, train_df; gc.collect()

clin_cols  = [c for c in CLINICAL_COLS if c in df.columns]
morph_cols = [c for c in SIG_COLS + frac_cols if c in df.columns]
feat_cols  = clin_cols + morph_cols   # "all" = clinical + imaging + fracs

X        = df[feat_cols].values.astype(np.float32)
y_binary = df['event'].values.astype(int) if 'event' in df.columns else np.zeros(len(df), int)

meta_df = df[['year', 'album_id']].copy()
meta_df['split']      = 'train'
meta_df['true_label'] = y_binary
meta_df = meta_df.reset_index(drop=True)
del df; gc.collect()

print(f"  Feature matrix: {X.shape[0]:,} samples × {X.shape[1]} features")
print(f"  Clinical: {len(clin_cols)} | Morphology: {len(morph_cols)}")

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
    contrib = model.predict(Dchk, pred_contribs=True)[:, :-1]   # drop bias column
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

# ── Direction: Spearman corr(feature value, SHAP value) per feature ───────────
# mean_shap across training set is unreliable (≈0 by definition of SHAP).
# Positive correlation → higher feature value → higher hazard → ↑ risk.
print("Computing feature-SHAP Spearman correlations for direction...")
direction = np.zeros(len(feat_cols))
for i in range(len(feat_cols)):
    corr, _ = spearmanr(X[:, i], shap_vals[:, i], nan_policy='omit')
    direction[i] = 1.0 if (np.isfinite(corr) and corr >= 0) else -1.0

# ── Save top feature names ────────────────────────────────────────────────────
pd.DataFrame({'variable': top_feats}).to_csv(
    os.path.join(RESULTS, 'top_25_shap.csv'), index=False)
print("  Saved top_25_shap.csv")

# ── Save per-feature SHAP summary (all features, for downstream analysis) ─────
summary_df = pd.DataFrame({
    'feature':        feat_cols,
    'mean_abs_shap':  mean_abs,
    'direction':      direction,          # +1 = ↑ risk, -1 = ↓ risk
    'spearman_corr':  [spearmanr(X[:, i], shap_vals[:, i], nan_policy='omit')[0]
                       for i in range(len(feat_cols))],
}).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
summary_df.to_csv(os.path.join(RESULTS, 'SHAP_score.csv'), index=False)
print(f"  Saved SHAP_score.csv  ({len(summary_df)} features × {summary_df.shape[1]} cols)")

# ── Save per-sample SHAP for top-25 features ──────────────────────────────────
top_shap_df = pd.DataFrame(shap_vals[:, top_idx],
                            columns=[f'SHAP_{f}' for f in top_feats])
out_df = pd.concat([meta_df.reset_index(drop=True), top_shap_df], axis=1)
out_df.to_csv(os.path.join(RESULTS, 'SHAP_score_samples.csv'), index=False)
print(f"  Saved SHAP_score_samples.csv  ({out_df.shape[0]:,} rows × {out_df.shape[1]} cols)")
del out_df, top_shap_df; gc.collect()

# ── Feature display-name mapping ──────────────────────────────────────────────
FEAT_LABELS = {
    'age':                      'Age',
    'plt':                      'PLT',
    'rdw':                      'RDW',
    'frac_segmented_neutrophil':'Segm neutrophils (%, image)',
    'mch':                      'MCH',
    'mcv':                      'MCV',
    'wbc':                      'WBC',
    'ne':                       'Neutrophils (%)',
    'hct':                      'HCT',
    'hb':                       'HB',
    'band':                     'Band neutrophils (%)',
    'frac_band_neutrophil':     'Band neutrophils (image, %)',
    'mo':                       'Monocytes (%)',
    'frac_monocyte':            'Monocytes (%, image)',
    'mchc':                     'MCHC',
    'frac_giant_platelet':      'Giant platelets (%, image)',
    'myelo':                    'Myelocytes (%)',
    'eo':                       'Eosinophils (%)',
}

# ── Plot 1: mean |SHAP| bar chart, colour = direction ─────────────────────────
top_dir      = direction[top_idx]
top_mean_abs = mean_abs[top_idx]
# Sort ascending so most important is at top of barh
order  = np.argsort(top_mean_abs)
labels = [FEAT_LABELS.get(top_feats[i], top_feats[i]) for i in order]
vals   = top_mean_abs[order]
colors = ['#C0392B' if top_dir[i] >= 0 else '#2980B9' for i in order]

fig, ax = plt.subplots(figsize=(8, max(5, TOP_N * 0.35 + 1)))
ax.barh(range(TOP_N), vals, color=colors, edgecolor='white', linewidth=0.4, height=0.75)
ax.set_yticks(range(TOP_N)); ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel('Mean |SHAP value| (log-hazard units)', fontsize=11)
ax.set_title(f'XGBoost Cox Celltype (all) — Top {TOP_N} features\n'
             'Train set  |  red = ↑ risk, blue = ↓ risk', fontsize=12)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor='#C0392B', label='↑ increases risk'),
                   Patch(facecolor='#2980B9', label='↓ decreases risk')],
          loc='lower right', fontsize=9, framealpha=0.8)
ax.grid(axis='x', alpha=0.3); ax.spines[['top','right']].set_visible(False)
# Remove extra whitespace at bottom (above origin / before lowest y-axis label)
ax.set_ylim(-0.5, TOP_N - 0.5)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'shap_importance.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(RESULTS, 'shap_importance.svg'), bbox_inches='tight')

plt.close()
print("  Saved shap_importance.png")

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
ax.set_yticks(range(TOP_N)); ax.set_yticklabels(top_feats[::-1], fontsize=8)
ax.set_xlabel('SHAP value (impact on log-hazard)', fontsize=11)
ax.set_title(f'XGBoost Cox Celltype (all) — SHAP Summary (top {TOP_N})\n'
             'dot = one patient  |  colour = feature value (blue=low, red=high)', fontsize=11)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0,1)); sm.set_array([])
fig.colorbar(sm, ax=ax, label='Normalised feature value', shrink=0.6)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'shap_beeswarm.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(RESULTS, 'shap_beeswarm.svg'), bbox_inches='tight')

plt.close()
print("  Saved shap_beeswarm.png")

print("\n" + "=" * 65)
print("027 DONE")
print("=" * 65)
