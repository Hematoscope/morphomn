# ---------------------------------------------------------------------------
# 05. MaxPool MIL cell-level interpretability: cell-type-fraction gradient
#     importance and per-cell attribution scores via mean- and max-pool
#     channel gradients on raw cell embeddings.
#
# Inputs:  results/maxpool.pt, data/image_features.parquet,
#          data/patient_parquet_index.json, per-source cell parquet files,
#          train/test clinical CSVs
# Outputs: results/cell_type_importance_frac.{csv,png},
#          results/cell_scores_test.csv,
#          results/cell_type_score_summary.csv,
#          results/cell_importance_combined.png
# ---------------------------------------------------------------------------

import os, json, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
X_COLS = [f'X{i}' for i in range(384)]

# Cells excluded when building image_features.parquet (old version)
EXCLUDE_TYPES = {'BLAST'}


# ── Model ──────────────────────────────────────────────────────────────────────
class MaxPoolMILNet(nn.Module):
    def __init__(self, n_clin=18, n_frac=10, img_dim=128, clin_dim=64, dropout=0.3):
        super().__init__()
        self.feat_attn = nn.Sequential(nn.Linear(3, 64), nn.GELU(),
                                       nn.Linear(64, 1), nn.Sigmoid())
        self.max_enc  = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.mean_enc = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.branch_a = nn.Parameter(torch.FloatTensor([0.5]))
        self.frac_enc = nn.Sequential(
            nn.Linear(max(n_frac, 1), 32), nn.GELU(),
            nn.Dropout(dropout / 2), nn.Linear(32, 16), nn.GELU())
        self.clin_enc = nn.Sequential(
            nn.Linear(n_clin, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, clin_dim), nn.LayerNorm(clin_dim), nn.GELU())
        self.deconf   = nn.Linear(clin_dim, img_dim, bias=False)
        total         = img_dim + 16 + clin_dim
        self.head     = nn.Sequential(
            nn.Linear(total, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout / 2), nn.Linear(64, 1))
        self.clin_head = nn.Sequential(
            nn.Linear(clin_dim + 16, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, clin, img_mean, img_max, fracs, has):
        ce    = self.clin_enc(clin)
        fe    = self.frac_enc(fracs)
        diff  = img_max - img_mean
        _     = self.feat_attn(torch.stack([img_mean, img_max, diff], dim=-1)).squeeze(-1)
        alpha = torch.sigmoid(self.branch_a)
        ie    = alpha * self.max_enc(img_max) + (1 - alpha) * self.mean_enc(img_mean)
        cd    = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        ie    = ie - (ie * cd).sum(-1, keepdim=True) * cd
        logits_f = self.head(torch.cat([ie, fe, ce], dim=-1)).squeeze(-1)
        logits_c = self.clin_head(torch.cat([ce, fe], dim=-1)).squeeze(-1)
        return has.float() * logits_f + (1 - has.float()) * logits_c


# ── Load checkpoint ────────────────────────────────────────────────────────────
ckpt_path = os.path.join(RESULTS, 'maxpool.pt')
ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=False)
state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
n_frac  = state['frac_enc.0.weight'].shape[1]
thr_f10 = float(ckpt.get('thr_f10', 0.5)) if isinstance(ckpt, dict) else 0.5

model = MaxPoolMILNet(n_clin=len(CLINICAL_COLS), n_frac=n_frac)
model.load_state_dict(state)
model.eval()
print(f'Loaded {ckpt_path}  |  n_frac={n_frac}  |  thr={thr_f10:.4f}')


# ── Data ───────────────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = (df['gender'].astype(str).str.upper()
                        .str.startswith('M').astype(float))
    return df

print('\nLoading clinical data...')
train_df = load_clin('training_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()

mean_cols = [f'{c}_mean' for c in X_COLS if f'{c}_mean' in img_nb.columns]
max_cols  = [f'{c}_max'  for c in X_COLS if f'{c}_max'  in img_nb.columns]
frac_cols = [c for c in img_nb.columns
             if c.startswith('frac_') and 'blast' not in c][:n_frac]

# Friendly names for plot labels
frac_labels = [c.replace('frac_', '').replace('_', ' ').title() for c in frac_cols]

# Normalization stats from training set
tr = train_df.merge(img_nb, on=['year', 'album_id'], how='left')
tr['gender'] = pd.to_numeric(tr.get('gender', 0), errors='coerce').fillna(0)

clin_stats = {
    c: (float(tr[c].mean()), max(float(tr[c].std()), 1e-6))
    for c in CLINICAL_COLS if c in tr.columns
}
img_stats = {
    'mean_mu':  tr[mean_cols].mean().values.astype(np.float32),
    'mean_std': np.maximum(tr[mean_cols].std().values.astype(np.float32), 1e-6),
    'max_mu':   tr[max_cols].mean().values.astype(np.float32),
    'max_std':  np.maximum(tr[max_cols].std().values.astype(np.float32), 1e-6),
}
del tr
print(f'Normalization stats ready (train n={len(train_df)})')

# Merge test set with aggregated features
test_merged = test_df.merge(img_nb, on=['year', 'album_id'], how='left')
test_merged['gender'] = pd.to_numeric(
    test_merged.get('gender', 0), errors='coerce').fillna(0)
has_img_mask = (~test_merged[mean_cols[0]].isna()).values


def row_to_tensors(row_idx):
    """Return (clin_t, mean_t, max_t, frac_t, has_t) for a single test patient."""
    row = test_merged.iloc[row_idx]
    hi  = has_img_mask[row_idx]

    clin = np.zeros(len(CLINICAL_COLS), dtype=np.float32)
    for i, c in enumerate(CLINICAL_COLS):
        if c in test_merged.columns:
            v = float(row[c]) if not pd.isna(row.get(c, np.nan)) else 0.0
            mu, sig = clin_stats.get(c, (0.0, 1.0))
            clin[i] = (v - mu) / sig if not np.isnan(v) else 0.0

    def _norm(vals, mu, std):
        a = np.array(vals, dtype=np.float32)
        a[np.isnan(a)] = 0.0
        return (a - mu) / std

    im = _norm([row.get(c, 0.0) for c in mean_cols],
               img_stats['mean_mu'], img_stats['mean_std']) if hi else np.zeros(384, np.float32)
    ix = _norm([row.get(c, 0.0) for c in max_cols],
               img_stats['max_mu'],  img_stats['max_std']) if hi else np.zeros(384, np.float32)
    fr = np.array([row.get(c, 0.0) for c in frac_cols], dtype=np.float32) if hi else np.zeros(n_frac, np.float32)
    fr[np.isnan(fr)] = 0.0

    return (
        torch.FloatTensor(clin).unsqueeze(0),
        torch.FloatTensor(im).unsqueeze(0),
        torch.FloatTensor(ix).unsqueeze(0),
        torch.FloatTensor(fr).unsqueeze(0),
        torch.BoolTensor([hi]),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 1: Cell-type importance via fraction gradients
# ═══════════════════════════════════════════════════════════════════════════════
print('\n── Analysis 1: Fraction gradients ──────────────────────────────────────')

frac_grad_accum = np.zeros(n_frac, dtype=np.float64)
frac_val_accum  = np.zeros(n_frac, dtype=np.float64)  # to compute mean fraction
n_img_patients  = 0

img_indices = np.where(has_img_mask)[0]
print(f'Test patients with images: {len(img_indices)}/{len(test_merged)}')

for idx in img_indices:
    clin_t, mean_t, max_t, frac_t, has_t = row_to_tensors(idx)
    frac_t = frac_t.requires_grad_(True)

    logit = model(clin_t, mean_t, max_t, frac_t, has_t)
    prob  = torch.sigmoid(logit)
    prob.backward()

    frac_grad_accum += frac_t.grad.detach().numpy()[0]
    frac_val_accum  += frac_t.detach().numpy()[0]   # raw fraction values
    n_img_patients  += 1

mean_frac_grad = frac_grad_accum / max(n_img_patients, 1)
mean_frac_val  = frac_val_accum  / max(n_img_patients, 1)  # mean proportion

# Normalised importance: gradient × mean_fraction
# Answers: "how much does this cell type's typical abundance move the risk score?"
# This down-weights rare types (e.g. basophil) whose high raw gradient only fires
# on the vanishingly small fraction of cells that are actually of that type.
norm_importance = mean_frac_grad * mean_frac_val

# Build importance DataFrame
frac_imp_df = pd.DataFrame({
    'cell_type':         frac_labels,
    'frac_col':          frac_cols,
    'mean_frac':         mean_frac_val,
    'mean_gradient':     mean_frac_grad,
    'norm_importance':   norm_importance,   # gradient × mean_frac
    'abs_gradient':      np.abs(mean_frac_grad),
    'abs_norm_importance': np.abs(norm_importance),
    'direction': ['increases_risk' if g > 0 else 'decreases_risk'
                  for g in norm_importance],
}).sort_values('abs_norm_importance', ascending=False)

frac_imp_path = os.path.join(RESULTS, 'cell_type_importance_frac.csv')
frac_imp_df.to_csv(frac_imp_path, index=False)
print(f'Saved: {frac_imp_path}')
print(frac_imp_df[['cell_type','mean_frac','mean_gradient',
                    'norm_importance','direction']].to_string(index=False))

# ── Two-panel bar chart: raw gradient (left) vs normalised importance (right) ──
from matplotlib.patches import Patch

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, metric, xlabel, title_suffix, sort_col in [
    (axes[0],
     'mean_gradient',
     '∂risk / ∂fraction   (raw gradient)',
     'Raw gradient',
     'abs_gradient'),
    (axes[1],
     'norm_importance',
     'gradient × mean fraction   (prevalence-weighted)',
     'Normalised importance',
     'abs_norm_importance'),
]:
    order = frac_imp_df.sort_values(sort_col, ascending=True)
    colors = ['#C62828' if d == 'increases_risk' else '#1565C0'
              for d in order['direction']]
    ax.barh(range(len(order)), order[metric], color=colors,
            edgecolor='white', linewidth=0.5)
    ax.axvline(0, color='#333333', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order['cell_type'], fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(f'{title_suffix}\n(red = increases risk, blue = decreases risk)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

fig.legend(handles=[Patch(color='#C62828', label='Increases risk'),
                    Patch(color='#1565C0', label='Decreases risk')],
           loc='lower center', ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.04))
fig.suptitle('Cell-type fraction importance — MaxPool MIL (test set)',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()

fig_path = os.path.join(RESULTS, 'cell_type_importance_frac.png')
fig.savefig(fig_path, dpi=600, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {fig_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 2: Per-cell attribution scores
# ═══════════════════════════════════════════════════════════════════════════════
print('\n── Analysis 2: Per-cell scores ─────────────────────────────────────────')
print('Formula:')
print('  score(cell_i) = dot(e_i, g_mean)/N  [mean-pool channel]')
print('                + dot(e_i * argmax_mask_i, g_max)  [max-pool channel]')

with open(os.path.join(DATA, 'patient_parquet_index.json')) as f:
    pq_index = json.load(f)

# Map test patients to their parquet file; group for efficient I/O
test_meta = test_merged[['year', 'album_id']].copy()
test_meta['true_label'] = test_df['event'].values if 'event' in test_df.columns else 0
test_meta = test_meta.reset_index(drop=True)

# Compute predictions for all test patients (needed for output CSV)
with torch.no_grad():
    clin_all = np.zeros((len(test_merged), len(CLINICAL_COLS)), dtype=np.float32)
    for i, c in enumerate(CLINICAL_COLS):
        if c in test_merged.columns:
            vals = test_merged[c].values.astype(float)
            mu, sig = clin_stats.get(c, (0.0, 1.0))
            clin_all[:, i] = np.where(np.isnan(vals), 0.0, (vals - mu) / sig)

    im_all = test_merged[mean_cols].fillna(0.0).values.astype(np.float32)
    im_all = (im_all - img_stats['mean_mu']) / img_stats['mean_std']
    im_all[~has_img_mask] = 0.0

    ix_all = test_merged[max_cols].fillna(0.0).values.astype(np.float32)
    ix_all = (ix_all - img_stats['max_mu']) / img_stats['max_std']
    ix_all[~has_img_mask] = 0.0

    fr_all = test_merged[frac_cols].fillna(0.0).values.astype(np.float32)
    fr_all[~has_img_mask] = 0.0

    probs_all = torch.sigmoid(model(
        torch.FloatTensor(clin_all),
        torch.FloatTensor(im_all),
        torch.FloatTensor(ix_all),
        torch.FloatTensor(fr_all),
        torch.BoolTensor(has_img_mask),
    )).numpy()

# ── Compute per-patient gradients for img_mean and img_max ────────────────────
print('Computing per-patient img gradients...')
g_mean_all = {}  # row_idx -> 384-dim gradient w.r.t. raw img_mean
g_max_all  = {}  # row_idx -> 384-dim gradient w.r.t. raw img_max

for idx in img_indices:
    clin_t, mean_t, max_t, frac_t, has_t = row_to_tensors(idx)
    mean_t = mean_t.requires_grad_(True)
    max_t  = max_t.requires_grad_(True)

    logit = model(clin_t, mean_t, max_t, frac_t, has_t)
    torch.sigmoid(logit).backward()

    # De-normalise: gradient w.r.t. raw = gradient w.r.t. norm / std
    g_mean_all[idx] = (mean_t.grad.detach().numpy()[0]
                       / img_stats['mean_std']).astype(np.float64)
    g_max_all[idx]  = (max_t.grad.detach().numpy()[0]
                       / img_stats['max_std']).astype(np.float64)

print(f'Gradients computed for {len(g_mean_all)} patients')

# ── Group patients by parquet file ─────────────────────────────────────────────
file_to_indices = {}
for row_idx in img_indices:
    yr  = test_meta['year'].iloc[row_idx]
    aid = test_meta['album_id'].iloc[row_idx]
    key = f'{yr}|{aid}'
    if key not in pq_index:
        continue
    fpath = os.path.join(BASE, pq_index[key])
    file_to_indices.setdefault(fpath, []).append(row_idx)

print(f'Parquet files to process: {len(file_to_indices)}')

# ── Process each parquet file ──────────────────────────────────────────────────
import polars as pl
import gc

# Free large objects no longer needed to reclaim memory before heavy I/O
del train_df, img_nb, test_merged
gc.collect()

# Gradient arrays: use float32 to halve memory
g_mean_all = {k: v.astype(np.float32) for k, v in g_mean_all.items()}
g_max_all  = {k: v.astype(np.float32) for k, v in g_max_all.items()}

READ_COLS = ['year', 'album_id', 'celltype'] + X_COLS
cell_rows  = []

for fi, (fpath, row_idxs) in enumerate(file_to_indices.items()):
    print(f'  [{fi+1}/{len(file_to_indices)}] {os.path.basename(fpath)} '
          f'({len(row_idxs)} patients)', end='  ', flush=True)

    years_needed = list({test_meta['year'].iloc[i]     for i in row_idxs})
    aids_needed  = list({test_meta['album_id'].iloc[i] for i in row_idxs})

    # Polars lazy scan with predicate pushdown — memory-efficient even on
    # single-row-group parquet files
    df_pq = (
        pl.scan_parquet(fpath)
          .filter(
              pl.col('year').is_in(years_needed) &
              pl.col('album_id').is_in(aids_needed)
          )
          .select(READ_COLS)
          .collect(engine='streaming')
          .to_pandas()
    )
    gc.collect()

    df_pq['year']     = df_pq['year'].astype(str).str.strip()
    df_pq['album_id'] = df_pq['album_id'].astype(str).str.strip()

    n_cells_written = 0
    for row_idx in row_idxs:
        yr  = test_meta['year'].iloc[row_idx]
        aid = test_meta['album_id'].iloc[row_idx]

        mask = ((df_pq['year'] == yr) &
                (df_pq['album_id'] == aid) &
                (~df_pq['celltype'].isin(EXCLUDE_TYPES)))
        cells = df_pq[mask].reset_index(drop=True)
        if len(cells) == 0:
            continue

        N     = len(cells)
        E     = cells[X_COLS].values.astype(np.float32)  # (N, 384)

        g_mean = g_mean_all[row_idx]  # (384,) float32
        g_max  = g_max_all[row_idx]   # (384,) float32

        # Mean-pool channel
        score_mean_ch = (E @ g_mean) / N   # (N,)

        # Max-pool channel — credit the cell that achieved each dimension's max
        col_max       = E.max(axis=0, keepdims=True)            # (1, 384)
        argmax_mask   = (E == col_max).astype(np.float32)       # (N, 384)
        tie_counts    = argmax_mask.sum(axis=0, keepdims=True).clip(min=1)
        argmax_w      = argmax_mask / tie_counts                 # (N, 384)
        score_max_ch  = (argmax_w * E) @ g_max                  # (N,)

        score_total   = score_mean_ch + score_max_ch             # (N,)

        prob       = float(probs_all[row_idx])
        true_label = int(test_meta['true_label'].iloc[row_idx])

        for ci in range(N):
            cell_rows.append({
                'year':          yr,
                'album_id':      aid,
                'celltype':      cells['celltype'].iloc[ci],
                'score_mean_ch': round(float(score_mean_ch[ci]), 6),
                'score_max_ch':  round(float(score_max_ch[ci]),  6),
                'score':         round(float(score_total[ci]),   6),
                'prob':          round(prob, 6),
                'true_label':    true_label,
            })
            n_cells_written += 1

    print(f'cells={n_cells_written}')

    del df_pq
    gc.collect()

# ── Save per-cell CSV ──────────────────────────────────────────────────────────
cell_df = pd.DataFrame(cell_rows)
cell_path = os.path.join(RESULTS, 'cell_scores_test.csv')
cell_df.to_csv(cell_path, index=False)
print(f'\nSaved: {cell_path}')
print(f'Total cells scored: {len(cell_df):,}')
print(cell_df.groupby('celltype')['score'].describe().round(4).to_string())

# ── Summary: mean score by cell type ──────────────────────────────────────────
ct_summary = (cell_df.groupby('celltype')['score']
              .agg(['mean', 'median', 'std', 'count'])
              .rename(columns={'mean': 'mean_score', 'median': 'median_score',
                               'std': 'std_score', 'count': 'n_cells'})
              .sort_values('mean_score', ascending=False))
ct_summary_path = os.path.join(RESULTS, 'cell_type_score_summary.csv')
ct_summary.to_csv(ct_summary_path)
print(f'\nCell-type score summary saved: {ct_summary_path}')
print(ct_summary.round(4).to_string())

# ── Plot: mean cell-type score (per-cell attribution) ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: prevalence-normalised frac importance
ax = axes[0]
order = frac_imp_df.sort_values('abs_norm_importance', ascending=True)
colors = ['#C62828' if d == 'increases_risk' else '#1565C0'
          for d in order['direction']]
ax.barh(range(len(order)), order['norm_importance'], color=colors,
        edgecolor='white', linewidth=0.5)
ax.axvline(0, color='#333333', linewidth=0.8, linestyle='--')
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order['cell_type'], fontsize=10)
ax.set_xlabel('Gradient × mean fraction  (prevalence-weighted)', fontsize=10)
ax.set_title('A  Cell-type fraction importance\n(normalised by prevalence)',
             fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

# Right: mean per-cell attribution score by cell type
ax = axes[1]
ct_plot = ct_summary.sort_values('mean_score', ascending=True)
colors2 = ['#C62828' if v > 0 else '#1565C0' for v in ct_plot['mean_score']]
ax.barh(range(len(ct_plot)), ct_plot['mean_score'], color=colors2,
        edgecolor='white', linewidth=0.5)
# Error bars (±1 std / sqrt(n))
se = ct_plot['std_score'] / np.sqrt(ct_plot['n_cells'].clip(lower=1))
ax.errorbar(ct_plot['mean_score'], range(len(ct_plot)),
            xerr=se, fmt='none', color='#444444', linewidth=1, capsize=3)
ax.axvline(0, color='#333333', linewidth=0.8, linestyle='--')
ax.set_yticks(range(len(ct_plot)))
ax.set_yticklabels([c.replace('_', ' ').title() for c in ct_plot.index], fontsize=10)
ax.set_xlabel('Mean per-cell attribution score', fontsize=10)
ax.set_title('B  Per-cell attribution score by type\n(mean ± SE across all scored cells)',
             fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

from matplotlib.patches import Patch
fig.legend(handles=[Patch(color='#C62828', label='Increases risk'),
                    Patch(color='#1565C0', label='Decreases risk')],
           loc='lower center', ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.02))

fig.suptitle('MaxPool MIL — Morphological feature importance at cell level',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()

combined_path = os.path.join(RESULTS, 'cell_importance_combined.png')
fig.savefig(combined_path, dpi=600, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {combined_path}')
print('\nDone.')
