# ---------------------------------------------------------------------------
# 06. Run the trained MaxPool MIL model on validation and test sets to
#     produce per-patient predictions (probability + binary label).
#
# Inputs:  results/maxpool.pt, data/image_features.parquet,
#          train/val/test clinical CSVs
# Outputs: results/maxpool_predictions.csv
# ---------------------------------------------------------------------------

import os, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore')

_here    = os.path.dirname(os.path.abspath(__file__))           # scripts/final
BASE     = os.path.dirname(os.path.dirname(_here))              # project root
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS  = os.path.join(BASE, 'results')

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
X_COLS = [f'X{i}' for i in range(384)]


# ── Model (exact copy from training script) ────────────────────────────────────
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
ckpt      = torch.load(ckpt_path, map_location='cpu', weights_only=False)
state     = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
n_frac    = state['frac_enc.0.weight'].shape[1]
thr_f10   = float(ckpt.get('thr_f10', 0.5)) if isinstance(ckpt, dict) else 0.5

model = MaxPoolMILNet(n_clin=len(CLINICAL_COLS), n_frac=n_frac)
model.load_state_dict(state)
model.eval()
print(f'Loaded {ckpt_path}')
print(f'  n_frac={n_frac}  |  thr_f10={thr_f10:.4f}')


# ── Data helpers ───────────────────────────────────────────────────────────────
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


# ── Load data ──────────────────────────────────────────────────────────────────
print('\nLoading data...')
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()

mean_cols = [f'{c}_mean' for c in X_COLS if f'{c}_mean' in img_nb.columns]
max_cols  = [f'{c}_max'  for c in X_COLS if f'{c}_max'  in img_nb.columns]
frac_cols = [c for c in img_nb.columns
             if c.startswith('frac_') and 'blast' not in c][:n_frac]

print(f'  frac cols ({len(frac_cols)}): {frac_cols}')


# ── Normalization stats from training set ──────────────────────────────────────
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
print(f'  Normalization stats computed from {len(train_df)} training patients')
del tr


# ── Feature builder ────────────────────────────────────────────────────────────
def build_tensors(clin_df):
    df = clin_df.merge(img_nb, on=['year', 'album_id'], how='left')
    df['gender'] = pd.to_numeric(df.get('gender', 0), errors='coerce').fillna(0)

    has_img = (~df[mean_cols[0]].isna()).values

    # Clinical
    clin_arr = np.zeros((len(df), len(CLINICAL_COLS)), dtype=np.float32)
    for i, c in enumerate(CLINICAL_COLS):
        if c in df.columns:
            vals = df[c].values.astype(float)
            mu, sig = clin_stats.get(c, (0.0, 1.0))
            clin_arr[:, i] = np.where(np.isnan(vals), 0.0, (vals - mu) / sig)

    # Image mean
    im = df[mean_cols].fillna(0.0).values.astype(np.float32)
    im = (im - img_stats['mean_mu']) / img_stats['mean_std']
    im[~has_img] = 0.0

    # Image max
    ix = df[max_cols].fillna(0.0).values.astype(np.float32)
    ix = (ix - img_stats['max_mu']) / img_stats['max_std']
    ix[~has_img] = 0.0

    # Fracs
    fr = df[frac_cols].fillna(0.0).values.astype(np.float32)
    fr[~has_img] = 0.0

    labels = (df['event'].values.astype(np.float32)
              if 'event' in df.columns else np.zeros(len(df), np.float32))

    return (
        torch.FloatTensor(clin_arr),
        torch.FloatTensor(im),
        torch.FloatTensor(ix),
        torch.FloatTensor(fr),
        torch.BoolTensor(has_img),
        labels, has_img,
        df[['year', 'album_id']].reset_index(drop=True),
    )


# ── Inference ──────────────────────────────────────────────────────────────────
BETA2 = 10

def _fbeta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0

rows = []
for split, clin_df in [('validation', val_df), ('test', test_df)]:
    clin_t, mean_t, max_t, frac_t, has_t, labels, has_img, meta = build_tensors(clin_df)

    with torch.no_grad():
        probs = torch.sigmoid(model(clin_t, mean_t, max_t, frac_t, has_t)).numpy()

    preds = (probs >= thr_f10).astype(int)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec  = tp / (tp + fn) if tp + fn > 0 else 0.0

    print(f'\n{split.upper()} (thr={thr_f10:.4f}):')
    print(f'  TP={tp}  FP={fp}  FN={fn}  TN={tn}')
    print(f'  Recall={rec:.4f}  Prec={prec:.4f}  F10={_fbeta(tp,fp,fn):.4f}')
    print(f'  Patients with image: {has_img.sum()}/{len(has_img)}')

    for i in range(len(meta)):
        rows.append({
            'year':       meta['year'].iloc[i],
            'album_id':   meta['album_id'].iloc[i],
            'split':      split,
            'true_label': int(labels[i]),
            'prob':       round(float(probs[i]), 6),
            'pred_label': int(preds[i]),
            'has_image':  bool(has_img[i]),
        })

out_path = os.path.join(RESULTS, 'maxpool_predictions.csv')
pd.DataFrame(rows).to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
print(f'Rows: {len(rows)}  ({sum(r["split"]=="validation" for r in rows)} val, '
      f'{sum(r["split"]=="test" for r in rows)} test)')

