"""
007_maxpool_cox.py
==================
Cox-based MaxPool MIL for preleukemia risk prediction.

Architecture
------------
Combines per-sample mean and max pooled image embeddings (384-D each from
image_features_noblast.parquet and image_features_aggregated.parquet),
cell-type fraction features (11 counts normalised to fractions from
celltype_agg.parquet), and clinical features (18 cols from the clinical CSVs).

Branches:
  mean_enc    : Linear(384→256, LN+GELU) → Linear(256→128, LN+GELU) → output 128
  max_enc     : same shape, output 128
  img_fuse    : weighted blend α·max + (1-α)·mean → 128-dim embedding
  frac_enc    : Linear(11→32, GELU+Dropout) → Linear(32→16, GELU) → 16-dim
  clin_enc    : Linear(18→64, LN+GELU+Dropout) → Linear(64→64, GELU) → 64-dim
  deconf      : clinical de-confounding of image embedding (same as ABMIL)
  hazard_head : Linear(208→128, LN+GELU+Dropout) → Linear(128→64, GELU+Dropout) → Linear(64→1)
  clin_hazard : clinical-only fallback for samples without image data

Loss
----
  Primary : Cox partial log-likelihood (Breslow approximation) — identical to 02b
  No auxiliary head (MaxPool model operates on aggregated statistics, not per-cell)

Early stopping: Harrell C-index on validation set (PATIENCE=10).

Inputs
------
  data/original/image_features_noblast.parquet     (X0_mean..X383_mean per sample)
  data/original/image_features_aggregated.parquet  (X0_max..X383_max per sample)
  data/original/celltype_agg.parquet               ({TYPE}_res_count per sample)
  data/{training,validation,test}_set_clinical.csv
  data/original/{training,validation,test}_set.xlsx

Outputs
-------
  results/maxpool_cox_val_probs.npy
  results/maxpool_cox_test_probs.npy
  results/maxpool_cox_best.pt
  results/maxpool_cox_results.csv
  results/maxpool_cox_evaluation.png
"""

import os, gc, time, warnings, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
#from lifelines.statistics import concordance_index
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cox_eval import cox_eval, print_cox

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'maxpool_cox')
os.makedirs(RESULTS, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Hyperparameters ───────────────────────────────────────────────────────────
N_TYPES   = 11
IMG_DIM   = 128   # output dim of each image encoder branch (mean / max)
FRAC_DIM  = 16
CLIN_DIM  = 64
DROPOUT   = 0.30
N_EPOCHS  = 80
PATIENCE  = 10
LR        = 3e-4
BATCH     = 256
SEED      = 42

# FRAC_COLS and N_TYPES are detected dynamically from image_features.parquet below

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band'
]
N_CLIN = len(CLINICAL_COLS)  # 18

MEAN_COLS = [f'X{i}_mean' for i in range(384)]
MAX_COLS  = [f'X{i}_max'  for i in range(384)]

np.random.seed(SEED); torch.manual_seed(SEED)

print("=" * 65)
print("04b: MaxPool MIL + Cox Partial Likelihood")
print(f"  Device: {device} | BATCH={BATCH} | LR={LR} | PATIENCE={PATIENCE}")
print("=" * 65)

# ── F-beta helpers ────────────────────────────────────────────────────────────
BETA2     = 10
MIN_TP_FP = 0.1

def f10(tp, fp, fn):
    d = (1 + BETA2) * tp + BETA2 * fn + fp
    return (1 + BETA2) * tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=500):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, n):
        yp = (y_score >= t)
        tp = int((yp  & (y_true == 1)).sum())
        fp = int((yp  & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0: continue
        if fp > 0 and tp < MIN_TP_FP * fp: continue
        v = f10(tp, fp, fn)
        if v > best_f: best_f, best_t = v, t
    return best_t, best_f

def eval_preds(y_true, y_score, thr):
    yp   = (y_score >= thr).astype(int)
    tp   = int(((yp == 1) & (y_true == 1)).sum())
    fp   = int(((yp == 1) & (y_true == 0)).sum())
    fn   = int(((yp == 0) & (y_true == 1)).sum())
    tn   = int(((yp == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec  = tp / (tp + fn) if tp + fn > 0 else 0.0
    return dict(auroc=float(roc_auc_score(y_true, y_score)),
                f10=f10(tp, fp, fn), prec=prec, rec=rec,
                tp=tp, fp=fp, fn=fn, tn=tn)

# ── Data loading ──────────────────────────────────────────────────────────────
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

def get_survival_arrays(clin_df):
    """Extract time_to_event and event directly from the clinical CSV (no xlsx needed)."""
    t = pd.to_numeric(clin_df.get('time_to_event', pd.Series(dtype=float)),
                      errors='coerce').fillna(1.0).clip(lower=1.0).values.astype(np.float32)
    e = clin_df['event'].fillna(0).values.astype(np.float32) if 'event' in clin_df.columns \
        else np.zeros(len(clin_df), dtype=np.float32)
    return t, e

print("\nLoading clinical data...")
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

print("Extracting survival labels from clinical data...")
train_times, train_events = get_survival_arrays(train_df)
val_times,   val_events   = get_survival_arrays(val_df)
test_times,  test_events  = get_survival_arrays(test_df)

for nm, ev, ti in [('train', train_events, train_times),
                   ('val',   val_events,   val_times),
                   ('test',  test_events,  test_times)]:
    print(f"  {nm}: {len(ev)} | events={int(ev.sum())} | "
          f"median_time={np.median(ti[ev==1]):.0f}d (pos) / "
          f"{np.median(ti[ev==0]):.0f}d (neg)")

# ── Load image features (single parquet, same as 010_lgbm_maxpool.py) ────────
print("\nLoading image features...")
img_df = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_df['year']     = img_df['year'].astype(str).str.strip()
img_df['album_id'] = img_df['album_id'].astype(str).str.strip()

# Detect available mean/max/frac columns from the actual file
MEAN_COLS = [c for c in img_df.columns if c.endswith('_mean') and c.startswith('X')]
MAX_COLS  = [c for c in img_df.columns if c.endswith('_max')  and c.startswith('X')]
FRAC_COLS = [c for c in img_df.columns if c.startswith('frac_') and 'blast' not in c]
N_TYPES   = len(FRAC_COLS)   # update from hardcoded 11 to actual count
print(f"  {len(img_df)} samples | mean cols: {len(MEAN_COLS)} | "
      f"max cols: {len(MAX_COLS)} | frac cols: {N_TYPES}")

# ── Build per-split arrays ────────────────────────────────────────────────────
def build_arrays(clin_df, split_name):
    """Return (mean_arr, max_arr, frac_arr, has_img) aligned to clin_df rows.
    All features come from the single image_features.parquet."""
    N = len(clin_df)
    n_mean = len(MEAN_COLS); n_max = len(MAX_COLS); n_frac = len(FRAC_COLS)
    mean_arr = np.zeros((N, n_mean), dtype=np.float32)
    max_arr  = np.zeros((N, n_max),  dtype=np.float32)
    frac_arr = np.zeros((N, n_frac), dtype=np.float32)
    has_img  = np.zeros(N, dtype=bool)

    img_idx      = {(str(r['year']).strip(), str(r['album_id']).strip()): i
                    for i, r in img_df.iterrows()}
    img_mean_arr = img_df[MEAN_COLS].fillna(0.0).values.astype(np.float32)
    img_max_arr  = img_df[MAX_COLS].fillna(0.0).values.astype(np.float32)
    img_frac_arr = img_df[FRAC_COLS].fillna(0.0).values.astype(np.float32)

    for row_i, (_, row) in enumerate(clin_df.iterrows()):
        key = (str(row['year']).strip(), str(row['album_id']).strip())
        if key in img_idx:
            j = img_idx[key]
            mean_arr[row_i] = img_mean_arr[j]
            max_arr[row_i]  = img_max_arr[j]
            frac_arr[row_i] = img_frac_arr[j]
            has_img[row_i]  = True

    print(f"  {split_name}: {N} samples | {has_img.sum()} with image features")
    return mean_arr, max_arr, frac_arr, has_img

train_mean, train_max, train_frac, train_hasimg = build_arrays(train_df, 'train')
val_mean,   val_max,   val_frac,   val_hasimg   = build_arrays(val_df,   'val')
test_mean,  test_max,  test_frac,  test_hasimg  = build_arrays(test_df,  'test')

# ── Clinical feature scaling ──────────────────────────────────────────────────
clin_scaler = StandardScaler()

def get_clin(df, fit=False):
    c = df[CLINICAL_COLS].fillna(df[CLINICAL_COLS].median()).values.astype(np.float32)
    return clin_scaler.fit_transform(c) if fit else clin_scaler.transform(c)

train_clin = get_clin(train_df, fit=True).astype(np.float32)
val_clin   = get_clin(val_df).astype(np.float32)
test_clin  = get_clin(test_df).astype(np.float32)

# ── Image feature scaling (fit on training has_img samples) ──────────────────
mean_scaler = StandardScaler()
max_scaler  = StandardScaler()
frac_scaler = StandardScaler()

tr_img_mask = train_hasimg
mean_scaler.fit(train_mean[tr_img_mask])
max_scaler.fit(train_max[tr_img_mask])
frac_scaler.fit(train_frac[tr_img_mask])

def scale_img(mean_arr, max_arr, frac_arr, has_img):
    m = mean_arr.copy(); x = max_arr.copy(); f = frac_arr.copy()
    if has_img.any():
        m[has_img] = mean_scaler.transform(m[has_img])
        x[has_img] = max_scaler.transform(x[has_img])
        f[has_img] = frac_scaler.transform(f[has_img])
    return m.astype(np.float32), x.astype(np.float32), f.astype(np.float32)

train_mean, train_max, train_frac = scale_img(train_mean, train_max, train_frac, train_hasimg)
val_mean,   val_max,   val_frac   = scale_img(val_mean,   val_max,   val_frac,   val_hasimg)
test_mean,  test_max,  test_frac  = scale_img(test_mean,  test_max,  test_frac,  test_hasimg)

# Binary labels for AUROC monitoring
train_labels = train_events
val_labels   = val_df['event'].values.astype(np.float32)
test_labels  = test_df['event'].values.astype(np.float32)

# ── Model ─────────────────────────────────────────────────────────────────────
class MaxPoolCox(nn.Module):
    """
    MaxPool MIL with Cox log-hazard output.

    Takes per-sample mean pooled (384-D) and max pooled (384-D) image embeddings,
    cell-type fraction vector (11-D), and clinical features (18-D).

    Output: scalar log-hazard (no sigmoid).
    """
    def __init__(self, img_dim=IMG_DIM, frac_dim=FRAC_DIM,
                 clin_dim_out=CLIN_DIM, n_clin=N_CLIN,
                 n_frac=N_TYPES, dropout=DROPOUT):
        super().__init__()

        # Image encoders
        self.mean_enc = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, img_dim), nn.LayerNorm(img_dim), nn.GELU(),
        )
        self.max_enc = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, img_dim), nn.LayerNorm(img_dim), nn.GELU(),
        )
        # Learnable blending weight
        self.branch_alpha = nn.Parameter(torch.tensor(0.5))

        # Cell-type fraction encoder
        self.frac_enc = nn.Sequential(
            nn.Linear(n_frac, 32), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(32, frac_dim), nn.GELU(),
        )

        # Clinical encoder
        self.clin_enc = nn.Sequential(
            nn.Linear(n_clin, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, clin_dim_out), nn.LayerNorm(clin_dim_out), nn.GELU(),
        )
        # De-confounding: project clinical embedding to image space
        self.deconf = nn.Linear(clin_dim_out, img_dim, bias=False)

        # Hazard head: img_dim + frac_dim + clin_dim_out → 1
        total = img_dim + frac_dim + clin_dim_out
        self.hazard_head = nn.Sequential(
            nn.Linear(total, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

        # Clinical-only fallback (no sigmoid — log-hazard)
        self.clin_hazard = nn.Sequential(
            nn.Linear(clin_dim_out + frac_dim, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, img_mean, img_max, fracs, clin, has_img):
        """
        img_mean : (B, 384)
        img_max  : (B, 384)
        fracs    : (B, N_TYPES)
        clin     : (B, N_CLIN)
        has_img  : (B,)  bool
        Returns  : (B,)  log-hazard
        """
        ce = self.clin_enc(clin)          # (B, clin_dim)
        fe = self.frac_enc(fracs)         # (B, frac_dim)

        # Image encoding with learnable blend
        alpha = torch.sigmoid(self.branch_alpha)
        ie = alpha * self.max_enc(img_max) + (1.0 - alpha) * self.mean_enc(img_mean)  # (B, img_dim)

        # Clinical de-confounding of image embedding
        cd = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        ie = ie - (ie * cd).sum(-1, keepdim=True) * cd

        # Full hazard (image-based)
        log_h_full = self.hazard_head(torch.cat([ie, fe, ce], dim=-1)).squeeze(-1)

        # Clinical-only hazard fallback
        log_h_clin = self.clin_hazard(torch.cat([ce, fe], dim=-1)).squeeze(-1)

        # Mix by has_img flag
        return has_img.float() * log_h_full + (1.0 - has_img.float()) * log_h_clin


# ── Loss functions ────────────────────────────────────────────────────────────
def cox_partial_loss(log_hazards, durations, events):
    """
    Negative Cox partial log-likelihood (Breslow approximation).
    Identical implementation to 007_abmil_cox.py.
    """
    order      = torch.argsort(durations, descending=True)
    log_h      = log_hazards[order]
    ev         = events[order].float()
    n_events   = ev.sum().clamp(min=1)
    log_cumsum = torch.logcumsumexp(log_h, dim=0)
    log_lik    = (log_h - log_cumsum) * ev
    return -log_lik.sum() / n_events


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer(mean_arr, max_arr, frac_arr, clin_arr, has_arr, batch=512):
    model.eval()
    log_hazards = []
    N = len(clin_arr)
    for s in range(0, N, batch):
        e   = min(s + batch, N)
        bm  = torch.FloatTensor(mean_arr[s:e]).to(device)
        bx  = torch.FloatTensor(max_arr[s:e]).to(device)
        bf  = torch.FloatTensor(frac_arr[s:e]).to(device)
        bc  = torch.FloatTensor(clin_arr[s:e]).to(device)
        bhi = torch.BoolTensor(has_arr[s:e]).to(device)
        lh  = model(bm, bx, bf, bc, bhi)
        log_hazards.extend(lh.cpu().numpy())
        del bm, bx, bf, bc, bhi, lh
    return np.array(log_hazards)


# ── Concordance-index helper ──────────────────────────────────────────────────
def c_index(scores, times, events):
    try:
        return float(concordance_index(times, -scores, events))
    except Exception:
        return float('nan')


# ── Model + optimizer ─────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Training MaxPoolCox (Cox PL)")
print("=" * 65)

model    = MaxPoolCox().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")

n_train = len(train_labels)
n_pos   = int(train_events.sum())
n_neg   = n_train - n_pos
sample_w = np.where(train_events == 1, float(n_neg) / n_pos, 1.0)
sample_p = sample_w / sample_w.sum()

optimizer    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
total_steps  = N_EPOCHS * (n_train // BATCH + 1)
scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=LR / 20)

train_times_t  = torch.FloatTensor(train_times).to(device)
train_events_t = torch.FloatTensor(train_events).to(device)

best_val_cindex = -1.0; best_epoch = 0; no_improve = 0
history = []
print(f"  Train={n_train} | pos={n_pos} neg={n_neg}")
print(f"  Epochs={N_EPOCHS}, Patience={PATIENCE}, Batch={BATCH}\n")

for epoch in range(1, N_EPOCHS + 1):
    model.train()
    t0 = time.time()
    perm       = np.random.choice(n_train, n_train, replace=True, p=sample_p)
    total_loss = 0.0; n_steps = 0

    for s in range(0, len(perm), BATCH):
        idx = perm[s: s + BATCH]

        bm  = torch.FloatTensor(train_mean[idx]).to(device)
        bx  = torch.FloatTensor(train_max[idx]).to(device)
        bf  = torch.FloatTensor(train_frac[idx]).to(device)
        bc  = torch.FloatTensor(train_clin[idx]).to(device)
        bhi = torch.BoolTensor(train_hasimg[idx]).to(device)
        bd  = train_times_t[idx]
        be  = train_events_t[idx]

        optimizer.zero_grad()
        log_h = model(bm, bx, bf, bc, bhi)
        loss  = cox_partial_loss(log_h, bd, be)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step()

        total_loss += loss.item(); n_steps += 1
        del bm, bx, bf, bc, bhi, bd, be, log_h, loss
        if n_steps % 50 == 0: gc.collect()

    # Validation
    val_lh = infer(val_mean, val_max, val_frac, val_clin, val_hasimg)
    val_ci = c_index(val_lh, val_times, val_events)
    val_au = roc_auc_score(val_labels, val_lh)

    improved = val_ci > best_val_cindex
    if improved:
        best_val_cindex = val_ci; best_epoch = epoch; no_improve = 0
        torch.save(model.state_dict(), os.path.join(RESULTS, 'maxpool_cox_best.pt'))
    else:
        no_improve += 1

    ep_time = time.time() - t0
    history.append({'epoch': epoch, 'cox_loss': total_loss / max(n_steps, 1),
                    'val_cindex': val_ci, 'val_auroc': val_au})

    if epoch <= 5 or epoch % 5 == 0 or improved:
        flag = " ***" if improved else ""
        print(f"  Ep {epoch:3d}: Cox={total_loss/n_steps:.4f} | "
              f"Val C-idx={val_ci:.4f} AUROC={val_au:.4f} | {ep_time:.1f}s{flag}")

    if no_improve >= PATIENCE:
        print(f"  Early stopping at epoch {epoch} (no C-index improvement for {PATIENCE} epochs)")
        break

# ── Evaluation ────────────────────────────────────────────────────────────────
print(f"\nBest epoch: {best_epoch}, Val C-index={best_val_cindex:.4f}")
model.load_state_dict(torch.load(os.path.join(RESULTS, 'maxpool_cox_best.pt'), map_location=device))

val_lh  = infer(val_mean,  val_max,  val_frac,  val_clin,  val_hasimg)
test_lh = infer(test_mean, test_max, test_frac, test_clin, test_hasimg)

np.save(os.path.join(RESULTS, 'maxpool_cox_val_probs.npy'),  val_lh)
np.save(os.path.join(RESULTS, 'maxpool_cox_test_probs.npy'), test_lh)

# Normalise log-hazard to [0,1] for threshold search
val_probs_norm  = (val_lh  - val_lh.min()) / (val_lh.max()  - val_lh.min()  + 1e-9)
test_probs_norm = (test_lh - val_lh.min()) / (val_lh.max()  - val_lh.min()  + 1e-9)
thr_f10, _ = find_f10_threshold(val_labels, val_probs_norm)

val_ci_final  = c_index(val_lh,  val_times,  val_events)
test_ci_final = c_index(test_lh, test_times, test_events)

m_val  = eval_preds(val_labels,  val_probs_norm, thr_f10)
m_test = eval_preds(test_labels, test_probs_norm, thr_f10)

print(f"\nMaxPool-Cox (F10 thr={thr_f10:.3f}):")
print(f"  Val:  AUROC={m_val['auroc']:.4f}  C-index={val_ci_final:.4f}  "
      f"F10={m_val['f10']:.4f}  Recall={m_val['rec']:.4f}")
print(f"  Test: AUROC={m_test['auroc']:.4f}  C-index={test_ci_final:.4f}  "
      f"F10={m_test['f10']:.4f}  Recall={m_test['rec']:.4f}")

# ── Cox PH evaluation ─────────────────────────────────────────────────────────
print("\n── Cox PH evaluation (external Cox fitter on log-hazard scores) ──")
cx_val  = cox_eval(val_lh,  val_df,  BASE, 'val')
cx_test = cox_eval(test_lh, test_df, BASE, 'test')
print_cox('Val',  cx_val)
print_cox('Test', cx_test)

# ── Results CSV ───────────────────────────────────────────────────────────────
row = {
    'Model':          'MaxPool-Cox (Mean+Max)',
    'Val AUROC':      m_val['auroc'],   'Val C-index':  val_ci_final,
    'Val F10':        m_val['f10'],     'Val Recall':   m_val['rec'],
    'Val HR':         cx_val['hr'],
    'Test AUROC':     m_test['auroc'],  'Test C-index': test_ci_final,
    'Test F10':       m_test['f10'],    'Test Recall':  m_test['rec'],
    'Test Precision': m_test['prec'],
    'Test HR':        cx_test['hr'],
    'Test HR lo95':   cx_test['hr_lo95'],
    'Test HR hi95':   cx_test['hr_hi95'],
    'Test Cox p':     cx_test['p_value'],
    'Best epoch':     best_epoch,
}
res_df = pd.DataFrame([row])
res_df.to_csv(os.path.join(RESULTS, 'maxpool_cox_results.csv'), index=False)
print(f"\nSaved results to results/maxpool_cox_results.csv")

# ── Inference predictions CSV ─────────────────────────────────────────────────
for _split, _df, _probs, _labels in [
    ('validation', val_df,  val_probs_norm,  val_labels),
    ('test',       test_df, test_probs_norm, test_labels),
]:
    _out = _df[['album_id', 'year']].copy().reset_index(drop=True)
    _out['prob']       = _probs
    _out['pred']       = (_probs >= thr_f10).astype(int)
    _out['true_label'] = _labels.astype(int)
    _out['split']      = _split
    _out.to_csv(os.path.join(RESULTS, f'maxpool_cox_{_split}_predictions.csv'), index=False)
    print(f"Saved {_split} predictions CSV.")

# ── Time-stratified confusion matrices (test set) ────────────────────────────
_YEAR_CUTOFFS = [(1, 365), (2, 730), (3, 1095), (5, 1825)]
_DAYS_5Y = 5 * 365
_time_rows = []

def _draw_time_cm(scores, has_5y, yp, times, year, days, model_name, out_path):
    """Lenient-label confusion matrix with structurally fixed TP/FN.

    TP/FN come from pre-computed has_5y (event within 5y) and yp (scores >= thr),
    both fixed before the horizon loop so they are identical for every horizon.
    FP/TN use only patients followed past *days* with no 5y event.
    """
    times = np.asarray(times, dtype=float)
    # Fixed TP/FN (invariant across horizons)
    tp = int(( yp & has_5y).sum())
    fn = int((~yp & has_5y).sum())
    if tp + fn == 0:
        print(f"  [{year}y] no 5y positives — skipping"); return None
    # Horizon-eligible negatives
    neg_elig = ~has_5y & (times > days)
    fp = int(( yp & neg_elig).sum())
    tn = int((~yp & neg_elig).sum())
    if fp + tn == 0:
        print(f"  [{year}y] no eligible negatives — skipping"); return None
    # AUROC on horizon-eligible subset
    elig  = has_5y | neg_elig
    lbl_e = has_5y[elig].astype(int)
    sc_e  = scores[elig]
    try:
        auroc = float(roc_auc_score(lbl_e, sc_e))
    except Exception:
        auroc = float('nan')
    n_pos = tp + fn; n_neg = fp + tn
    vals   = np.array([[fn / max(n_pos, 1), tp / max(n_pos, 1)],
                       [tn / max(n_neg, 1), fp / max(n_neg, 1)]])
    counts = np.array([[fn, tp], [tn, fp]])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.imshow(vals, cmap='Blues', vmin=0.0, vmax=1.0, aspect='equal')
    for r in range(2):
        for c in range(2):
            v = vals[r, c]; cnt = counts[r, c]
            tc = 'white' if v > 0.5 else 'black'
            ax.text(c, r - 0.10, f'{v*100:.1f}%', ha='center', va='center',
                    fontsize=18, fontweight='bold', color=tc)
            ax.text(c, r + 0.20, f'N={cnt}', ha='center', va='center',
                    fontsize=12, color=tc, alpha=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Negative', 'Positive'], fontsize=12)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['Positive', 'Negative'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=13, labelpad=10)
    ax.set_ylabel('Class',     fontsize=13, labelpad=10)
    ax.set_title(f'{model_name} — ≤{year}y\nAUROC={auroc:.4f} | N={n_pos+n_neg} (pos={tp+fn})',
                 fontsize=12, pad=10)
    ax.grid(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight')

    plt.close()
    print(f"  [{year}y] AUROC={auroc:.4f} | TP={tp} FP={fp} FN={fn} TN={tn}")
    return dict(year=year, cutoff_days=days, auroc=auroc,
                tp=tp, fp=fp, fn=fn, tn=tn, n_eligible=n_pos+n_neg, n_pos=tp+fn)

print("\nTime-stratified confusion matrices (test set)...")
_has_5y_te = (test_labels == 1) & (test_times <= _DAYS_5Y)
_yp_te     = test_probs_norm >= thr_f10
print(f"  TP={int((_yp_te & _has_5y_te).sum())}  FN={int((~_yp_te & _has_5y_te).sum())}  (fixed across all horizons)")
for _yr, _days in _YEAR_CUTOFFS:
    _png = os.path.join(RESULTS, f'cm_maxpool_cox_{_yr}y.png')
    _row = _draw_time_cm(test_probs_norm, _has_5y_te, _yp_te, test_times,
                         _yr, _days, 'MaxPool-Cox', _png)
    if _row:
        _time_rows.append(_row)
if _time_rows:
    pd.DataFrame(_time_rows).to_csv(
        os.path.join(RESULTS, 'maxpool_cox_time_stratified.csv'), index=False)
    print("Saved time-stratified CSV.")

# ── Training curves and evaluation plot ───────────────────────────────────────
from sklearn.metrics import roc_curve
hist_df = pd.DataFrame(history)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('04b: MaxPool-Cox (Cox PL, Mean+Max Pool)', fontsize=13, fontweight='bold')

ax = axes[0, 0]
ax.plot(hist_df['epoch'], hist_df['cox_loss'], 'b-', lw=2, label='Cox PL')
ax.set_title('Cox Loss'); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(hist_df['epoch'], hist_df['val_cindex'], 'g-', lw=2, label='Val C-index')
ax.plot(hist_df['epoch'], hist_df['val_auroc'],  'r--', lw=2, label='Val AUROC')
ax.axvline(best_epoch, color='gray', ls='--', alpha=0.7, label=f'Best ep {best_epoch}')
ax.set_title('Val Metrics (C-index + AUROC)'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 2]
ax.bar(['Val C-idx', 'Test C-idx', 'Val AUROC', 'Test AUROC'],
       [val_ci_final, test_ci_final, m_val['auroc'], m_test['auroc']],
       color=['#2196F3', '#F44336', '#4CAF50', '#FF9800'], alpha=0.8)
ax.set_ylim(0, 1.15); ax.set_title('Cox vs Classification'); ax.grid(alpha=0.3, axis='y')

ax = axes[1, 0]
fpr, tpr, _ = roc_curve(test_labels, test_probs_norm)
ax.plot(fpr, tpr, 'steelblue', lw=2, label=f"MaxPool-Cox AUROC={m_test['auroc']:.4f}")
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
ax.set_title('Test ROC'); ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 1]
names = ['AUROC', 'F10', 'Recall', 'Precision']
vals  = [m_test['auroc'], m_test['f10'], m_test['rec'], m_test['prec']]
bars  = ax.bar(range(len(names)), vals,
               color=['steelblue', 'darkorange', 'green', 'purple'], alpha=0.8)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
            f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
ax.set_ylim(0, 1.15); ax.set_title('Test Metrics'); ax.grid(alpha=0.3, axis='y')

ax = axes[1, 2]
ax.bar(['TP', 'FP', 'FN', 'TN'],
       [m_test['tp'], m_test['fp'], m_test['fn'], m_test['tn']],
       color=['green', 'red', 'orange', 'steelblue'], alpha=0.8)
ax.set_title(f"Test Confusion (thr={thr_f10:.3f})"); ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'maxpool_cox_evaluation.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(RESULTS, 'maxpool_cox_evaluation.svg'), bbox_inches='tight')

plt.close()
print(f"Saved: results/maxpool_cox_evaluation.png")
print("04b MaxPool-Cox DONE")
