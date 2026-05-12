# ---------------------------------------------------------------------------
# 04a. MaxPool MIL baseline with F10 (beta^2 = 10) threshold tuning.
#      Uses mean/max embeddings with a small clinical branch and a
#      mean/max-attention pooling head.
#
# Inputs:  data/image_features.parquet, data/celltype_agg.parquet (optional),
#          train/val/test clinical CSVs
# Outputs: results/maxpool_{val,test}_probs.npy, results/maxpool.pt,
#          results/MIL_maxpool_f10_results.csv, results/maxpool_evaluation.png
# ---------------------------------------------------------------------------

import os, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

BASE    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results');  os.makedirs(RESULTS, exist_ok=True)
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Constants ────────────────────────────────────────────────────────────────
BETA2 = 10          # F10: F_beta where beta^2=10  (NOT beta=10 squared!)
MIN_TP_FP = 0.1     # TP/FP > 0.1  (precision floor ~9.1%)
X_COLS    = [f'X{i}' for i in range(384)]

CLINICAL_COLS = [
    'age','gender','hb','hct','wbc','plt','mch','mchc',
    'mcv','rdw','ba','eo','lym','metamyelo','mo','myelo','ne','band'
]
CELL_TYPES = [
    'BAND_NEUTROPHIL','BASOPHIL','EOSINOPHIL','ERYTHROBLAST',
    'GIANT_PLATELET','LYMPHOCYTE','METAMYELOCYTE','MONOCYTE',
    'MYELOCYTE','PLATELET_AGGREGATION','SEGMENTED_NEUTROPHIL',
]

print("=" * 60)
print("MaxPool MIL  (F10 β²=10)")
print(f"  TP/FP constraint: >{MIN_TP_FP}  |  Device: {DEVICE}")
print("=" * 60)

# ── F10 utilities ────────────────────────────────────────────────────────────
def f10(tp, fp, fn):
    """F10 score: F_beta with beta^2=10."""
    d = (1 + BETA2) * tp + BETA2 * fn + fp
    return (1 + BETA2) * tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=500):
    """Threshold maximising F10 subject to TP/FP > MIN_TP_FP."""
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, n):
        yp = (y_score >= t)
        tp = int((yp  & (y_true == 1)).sum())
        fp = int((yp  & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0:
            continue
        if fp > 0 and tp < MIN_TP_FP * fp:
            continue
        v = f10(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, t
    return best_t, best_f

def find_f1_threshold(y_true, y_score, n=500):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, n):
        yp = (y_score >= t)
        tp = int((yp  & (y_true == 1)).sum())
        fp = int((yp  & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0 or tp + fn == 0:
            continue
        prec = tp / (tp + fp); rec = tp / (tp + fn)
        v = 2 * prec * rec / (prec + rec + 1e-8)
        if v > best_f:
            best_f, best_t = v, t
    return best_t, best_f

def metrics(y_true, y_score, thr):
    yp   = (y_score >= thr).astype(int)
    tp   = int(((yp==1)&(y_true==1)).sum())
    fp   = int(((yp==1)&(y_true==0)).sum())
    fn   = int(((yp==0)&(y_true==1)).sum())
    tn   = int(((yp==0)&(y_true==0)).sum())
    prec = tp/(tp+fp) if tp+fp>0 else 0
    rec  = tp/(tp+fn) if tp+fn>0 else 0
    return dict(
        auroc=float(roc_auc_score(y_true, y_score)),
        f10=f10(tp,fp,fn), f1=2*prec*rec/(prec+rec+1e-8),
        prec=prec, rec=rec, tp=tp, fp=fp, fn=fn, tn=tn, thr=thr)

# ── Data loading ─────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year':str,'album_id':str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    return df

print("\nLoading clinical data...")
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')
for df, n in [(train_df,'Train'),(val_df,'Val'),(test_df,'Test')]:
    print(f"  {n}: {len(df)} | pos={int(df['event'].sum())} ({100*df['event'].mean():.1f}%)")

print("\nLoading image features...")
img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()

# Build label arrays used for threshold tuning / metric reporting below
y_va = val_df['event'].values.astype(np.float32)
y_te = test_df['event'].values.astype(np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
# Max-Pool MIL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("Max-Pool MIL")
print("="*55)

EPOCHS    = 70
BATCH_SIZE= 256
LR        = 1e-3
PATIENCE  = 5


class MaxPoolMILDataset(Dataset):
    def __init__(self, clin_df, img_df, clin_stats=None, img_stats=None):
        df = clin_df.merge(img_df, on=['year','album_id'], how='left')
        if 'gender' not in df.columns and 'gender' in clin_df.columns:
            pass
        df['gender'] = pd.to_numeric(df.get('gender', 0), errors='coerce').fillna(0)

        mean_cols = [f'{c}_mean' for c in X_COLS if f'{c}_mean' in img_df.columns]
        max_cols  = [f'{c}_max'  for c in X_COLS if f'{c}_max'  in img_df.columns]
        frac_cols = [c for c in img_df.columns if c.startswith('frac_') and 'blast' not in c]

        if clin_stats is None:
            self.clin_stats = {c: (float(df[c].mean()), max(float(df[c].std()), 1e-6))
                               for c in CLINICAL_COLS if c in df.columns}
        else:
            self.clin_stats = clin_stats

        if img_stats is None:
            self.img_stats = {
                'mean_mu':  df[mean_cols].mean().values.astype(np.float32) if mean_cols else np.zeros(384, np.float32),
                'mean_std': np.maximum(df[mean_cols].std().values.astype(np.float32), 1e-6) if mean_cols else np.ones(384, np.float32),
                'max_mu':   df[max_cols].mean().values.astype(np.float32) if max_cols else np.zeros(384, np.float32),
                'max_std':  np.maximum(df[max_cols].std().values.astype(np.float32), 1e-6) if max_cols else np.ones(384, np.float32),
            }
        else:
            self.img_stats = img_stats

        self.has_img = (~df[mean_cols[0]].isna()).values if mean_cols else np.zeros(len(df), bool)

        # Clinical
        clin_arr = np.zeros((len(df), len(CLINICAL_COLS)), dtype=np.float32)
        for i, c in enumerate(CLINICAL_COLS):
            if c in df.columns:
                vals = df[c].values.astype(float)
                mu, sig = self.clin_stats.get(c, (0.0, 1.0))
                clin_arr[:, i] = np.where(np.isnan(vals), 0.0, (vals - mu) / sig)
        self.clin = clin_arr

        def safe_norm(arr, mu, std):
            a = arr.fillna(0.0).values.astype(np.float32)
            return (a - mu) / std

        if mean_cols:
            self.img_mean = safe_norm(df[mean_cols], self.img_stats['mean_mu'], self.img_stats['mean_std'])
        else:
            self.img_mean = np.zeros((len(df), 384), dtype=np.float32)
        if max_cols:
            self.img_max = safe_norm(df[max_cols], self.img_stats['max_mu'], self.img_stats['max_std'])
        else:
            self.img_max = np.zeros((len(df), 384), dtype=np.float32)
        self.img_mean[~self.has_img] = 0.0
        self.img_max[~self.has_img]  = 0.0

        self.frac_cols = frac_cols
        if frac_cols:
            self.fracs = df[frac_cols].fillna(0.0).values.astype(np.float32)
            self.fracs[~self.has_img] = 0.0
        else:
            self.fracs = np.zeros((len(df), 1), dtype=np.float32)

        self.labels = df['event'].values.astype(np.float32) if 'event' in df.columns else np.zeros(len(df), np.float32)

    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {'clin': torch.FloatTensor(self.clin[i]),
                'mean': torch.FloatTensor(self.img_mean[i]),
                'max':  torch.FloatTensor(self.img_max[i]),
                'frac': torch.FloatTensor(self.fracs[i]),
                'has':  torch.BoolTensor([self.has_img[i]]).squeeze(),
                'y':    torch.FloatTensor([self.labels[i]]).squeeze()}


class MaxPoolMILNet(nn.Module):
    def __init__(self, n_clin=18, n_frac=11, img_dim=128, clin_dim=64, dropout=0.3):
        super().__init__()
        self.feat_attn = nn.Sequential(nn.Linear(3,64), nn.GELU(), nn.Linear(64,1), nn.Sigmoid())
        self.max_enc = nn.Sequential(
            nn.Linear(384,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256,img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.mean_enc = nn.Sequential(
            nn.Linear(384,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256,img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.branch_a = nn.Parameter(torch.FloatTensor([0.5]))
        self.frac_enc = nn.Sequential(nn.Linear(max(n_frac,1),32), nn.GELU(),
                                      nn.Dropout(dropout/2), nn.Linear(32,16), nn.GELU())
        self.clin_enc = nn.Sequential(
            nn.Linear(n_clin,64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64,clin_dim), nn.LayerNorm(clin_dim), nn.GELU())
        self.deconf   = nn.Linear(clin_dim, img_dim, bias=False)
        total         = img_dim + 16 + clin_dim
        self.head     = nn.Sequential(
            nn.Linear(total,128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128,64), nn.GELU(), nn.Dropout(dropout/2), nn.Linear(64,1))
        self.clin_head = nn.Sequential(
            nn.Linear(clin_dim+16,64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64,1))

    def forward(self, clin, img_mean, img_max, fracs, has):
        ce   = self.clin_enc(clin)
        fe   = self.frac_enc(fracs)
        diff = img_max - img_mean
        aw   = self.feat_attn(torch.stack([img_mean, img_max, diff], dim=-1)).squeeze(-1)
        alpha = torch.sigmoid(self.branch_a)
        ie   = alpha * self.max_enc(img_max) + (1-alpha) * self.mean_enc(img_mean)
        cd   = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        ie   = ie - (ie*cd).sum(-1,keepdim=True) * cd
        logits_f = self.head(torch.cat([ie, fe, ce], dim=-1)).squeeze(-1)
        logits_c = self.clin_head(torch.cat([ce, fe], dim=-1)).squeeze(-1)
        return has.float() * logits_f + (1-has.float()) * logits_c


def fbeta_focal(logits, labels, gamma=2.0):
    probs  = torch.sigmoid(logits); labels = labels.float()
    n_pos  = labels.sum().clamp(min=1)
    n_neg  = (1-labels).sum().clamp(min=1)
    pos_w  = (BETA2 * n_neg / n_pos).clamp(1, 100)
    pt     = probs * labels + (1-probs)*(1-labels)
    bce    = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_w, reduction='none')
    return ((1-pt)**gamma * bce).mean()


print("Building datasets...")
train_ds = MaxPoolMILDataset(train_df, img_nb)
val_ds   = MaxPoolMILDataset(val_df, img_nb, train_ds.clin_stats, train_ds.img_stats)
test_ds  = MaxPoolMILDataset(test_df, img_nb, train_ds.clin_stats, train_ds.img_stats)
n_frac   = len(train_ds.frac_cols) if train_ds.frac_cols else 1

print(f"  Train: {train_ds.has_img.sum()}/{len(train_ds)} with images | frac={n_frac}")
print(f"  Val:   {val_ds.has_img.sum()}/{len(val_ds)}")
print(f"  Test:  {test_ds.has_img.sum()}/{len(test_ds)}")

weights = np.where(train_ds.labels==1,
                   1.0/max((train_ds.labels==1).sum(),1),
                   1.0/max((train_ds.labels==0).sum(),1))
sampler    = WeightedRandomSampler(weights, len(weights), replacement=True)
tr_loader  = DataLoader(train_ds, BATCH_SIZE, sampler=sampler, num_workers=0)
va_loader  = DataLoader(val_ds,   512, shuffle=False, num_workers=0)
te_loader  = DataLoader(test_ds,  512, shuffle=False, num_workers=0)

model = MaxPoolMILNet(n_clin=len(CLINICAL_COLS), n_frac=n_frac).to(DEVICE)
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(
    opt, max_lr=LR, steps_per_epoch=len(tr_loader), epochs=EPOCHS, pct_start=0.1)

@torch.no_grad()
def infer_mp(loader):
    model.eval()
    ys, ps = [], []
    for b in loader:
        logits = model(b['clin'].to(DEVICE), b['mean'].to(DEVICE), b['max'].to(DEVICE),
                       b['frac'].to(DEVICE), b['has'].to(DEVICE))
        ys.extend(b['y'].numpy()); ps.extend(torch.sigmoid(logits).cpu().numpy())
    return np.array(ys), np.array(ps)

print(f"\n  Training MaxPoolMIL (epochs={EPOCHS}, patience={PATIENCE})...")
best_f10, best_state, no_imp = -1, None, 0
history = []

for ep in range(1, EPOCHS+1):
    model.train(); t0 = time.time()
    for b in tr_loader:
        opt.zero_grad()
        logits = model(b['clin'].to(DEVICE), b['mean'].to(DEVICE), b['max'].to(DEVICE),
                       b['frac'].to(DEVICE), b['has'].to(DEVICE))
        fbeta_focal(logits, b['y'].to(DEVICE)).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

    vy, vp = infer_mp(va_loader)
    va = roc_auc_score(vy, vp)
    vt, vf = find_f10_threshold(vy, vp)
    history.append({'epoch': ep, 'val_auroc': va, 'val_f10': vf})

    if ep % 5 == 0 or ep <= 3:
        print(f"  Ep {ep:3d}: AUROC={va:.4f} | F10={vf:.4f} | {time.time()-t0:.1f}s")

    if vf > best_f10:
        best_f10 = vf; best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
        no_imp = 0; print(f"  *** Ep {ep}: New best F10={vf:.4f} ***")
    else:
        no_imp += 1
        if no_imp >= PATIENCE:
            print(f"  Early stopping at ep {ep}"); break

model.load_state_dict(best_state)
_, val_probs  = infer_mp(va_loader)
_, test_probs = infer_mp(te_loader)

thr_mp, _  = find_f10_threshold(y_va, val_probs)
thr_mp1, _ = find_f1_threshold(y_va, val_probs)
m_mp_val   = metrics(y_va, val_probs,  thr_mp)
m_mp_test  = metrics(y_te, test_probs, thr_mp)
m_mp_test1 = metrics(y_te, test_probs, thr_mp1)

print(f"\nMaxPool MIL (F10 thr={thr_mp:.3f}):")
print(f"  Val:  AUROC={m_mp_val['auroc']:.4f} | F10={m_mp_val['f10']:.4f} | "
      f"Recall={m_mp_val['rec']:.4f} | TP/FP={m_mp_val['tp']}/{m_mp_val['fp']}")
print(f"  Test: AUROC={m_mp_test['auroc']:.4f} | F10={m_mp_test['f10']:.4f} | "
      f"Recall={m_mp_test['rec']:.4f} | TP/FP={m_mp_test['tp']}/{m_mp_test['fp']}")
print(f"  Test (F1 thr): F1={m_mp_test1['f1']:.4f}")

np.save(os.path.join(RESULTS,'maxpool_val_probs.npy'),  val_probs)
np.save(os.path.join(RESULTS,'maxpool_test_probs.npy'), test_probs)
torch.save({'state_dict': {k:v.cpu() for k,v in model.state_dict().items()},
            'history': history, 'thr_f10': thr_mp, 'thr_f1': thr_mp1},
           os.path.join(RESULTS,'maxpool.pt'))

# ── Summary ──────────────────────────────────────────────────────────────────
rows = [
    {'Model':'MaxPool MIL (F10-thr)',
     'Val AUROC':m_mp_val['auroc'], 'Val F10':m_mp_val['f10'],
     'Val Recall':m_mp_val['rec'],
     'Test AUROC':m_mp_test['auroc'], 'Test F10':m_mp_test['f10'],
     'Test Recall':m_mp_test['rec'], 'Test Precision':m_mp_test['prec'],
     'Test F1':m_mp_test1['f1'],
     'Test TP':m_mp_test['tp'], 'Test FP':m_mp_test['fp'],
     'Test FN':m_mp_test['fn']},
]
res_df = pd.DataFrame(rows)
print("\n" + "="*75)
print("MaxPool MIL SUMMARY  (F10 β²=10, TP/FP>0.1)")
print("="*75)
print(res_df.to_string(index=False, float_format='{:.4f}'.format))
res_df.to_csv(os.path.join(RESULTS,'MIL_maxpool_f10_results.csv'), index=False)

# ── Plots ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('MaxPool MIL  (F10 β²=10)', fontsize=13, fontweight='bold')

# ROC curve (test)
ax = axes[0]
fpr, tpr, _ = roc_curve(y_te, test_probs)
ax.plot(fpr, tpr, lw=2, color='darkorange',
        label=f"MaxPool MIL (AUC={roc_auc_score(y_te,test_probs):.3f})")
ax.plot([0,1],[0,1],'k--',alpha=0.3); ax.set_title('ROC – Test')
ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.legend(); ax.grid(alpha=0.3)

# F10 vs threshold (validation)
ax = axes[1]
thrs = np.linspace(0.01, 0.99, 300)
f10s = []
for t in thrs:
    yp = (val_probs >= t)
    tp = int((yp & (y_va == 1)).sum())
    fp = int((yp & (y_va == 0)).sum())
    fn = int((~yp & (y_va == 1)).sum())
    f10s.append(f10(tp,fp,fn) if (fp==0 or tp/max(fp,1)>MIN_TP_FP) else 0)
ax.plot(thrs, f10s, lw=2, color='darkorange', label='MaxPool')
ax.set_title('F10 vs Threshold (Val, TP/FP>0.1)')
ax.set_xlabel('Threshold'); ax.legend(); ax.grid(alpha=0.3)

# Training trajectory
ax = axes[2]
ep_h = [h['epoch'] for h in history]
ax.plot(ep_h, [h['val_auroc'] for h in history], 'b-', lw=2, label='Val AUROC')
ax.plot(ep_h, [h['val_f10'] for h in history], 'r-', lw=2, label='Val F10')
ax.set_title('MaxPool MIL Training'); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(RESULTS,'maxpool_evaluation.png'), dpi=600, bbox_inches='tight')
plt.close()
print(f"\nSaved: results/maxpool_evaluation.png")
print("04a DONE")
