# ---------------------------------------------------------------------------
# 04b. MaxPool MIL ablations: clinical-only vs morphological-only models,
#      plus confusion matrices and feature-importance plots for each.
#
# Inputs:  data/image_features.parquet, train/val/test clinical CSVs
# Outputs: results/maxpool_{clin,morph}_only*.{pt,npy},
#          results/cm_maxpool_*_only.png,
#          results/feature_importance_{clin,morph}_only.{csv,png},
#          results/ablation_performance.csv
# ---------------------------------------------------------------------------

import os, gc, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
BETA2     = 10
MIN_TP_FP = 0.1
EPOCHS    = 70
PATIENCE  = 5
BATCH_SIZE= 256
LR        = 1e-3

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
CLIN_LABELS = [
    'Age', 'Gender (M)', 'Hemoglobin', 'Hematocrit', 'WBC', 'Platelets',
    'MCH', 'MCHC', 'MCV', 'RDW',
    'Basophils %', 'Eosinophils %', 'Lymphocytes %', 'Metamyelocytes %',
    'Monocytes %', 'Myelocytes %', 'Neutrophils %', 'Band cells %',
]
X_COLS = [f'X{i}' for i in range(384)]


# ── F10 utilities ─────────────────────────────────────────────────────────────
from sklearn.metrics import precision_recall_curve, auc as sk_auc

def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.005, 0.995, n):
        yp = y_score >= t
        tp = int(( yp & (y_true == 1)).sum())
        fp = int(( yp & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0:
            continue
        if fp > 0 and tp < MIN_TP_FP * fp:
            continue
        v = _f_beta(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, t
    return best_t

def compute_metrics(y_true, y_score, thr):
    yp  = (y_score >= thr).astype(int)
    tp  = int(((yp == 1) & (y_true == 1)).sum())
    fp  = int(((yp == 1) & (y_true == 0)).sum())
    fn  = int(((yp == 0) & (y_true == 1)).sum())
    tn  = int(((yp == 0) & (y_true == 0)).sum())
    prec   = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec    = tp / (tp + fn) if tp + fn > 0 else 0.0
    npv    = tn / (tn + fn) if tn + fn > 0 else 0.0
    ppv    = prec
    f1     = 2 * prec * rec / (prec + rec + 1e-9)
    f10    = _f_beta(tp, fp, fn)
    auroc  = float(roc_auc_score(y_true, y_score))
    pc, rc, _ = precision_recall_curve(y_true, y_score)
    prauc  = float(sk_auc(rc, pc))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                auroc=auroc, prauc=prauc,
                f1=f1, f10=f10,
                prec=prec, recall=rec,
                npv=npv, ppv=ppv)


# ── Model ─────────────────────────────────────────────────────────────────────
class MaxPoolMILNet(nn.Module):
    def __init__(self, n_clin=18, n_frac=10, img_dim=128, clin_dim=64, dropout=0.3):
        super().__init__()
        self.feat_attn = nn.Sequential(nn.Linear(3,64), nn.GELU(),
                                       nn.Linear(64,1), nn.Sigmoid())
        self.max_enc  = nn.Sequential(
            nn.Linear(384,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256,img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.mean_enc = nn.Sequential(
            nn.Linear(384,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256,img_dim), nn.LayerNorm(img_dim), nn.GELU())
        self.branch_a = nn.Parameter(torch.FloatTensor([0.5]))
        self.frac_enc = nn.Sequential(
            nn.Linear(max(n_frac,1),32), nn.GELU(),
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
            nn.Linear(clin_dim+16,64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64,1))

    def forward(self, clin, img_mean, img_max, fracs, has):
        ce   = self.clin_enc(clin)
        fe   = self.frac_enc(fracs)
        diff = img_max - img_mean
        _    = self.feat_attn(torch.stack([img_mean, img_max, diff], dim=-1)).squeeze(-1)
        alpha = torch.sigmoid(self.branch_a)
        ie   = alpha * self.max_enc(img_max) + (1-alpha) * self.mean_enc(img_mean)
        cd   = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        ie   = ie - (ie*cd).sum(-1, keepdim=True) * cd
        logits_f = self.head(torch.cat([ie, fe, ce], dim=-1)).squeeze(-1)
        logits_c = self.clin_head(torch.cat([ce, fe], dim=-1)).squeeze(-1)
        return has.float() * logits_f + (1-has.float()) * logits_c


def fbeta_focal(logits, labels, gamma=2.0):
    probs  = torch.sigmoid(logits); labels = labels.float()
    n_pos  = labels.sum().clamp(min=1)
    n_neg  = (1-labels).sum().clamp(min=1)
    pos_w  = (BETA2 * n_neg / n_pos).clamp(1, 100)
    pt     = probs * labels + (1-probs)*(1-labels)
    bce    = F.binary_cross_entropy_with_logits(logits, labels,
                                                pos_weight=pos_w, reduction='none')
    return ((1-pt)**gamma * bce).mean()


# ── Data loading ──────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year':str,'album_id':str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = (df['gender'].astype(str).str.upper()
                        .str.startswith('M').astype(float))
    return df

print('Loading data...')
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()

mean_cols = [f'{c}_mean' for c in X_COLS if f'{c}_mean' in img_nb.columns]
max_cols  = [f'{c}_max'  for c in X_COLS if f'{c}_max'  in img_nb.columns]
frac_cols = [c for c in img_nb.columns if c.startswith('frac_') and 'blast' not in c]
n_frac    = len(frac_cols)

# Normalization stats from training data
tr = train_df.merge(img_nb, on=['year','album_id'], how='left')
tr['gender'] = pd.to_numeric(tr.get('gender',0), errors='coerce').fillna(0)
clin_stats = {c: (float(tr[c].mean()), max(float(tr[c].std()), 1e-6))
              for c in CLINICAL_COLS if c in tr.columns}
img_stats = {
    'mean_mu':  tr[mean_cols].mean().values.astype(np.float32),
    'mean_std': np.maximum(tr[mean_cols].std().values.astype(np.float32), 1e-6),
    'max_mu':   tr[max_cols].mean().values.astype(np.float32),
    'max_std':  np.maximum(tr[max_cols].std().values.astype(np.float32), 1e-6),
}
del tr; gc.collect()
print(f'  Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)} | n_frac={n_frac}')



# ── Feature array builder ─────────────────────────────────────────────────────
def build_arrays(clin_df, ablation):
    """
    ablation='clin'  → zeros for img features, has_img=False for all
    ablation='morph' → zeros for clin features, real img features
    """
    df = clin_df.merge(img_nb, on=['year','album_id'], how='left')
    df['gender'] = pd.to_numeric(df.get('gender',0), errors='coerce').fillna(0)
    n = len(df)

    has_img_real = (~df[mean_cols[0]].isna()).values

    # Clinical
    clin_arr = np.zeros((n, len(CLINICAL_COLS)), dtype=np.float32)
    if ablation != 'morph':
        for i, c in enumerate(CLINICAL_COLS):
            if c in df.columns:
                vals = df[c].values.astype(float)
                mu, sig = clin_stats.get(c, (0.0, 1.0))
                clin_arr[:, i] = np.where(np.isnan(vals), 0.0, (vals-mu)/sig)
    # morph-only: clin_arr stays zeros

    # Image mean / max / fracs
    im = df[mean_cols].fillna(0.0).values.astype(np.float32)
    im = (im - img_stats['mean_mu']) / img_stats['mean_std']
    ix = df[max_cols].fillna(0.0).values.astype(np.float32)
    ix = (ix - img_stats['max_mu']) / img_stats['max_std']
    fr = df[frac_cols].fillna(0.0).values.astype(np.float32)

    if ablation == 'clin':
        # Zero out image features and force has_img=False
        im[:] = 0.0; ix[:] = 0.0; fr[:] = 0.0
        has_img = np.zeros(n, dtype=bool)
    else:
        # morph: keep img features, keep real has_img
        im[~has_img_real] = 0.0
        ix[~has_img_real] = 0.0
        fr[~has_img_real] = 0.0
        has_img = has_img_real

    labels = (df['event'].values.astype(np.float32)
              if 'event' in df.columns else np.zeros(n, np.float32))

    return (torch.FloatTensor(clin_arr),
            torch.FloatTensor(im),
            torch.FloatTensor(ix),
            torch.FloatTensor(fr),
            torch.BoolTensor(has_img),
            labels,
            df[['year','album_id']].reset_index(drop=True))


# ── Simple tensor dataset ─────────────────────────────────────────────────────
class TensorDS(torch.utils.data.Dataset):
    def __init__(self, clin, im, ix, fr, has, labels):
        self.clin = clin; self.im = im; self.ix = ix
        self.fr = fr; self.has = has; self.labels = labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return (self.clin[i], self.im[i], self.ix[i],
                self.fr[i], self.has[i], self.labels[i])


# ── Training loop ─────────────────────────────────────────────────────────────
def train_model(model, tr_loader, va_clin, va_im, va_ix, va_fr, va_has, va_labels,
                label):
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, steps_per_epoch=len(tr_loader),
        epochs=EPOCHS, pct_start=0.1)

    best_f10, best_state, no_imp = -1, None, 0
    history = []
    print(f'\nTraining {label} (epochs={EPOCHS}, patience={PATIENCE})...')

    for ep in range(1, EPOCHS+1):
        model.train(); t0 = time.time()
        for clin_b, im_b, ix_b, fr_b, has_b, y_b in tr_loader:
            opt.zero_grad()
            logits = model(clin_b, im_b, ix_b, fr_b, has_b)
            fbeta_focal(logits, y_b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

        with torch.no_grad():
            model.eval()
            vp = torch.sigmoid(model(va_clin, va_im, va_ix, va_fr, va_has)).numpy()

        va_auroc = float(roc_auc_score(va_labels, vp))
        _thr     = find_f10_threshold(va_labels, vp)
        _yp      = vp >= _thr
        _tp = int(( _yp & (va_labels == 1)).sum())
        _fp = int(( _yp & (va_labels == 0)).sum())
        _fn = int((~_yp & (va_labels == 1)).sum())
        vf       = _f_beta(_tp, _fp, _fn)
        history.append({'epoch': ep, 'val_auroc': va_auroc, 'val_f10': vf})

        if ep % 10 == 0 or ep <= 3:
            print(f'  Ep {ep:3d}: AUROC={va_auroc:.4f} | F10={vf:.4f} '
                  f'| {time.time()-t0:.1f}s')

        if vf > best_f10:
            best_f10  = vf
            best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
            no_imp = 0
            print(f'  *** Ep {ep}: New best F10={vf:.4f} ***')
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print(f'  Early stopping at ep {ep}'); break

    model.load_state_dict(best_state)
    return model, history


# ── Confusion matrix (same style as 08b) ──────────────────────────────────────
def draw_cm(name, tp, fp, fn, tn, out_path):
    n_pos = tp + fn
    n_neg = fp + tn

    # Proportions (row-normalised)
    vals   = np.array([
        [fn / max(n_pos, 1),  tp / max(n_pos, 1)],
        [tn / max(n_neg, 1),  fp / max(n_neg, 1)],
    ])
    counts = np.array([[fn, tp], [tn, fp]])

    # 1. REMOVED: fig.patch.set_facecolor('white') 
    # This lets Matplotlib use its default figure background.
    fig, ax = plt.subplots(figsize=(5, 4.6))

    # Using 'Blues' instead of 'blk_red_wht' is more "default" for CMs
    # If you want to keep your custom CMAP, just change 'Blues' back to CMAP
    im = ax.imshow(vals, cmap='Blues', vmin=0.0, vmax=1.0, aspect='equal')

    # Annotate cells
    for r in range(2):
        for c in range(2):
            v   = vals[r, c]
            cnt = counts[r, c]
            
            # 2. UPDATED: Dynamic text color based on cell darkness
            # Standard "default" behavior: black text on light cells, white on dark.
            tc = "white" if v > 0.5 else "black"
            
            ax.text(c, r - 0.10, f'{v * 100:.1f}%',
                    ha='center', va='center',
                    fontsize=18, fontweight='bold', color=tc)
            
            ax.text(c, r + 0.20, f'N={cnt}',
                    ha='center', va='center',
                    fontsize=12, color=tc, alpha=0.8)

    # Tick labels
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Negative', 'Positive'], fontsize=12)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Positive', 'Negative'], fontsize=12)
    
    # Axis titles
    ax.set_xlabel('Predicted', fontsize=13, labelpad=10)
    ax.set_ylabel('Class',     fontsize=13, labelpad=10)

    # 3. UPDATED: Title to default (No bold, default color)
    ax.set_title(name, fontsize=14, pad=14)

    # 4. REMOVED: The custom grid and spine hiding 
    # If you want a truly "default" look, we should show the spines.
    # To keep it clean but default, we'll just remove the grid lines.
    ax.grid(False)

    plt.tight_layout()
    
    # 5. REMOVED: facecolor='white' from savefig
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close()



# ── Feature importance helpers ────────────────────────────────────────────────
def importance_barh(values, labels, title, xlabel, out_path, direction_vals=None):
    """
    Horizontal bar chart sorted by |value|.
    direction_vals: array of same len — sign determines bar colour.
                    If None, uses values itself for colour.
    """
    if direction_vals is None:
        direction_vals = values
    order = np.argsort(np.abs(values))
    vals_ord  = values[order]
    dirs_ord  = direction_vals[order]
    labels_ord = [labels[i] for i in order]
    colors = ['#C62828' if d > 0 else '#1565C0' for d in dirs_ord]

    fig, ax = plt.subplots(figsize=(8, max(4, len(labels)*0.45)))
    ax.barh(range(len(order)), vals_ord, color=colors, edgecolor='white', linewidth=0.4)
    ax.axvline(0, color='#333333', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(order))); ax.set_yticklabels(labels_ord, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for spine in ['top','right']: ax.spines[spine].set_visible(False)
    ax.legend(handles=[Patch(color='#C62828', label='Increases risk'),
                       Patch(color='#1565C0', label='Decreases risk')],
              loc='lower right', fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'  Importance saved: {out_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# ① CLINICAL-ONLY MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('① Clinical-only MaxPool MIL')
print('='*60)

tr_clin, tr_im, tr_ix, tr_fr, tr_has, tr_y, _ = build_arrays(train_df, 'clin')
va_clin, va_im, va_ix, va_fr, va_has, va_y, _ = build_arrays(val_df,   'clin')
te_clin, te_im, te_ix, te_fr, te_has, te_y, te_meta = build_arrays(test_df, 'clin')

weights_c = np.where(tr_y==1, 1/max((tr_y==1).sum(),1), 1/max((tr_y==0).sum(),1))
sampler_c = WeightedRandomSampler(weights_c, len(weights_c), replacement=True)
tr_ds_c   = TensorDS(tr_clin, tr_im, tr_ix, tr_fr, tr_has, torch.FloatTensor(tr_y))
tr_loader_c = DataLoader(tr_ds_c, BATCH_SIZE, sampler=sampler_c, num_workers=0)

model_c = MaxPoolMILNet(n_clin=len(CLINICAL_COLS), n_frac=n_frac)
print(f'  Parameters: {sum(p.numel() for p in model_c.parameters()):,}')

model_c, hist_c = train_model(model_c, tr_loader_c,
                               va_clin, va_im, va_ix, va_fr, va_has, va_y,
                               'Clinical-only')

model_c.eval()
with torch.no_grad():
    vp_c  = torch.sigmoid(model_c(va_clin, va_im, va_ix, va_fr, va_has)).numpy()
    tp_c  = torch.sigmoid(model_c(te_clin, te_im, te_ix, te_fr, te_has)).numpy()

thr_c = find_f10_threshold(va_y, vp_c)
m_va_c   = compute_metrics(va_y, vp_c, thr_c)
m_te_c   = compute_metrics(te_y, tp_c, thr_c)

print(f'\nClinical-only (thr={thr_c:.4f}):')
print(f'  Val:  AUROC={m_va_c["auroc"]:.4f} F10={m_va_c["f10"]:.4f} '
      f'Recall={m_va_c["recall"]:.4f} Prec={m_va_c["prec"]:.4f}')
print(f'  Test: AUROC={m_te_c["auroc"]:.4f} F10={m_te_c["f10"]:.4f} '
      f'Recall={m_te_c["recall"]:.4f} Prec={m_te_c["prec"]:.4f}')

np.save(os.path.join(RESULTS,'maxpool_clin_only_val_probs.npy'),  vp_c)
np.save(os.path.join(RESULTS,'maxpool_clin_only_test_probs.npy'), tp_c)
torch.save({'state_dict': {k:v.cpu() for k,v in model_c.state_dict().items()},
            'history': hist_c, 'thr_f10': thr_c},
           os.path.join(RESULTS,'maxpool_clin_only.pt'))

# Confusion matrix
draw_cm('MaxPool MIL — Clinical only (test)',
        m_te_c['tp'], m_te_c['fp'], m_te_c['fn'], m_te_c['tn'],
        os.path.join(RESULTS, 'cm_maxpool_clin_only.png'))

# ── Clinical feature importance ───────────────────────────────────────────────
print('  Computing clinical feature importance...')
grad_accum_c   = np.zeros(len(CLINICAL_COLS), dtype=np.float64)  # direction
gxinput_accum_c = np.zeros(len(CLINICAL_COLS), dtype=np.float64) # height

n_te = te_clin.shape[0]
for i in range(n_te):
    clin_i = te_clin[i:i+1].requires_grad_(True)
    logit  = model_c(clin_i, te_im[i:i+1], te_ix[i:i+1],
                     te_fr[i:i+1], te_has[i:i+1])
    torch.sigmoid(logit).backward()
    g = clin_i.grad.detach().numpy()[0]
    grad_accum_c    += g
    gxinput_accum_c += np.abs(g * te_clin[i].numpy())

mean_grad_c    = grad_accum_c    / n_te   # direction
mean_gxinput_c = gxinput_accum_c / n_te   # height (magnitude)

# Save CSV
imp_c_df = pd.DataFrame({
    'feature':    CLINICAL_COLS,
    'label':      CLIN_LABELS,
    'mean_gradient': mean_grad_c,
    'mean_abs_gxinput': mean_gxinput_c,
    'direction': ['increases_risk' if g>0 else 'decreases_risk' for g in mean_grad_c],
}).sort_values('mean_abs_gxinput', ascending=False)
imp_c_df.to_csv(os.path.join(RESULTS,'feature_importance_clin_only.csv'), index=False)

importance_barh(
    values        = mean_gxinput_c,
    labels        = CLIN_LABELS,
    title         = 'Clinical-only MaxPool — Feature importance (test set)\n'
                    '(height = |grad × input|, colour = direction)',
    xlabel        = 'Mean |gradient × normalised input|',
    out_path      = os.path.join(RESULTS,'feature_importance_clin_only.png'),
    direction_vals= mean_grad_c,
)



# ═══════════════════════════════════════════════════════════════════════════════
# ② MORPHOLOGICAL-ONLY MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('② Morphological-only MaxPool MIL')
print('='*60)

tr_clin_m, tr_im_m, tr_ix_m, tr_fr_m, tr_has_m, tr_y_m, _ = build_arrays(train_df,'morph')
va_clin_m, va_im_m, va_ix_m, va_fr_m, va_has_m, va_y_m, _ = build_arrays(val_df,  'morph')
te_clin_m, te_im_m, te_ix_m, te_fr_m, te_has_m, te_y_m, _ = build_arrays(test_df, 'morph')

weights_m = np.where(tr_y_m==1, 1/max((tr_y_m==1).sum(),1),
                                 1/max((tr_y_m==0).sum(),1))
sampler_m  = WeightedRandomSampler(weights_m, len(weights_m), replacement=True)
tr_ds_m    = TensorDS(tr_clin_m, tr_im_m, tr_ix_m, tr_fr_m, tr_has_m,
                      torch.FloatTensor(tr_y_m))
tr_loader_m = DataLoader(tr_ds_m, BATCH_SIZE, sampler=sampler_m, num_workers=0)

model_m = MaxPoolMILNet(n_clin=len(CLINICAL_COLS), n_frac=n_frac)
print(f'  Parameters: {sum(p.numel() for p in model_m.parameters()):,}')

model_m, hist_m = train_model(model_m, tr_loader_m,
                               va_clin_m, va_im_m, va_ix_m, va_fr_m, va_has_m, va_y_m,
                               'Morphological-only')

model_m.eval()
with torch.no_grad():
    vp_m  = torch.sigmoid(model_m(va_clin_m, va_im_m, va_ix_m, va_fr_m, va_has_m)).numpy()
    tp_m  = torch.sigmoid(model_m(te_clin_m, te_im_m, te_ix_m, te_fr_m, te_has_m)).numpy()

thr_m = find_f10_threshold(va_y_m, vp_m)
m_va_m   = compute_metrics(va_y_m, vp_m, thr_m)
m_te_m   = compute_metrics(te_y_m, tp_m, thr_m)

print(f'\nMorphological-only (thr={thr_m:.4f}):')
print(f'  Val:  AUROC={m_va_m["auroc"]:.4f} F10={m_va_m["f10"]:.4f} '
      f'Recall={m_va_m["recall"]:.4f} Prec={m_va_m["prec"]:.4f}')
print(f'  Test: AUROC={m_te_m["auroc"]:.4f} F10={m_te_m["f10"]:.4f} '
      f'Recall={m_te_m["recall"]:.4f} Prec={m_te_m["prec"]:.4f}')

np.save(os.path.join(RESULTS,'maxpool_morph_only_val_probs.npy'),  vp_m)
np.save(os.path.join(RESULTS,'maxpool_morph_only_test_probs.npy'), tp_m)
torch.save({'state_dict': {k:v.cpu() for k,v in model_m.state_dict().items()},
            'history': hist_m, 'thr_f10': thr_m},
           os.path.join(RESULTS,'maxpool_morph_only.pt'))

# Confusion matrix
draw_cm('MaxPool MIL — Morphological only (test)',
        m_te_m['tp'], m_te_m['fp'], m_te_m['fn'], m_te_m['tn'],
        os.path.join(RESULTS, 'cm_maxpool_morph_only.png'))

# ── Morphological feature importance (frac gradients, prevalence-normalised) ──
print('  Computing morphological feature importance...')
frac_labels_m = [c.replace('frac_','').replace('_',' ').title() for c in frac_cols]
img_indices_m = np.where(te_has_m.numpy())[0]

frac_grad_accum_m = np.zeros(n_frac, dtype=np.float64)
frac_val_accum_m  = np.zeros(n_frac, dtype=np.float64)

for idx in img_indices_m:
    clin_i = te_clin_m[idx:idx+1]
    im_i   = te_im_m[idx:idx+1]
    ix_i   = te_ix_m[idx:idx+1]
    fr_i   = te_fr_m[idx:idx+1].requires_grad_(True)
    has_i  = te_has_m[idx:idx+1]
    logit  = model_m(clin_i, im_i, ix_i, fr_i, has_i)
    torch.sigmoid(logit).backward()
    frac_grad_accum_m += fr_i.grad.detach().numpy()[0]
    frac_val_accum_m  += fr_i.detach().numpy()[0]

n_img_m = len(img_indices_m)
mean_frac_grad_m = frac_grad_accum_m / max(n_img_m, 1)
mean_frac_val_m  = frac_val_accum_m  / max(n_img_m, 1)
norm_imp_m       = mean_frac_grad_m * mean_frac_val_m  # prevalence-weighted

# Two-panel: raw gradient vs normalised
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, metric, vals, xlabel, title_sfx, sort_vals in [
    (axes[0], mean_frac_grad_m, mean_frac_grad_m,
     '∂risk / ∂fraction  (raw)', 'Raw gradient', np.abs(mean_frac_grad_m)),
    (axes[1], norm_imp_m, norm_imp_m,
     'gradient × mean fraction  (prevalence-weighted)',
     'Normalised importance', np.abs(norm_imp_m)),
]:
    order = np.argsort(sort_vals)
    cols  = ['#C62828' if v > 0 else '#1565C0' for v in vals[order]]
    ax.barh(range(n_frac), metric[order], color=cols, edgecolor='white', linewidth=0.4)
    ax.axvline(0, color='#333333', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(n_frac))
    ax.set_yticklabels([frac_labels_m[i] for i in order], fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(f'{title_sfx}\n(red=increases risk, blue=decreases risk)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for s in ['top','right']: ax.spines[s].set_visible(False)

fig.legend(handles=[Patch(color='#C62828', label='Increases risk'),
                    Patch(color='#1565C0', label='Decreases risk')],
           loc='lower center', ncol=2, fontsize=10, bbox_to_anchor=(0.5,-0.04))
fig.suptitle('Morphological-only MaxPool — Cell-type importance (test set)',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS,'feature_importance_morph_only.png'),
            dpi=600, bbox_inches='tight', facecolor='white')
plt.close()
print(f'  Importance saved: feature_importance_morph_only.png')

# Save CSV
imp_m_df = pd.DataFrame({
    'cell_type': frac_labels_m, 'frac_col': frac_cols,
    'mean_frac': mean_frac_val_m,
    'mean_gradient': mean_frac_grad_m,
    'norm_importance': norm_imp_m,
    'direction': ['increases_risk' if v>0 else 'decreases_risk' for v in norm_imp_m],
}).sort_values('norm_importance', key=np.abs, ascending=False)
imp_m_df.to_csv(os.path.join(RESULTS,'feature_importance_morph_only.csv'), index=False)


# ── Summary comparison ────────────────────────────────────────────────────────
COL_ORDER = [
    'model', 'split',
    'tp', 'fp', 'tn', 'fn',
    'auroc', 'prauc',
    'f1', 'f10',
    'prec', 'recall',
    'npv', 'ppv',
]
print('\n' + '='*60)
print('SUMMARY')
print('='*60)
rows = []
for label, m_va, m_te in [
    ('Clinical-only',      m_va_c, m_te_c),
    ('Morphological-only', m_va_m, m_te_m),
]:
    for split, m in [('validation', m_va), ('test', m_te)]:
        rows.append({'model': label, 'split': split, **m})

df_sum = pd.DataFrame(rows)[COL_ORDER]
float_cols = ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']
df_sum[float_cols] = df_sum[float_cols].round(4)
print(df_sum.to_string(index=False))
df_sum.to_csv(os.path.join(RESULTS, 'ablation_performance.csv'), index=False)
print(f'\nSaved: ablation_performance.csv')
print('Done.')
