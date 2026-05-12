# ---------------------------------------------------------------------------
# 08. Feature-importance plots for the deep MIL models: MaxPool MIL
#     (gradient x input), ABMIL (gradient + attention), and Transformer MIL
#     (gradient + CLS attention).
#
# Inputs:  results/{maxpool.pt, abmil_best.pt, transformer_mil_best.pt},
#          data/image_features.parquet, data/reservoir_test.npz,
#          train/val/test clinical CSVs
# Outputs: results/feature_importance_{maxpool,abmil,transformer}.png
# ---------------------------------------------------------------------------

import os, gc, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

BETA2     = 10
MIN_TP_FP = 0.1
SEED      = 42
np.random.seed(SEED); torch.manual_seed(SEED)

CLINICAL_COLS = ['age','gender','hb','hct','wbc','plt','mch','mchc',
                 'mcv','rdw','ba','eo','lym','metamyelo','mo','myelo','ne','band']
CLIN_LABELS   = ['Age','Sex','Hb','Hct','WBC','Plt','MCH','MCHC',
                 'MCV','RDW','Baso','Eosino','Lympho','Metamyelo','Mono','Myelo',
                 'Neutro','Band']
CELL_TYPES    = ['BAND_NEUTROPHIL','BASOPHIL','EOSINOPHIL','ERYTHROBLAST',
                 'GIANT_PLATELET','LYMPHOCYTE','METAMYELOCYTE','MONOCYTE',
                 'MYELOCYTE','PLATELET_AGGREGATION','SEGMENTED_NEUTROPHIL']
CT_LABELS     = ['Band Neut','Baso','Eosino','Erythrobl','Giant Plt',
                 'Lympho','Metamyelo','Mono','Myelo','Plt Aggr','Seg Neut']
N_TYPES    = len(CELL_TYPES)   # 11
PAD_TYPE   = N_TYPES           # 11
MAXCELLS   = 32
CELL_DIM   = 384

FRAC_COLS = ['frac_band_neutrophil','frac_basophil','frac_eosinophil','frac_erythroblast',
             'frac_giant_platelet','frac_lymphocyte','frac_metamyelocyte','frac_monocyte',
             'frac_myelocyte','frac_platelet_aggregation','frac_segmented_neutrophil']
FRAC_LABELS = ['Frac: ' + l for l in CT_LABELS]

# ── Colour helper ──────────────────────────────────────────────────────────
CMAP_POS = '#D62728'   # red  — increases risk
CMAP_NEG = '#1F77B4'   # blue — decreases risk

def direction_color(direction_vec):
    """Return list of hex colours given signed direction values."""
    return [CMAP_POS if d >= 0 else CMAP_NEG for d in direction_vec]

def bar_figure(title, labels, heights, directions, figsize=(11,5),
               ylabel='Mean importance', max_bars=35, annotation=None):
    """
    Create a horizontal barplot.
      labels     – feature names
      heights    – non-negative importance values
      directions – signed values (positive = red, negative = blue)
    """
    # Sort by importance, keep top max_bars
    order = np.argsort(heights)[::-1][:max_bars]
    h = heights[order]
    l = [labels[i] for i in order]
    c = direction_color(directions[order])

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor('#F8F8F8')
    ax.set_facecolor('#F8F8F8')

    bars = ax.barh(np.arange(len(h))[::-1], h, color=c, edgecolor='white',
                   linewidth=0.5, height=0.75)
    ax.set_yticks(np.arange(len(h))[::-1])
    ax.set_yticklabels(l, fontsize=8.5)
    ax.set_xlabel(ylabel, fontsize=10, fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10, color='#1A237E')
    ax.grid(axis='x', alpha=0.3, linewidth=0.7)
    ax.spines[['top','right']].set_visible(False)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=CMAP_POS, label='↑ increases risk'),
                       Patch(facecolor=CMAP_NEG, label='↓ decreases risk')]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8.5,
              framealpha=0.8, edgecolor='#CCCCCC')

    if annotation:
        ax.text(0.99, 0.01, annotation, transform=ax.transAxes,
                fontsize=7.5, ha='right', va='bottom', color='#555555',
                style='italic')

    plt.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════════════
# 1. Data loading (shared by all MIL feature-importance sections below)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("1. Data loading")
print("="*60)

def load_clin_df(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year':str,'album_id':str})
    for c in CLINICAL_COLS:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    return df

train_df = load_clin_df('training_set_clinical.csv')
val_df   = load_clin_df('validation_set_clinical.csv')
test_df  = load_clin_df('test_set_clinical.csv')
y_te = test_df['event'].values.astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════
# 2. MaxPool MIL — Gradient attribution (clinical + cell fractions)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("2. MaxPool MIL — Gradient attribution (clinical + cell fractions)")
print("="*60)

# Correct MaxPoolMILNet architecture (matches saved weights)
class MaxPoolMILNet(nn.Module):
    def __init__(self, n_clin=18, n_frac=11, img_dim=128, clin_dim=64, dropout=0.3):
        super().__init__()
        self.feat_attn = nn.Sequential(nn.Linear(3,64), nn.GELU(),
                                       nn.Linear(64,1), nn.Sigmoid())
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

_ckpt_mp = torch.load(os.path.join(RESULTS, 'maxpool.pt'),
                      map_location='cpu', weights_only=False)
state_mp = _ckpt_mp['state_dict'] if isinstance(_ckpt_mp, dict) and 'state_dict' in _ckpt_mp else _ckpt_mp

# Detect n_frac from saved weights
_frac_w = [k for k in state_mp if k.startswith('frac_enc.0.weight')]
n_frac_saved = state_mp[_frac_w[0]].shape[1] if _frac_w else 11
mp_model = MaxPoolMILNet(n_frac=n_frac_saved)
mp_model.load_state_dict(state_mp); mp_model.eval()
print(f"MaxPool loaded: {sum(p.numel() for p in mp_model.parameters())} params  (n_frac={n_frac_saved})")

# ── Build MaxPool test inputs ───────────────────────────────────────────────
img_nb2 = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb2['year']     = img_nb2['year'].astype(str).str.strip()
img_nb2['album_id'] = img_nb2['album_id'].astype(str).str.strip()

X_COLS_384 = [f'X{i}' for i in range(384)]
mean_cols  = [f'{c}_mean' for c in X_COLS_384 if f'{c}_mean' in img_nb2.columns]
max_cols   = [f'{c}_max'  for c in X_COLS_384 if f'{c}_max'  in img_nb2.columns]
frac_cols  = sorted([c for c in img_nb2.columns if c.startswith('frac_') and 'blast' not in c])
print(f"  mean_cols: {len(mean_cols)}  max_cols: {len(max_cols)}  frac_cols: {len(frac_cols)}")

tr_merged = train_df.merge(img_nb2, on=['year','album_id'], how='left')
te_merged = test_df.merge(img_nb2,  on=['year','album_id'], how='left')

# Normalization stats from training
clin_stats_mp = {c: (float(tr_merged[c].mean()), max(float(tr_merged[c].std()), 1e-6))
                 for c in CLINICAL_COLS if c in tr_merged.columns}
img_stats_mp = dict(
    mean_mu  = tr_merged[mean_cols].mean().values.astype(np.float32) if mean_cols else np.zeros(384, np.float32),
    mean_std = np.maximum(tr_merged[mean_cols].std().values.astype(np.float32), 1e-6) if mean_cols else np.ones(384, np.float32),
    max_mu   = tr_merged[max_cols].mean().values.astype(np.float32)  if max_cols  else np.zeros(384, np.float32),
    max_std  = np.maximum(tr_merged[max_cols].std().values.astype(np.float32), 1e-6)  if max_cols  else np.ones(384, np.float32),
)

def build_mp_inputs(merged):
    N = len(merged)
    clin_arr = np.zeros((N, len(CLINICAL_COLS)), np.float32)
    for i, c in enumerate(CLINICAL_COLS):
        if c in merged.columns:
            vals = merged[c].values.astype(float)
            mu, sig = clin_stats_mp.get(c, (0.0, 1.0))
            clin_arr[:, i] = np.where(np.isnan(vals), 0.0, (vals - mu) / sig)
    has_img_arr = ~merged[mean_cols[0]].isna().values if mean_cols else np.zeros(N, bool)
    if mean_cols:
        mean_arr = ((merged[mean_cols].fillna(0.0).values.astype(np.float32) - img_stats_mp['mean_mu']) / img_stats_mp['mean_std'])
        max_arr  = ((merged[max_cols].fillna(0.0).values.astype(np.float32)  - img_stats_mp['max_mu'])  / img_stats_mp['max_std'])
    else:
        mean_arr = np.zeros((N, 384), np.float32)
        max_arr  = np.zeros((N, 384), np.float32)
    mean_arr[~has_img_arr] = 0.0;  max_arr[~has_img_arr] = 0.0
    frac_arr = (merged[frac_cols].fillna(0.0).values.astype(np.float32) if frac_cols
                else np.zeros((N, 1), np.float32))
    frac_arr[~has_img_arr] = 0.0
    return clin_arr, mean_arr, max_arr, frac_arr, has_img_arr

te_clin_mp, te_mean_mp, te_max_mp, te_frac_mp, te_has_mp = build_mp_inputs(te_merged)
print(f"Test patients with images: {te_has_mp.sum()}")

# ── Gradient × input attribution ───────────────────────────────────────────
CLIN_DIM = len(CLINICAL_COLS)
mp_model.eval()
# magnitude accumulators (grad × input) — used for bar height
grad_clin_mp     = np.zeros(CLIN_DIM,       dtype=np.float64)
grad_frac_mp     = np.zeros(len(frac_cols),  dtype=np.float64)
# direction accumulators (mean gradient sign tells us: ↑ feature → ↑ risk?)
grad_dir_clin_mp = np.zeros(CLIN_DIM,       dtype=np.float64)
grad_dir_frac_mp = np.zeros(len(frac_cols),  dtype=np.float64)
n_mp = int(te_has_mp.sum())

# use only patients with images; has_img=True for all → full model path
te_clin_img = te_clin_mp[te_has_mp]
te_mean_img = te_mean_mp[te_has_mp]
te_max_img  = te_max_mp[te_has_mp]
te_frac_img = te_frac_mp[te_has_mp]

bs = 64
for s in range(0, n_mp, bs):
    cl = torch.tensor(te_clin_img[s:s+bs], requires_grad=True)
    mn = torch.tensor(te_mean_img[s:s+bs])
    mx = torch.tensor(te_max_img[s:s+bs])
    fr = torch.tensor(te_frac_img[s:s+bs], requires_grad=True)
    hs = torch.ones(len(cl), dtype=torch.bool)
    logit = mp_model(cl, mn, mx, fr, hs).sum()
    logit.backward()
    g_cl = cl.grad.detach().numpy()
    g_fr = fr.grad.detach().numpy()
    grad_clin_mp     += (g_cl * te_clin_img[s:s+bs]).sum(0)   # grad × input  (magnitude)
    grad_frac_mp     += (g_fr * te_frac_img[s:s+bs]).sum(0)
    grad_dir_clin_mp += g_cl.sum(0)                            # raw grad       (direction)
    grad_dir_frac_mp += g_fr.sum(0)

grad_clin_mp     /= n_mp
grad_frac_mp     /= n_mp
grad_dir_clin_mp /= n_mp
grad_dir_frac_mp /= n_mp

# Match frac_cols → CT_LABELS by checking CELL_TYPES substrings
def frac_to_label(col):
    ct = col.replace('frac_', '').upper()
    for i, t in enumerate(CELL_TYPES):
        if t == ct: return CT_LABELS[i]
    return col
frac_labels_ordered = [frac_to_label(c) for c in frac_cols]

# ── MaxPool 2-panel plot ─────────────────────────────────────────────────
from matplotlib.patches import Patch as MPatch
fig_mp, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig_mp.patch.set_facecolor('#F8F8F8')
fig_mp.suptitle('MaxPool MIL — Feature Importance (Gradient × Input)',
                fontsize=13, fontweight='bold', color='#1A237E', y=1.01)

abs_clin = np.abs(grad_clin_mp)
order1   = np.argsort(abs_clin)[::-1]
ax1.set_facecolor('#F8F8F8')
ax1.barh(np.arange(CLIN_DIM)[::-1], abs_clin[order1],
         color=direction_color(grad_dir_clin_mp[order1]),   # direction from mean gradient
         edgecolor='white', linewidth=0.5, height=0.75)
ax1.set_yticks(np.arange(CLIN_DIM)[::-1])
ax1.set_yticklabels([CLIN_LABELS[i] for i in order1], fontsize=9)
ax1.set_xlabel('Mean |grad × input|', fontsize=9, fontweight='bold')
ax1.set_title('Clinical features', fontsize=10)
ax1.grid(axis='x', alpha=0.3); ax1.spines[['top','right']].set_visible(False)

abs_frac = np.abs(grad_frac_mp)
order2   = np.argsort(abs_frac)[::-1]
ax2.set_facecolor('#F8F8F8')
ax2.barh(np.arange(len(frac_cols))[::-1], abs_frac[order2],
         color=direction_color(grad_dir_frac_mp[order2]),   # direction from mean gradient
         edgecolor='white', linewidth=0.5, height=0.75)
ax2.set_yticks(np.arange(len(frac_cols))[::-1])
ax2.set_yticklabels([frac_labels_ordered[i] for i in order2], fontsize=9)
ax2.set_xlabel('Mean |grad × input|', fontsize=9, fontweight='bold')
ax2.set_title('Cell-type fractions', fontsize=10)
ax2.grid(axis='x', alpha=0.3); ax2.spines[['top','right']].set_visible(False)

leg = [MPatch(facecolor=CMAP_POS, label='↑ risk'), MPatch(facecolor=CMAP_NEG, label='↓ risk')]
for ax in (ax1, ax2):
    ax.legend(handles=leg, loc='lower right', fontsize=8, framealpha=0.8)

plt.tight_layout()
fig_mp.savefig(os.path.join(RESULTS, 'feature_importance_maxpool.png'), dpi=600, bbox_inches='tight')
plt.close(); print("Saved: feature_importance_maxpool.png")

del mp_model, img_nb2, tr_merged
gc.collect()

# ══════════════════════════════════════════════════════════════════════════
# 3.  ABMIL — Clinical gradient attribution + cell-type attention
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("3. Gated ABMIL — Gradient attribution + cell-type attention")
print("="*60)

# Correct BatchedABMIL architecture (matches saved weights)
class BatchedABMIL(nn.Module):
    def __init__(self, cell_dim=CELL_DIM, n_types=N_TYPES, type_dim=16,
                 clin_dim=len(CLINICAL_COLS), hidden=128, attn_dim=64,
                 clin_out=64, dropout=0.3):
        super().__init__()
        self.type_emb = nn.Embedding(n_types+1, type_dim, padding_idx=n_types)
        inp = cell_dim + type_dim
        self.cell_enc = nn.Sequential(
            nn.Linear(inp, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.attn_V   = nn.Linear(hidden, attn_dim)
        self.attn_U   = nn.Linear(hidden, attn_dim)
        self.attn_w   = nn.Linear(attn_dim, 1, bias=False)
        self.clin_enc = nn.Sequential(
            nn.Linear(clin_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, clin_out), nn.GELU())
        self.deconf   = nn.Linear(clin_out, hidden, bias=False)
        self.head     = nn.Sequential(
            nn.Linear(hidden+clin_out, 128), nn.LayerNorm(128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 1))
        self.clin_head = nn.Sequential(
            nn.Linear(clin_out, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, cells, types, clin, has_img):
        B, K, D = cells.shape
        te  = self.type_emb(types)
        x   = torch.cat([cells, te], dim=-1)
        h   = self.cell_enc(x.reshape(B*K, -1)).reshape(B, K, -1)
        V   = torch.tanh(self.attn_V(h)); U = torch.sigmoid(self.attn_U(h))
        A   = torch.softmax(self.attn_w(V*U), dim=1)          # (B, K, 1)
        bag = (A * h).sum(dim=1)                               # (B, hidden)
        ce  = self.clin_enc(clin)
        cd  = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        bag = bag - (bag*cd).sum(-1, keepdim=True) * cd
        logits_f = self.head(torch.cat([bag, ce], dim=-1)).squeeze(-1)
        logits_c = self.clin_head(ce).squeeze(-1)
        logits   = has_img.float() * logits_f + (1-has_img.float()) * logits_c
        return logits, A.squeeze(-1)                           # (B,), (B, K)

_ckpt_ab = torch.load(os.path.join(RESULTS, 'abmil_best.pt'),
                      map_location='cpu', weights_only=False)
state_ab = _ckpt_ab['state_dict'] if isinstance(_ckpt_ab, dict) and 'state_dict' in _ckpt_ab else _ckpt_ab
ab_model = BatchedABMIL(); ab_model.load_state_dict(state_ab); ab_model.eval()
print(f"ABMIL loaded: {sum(p.numel() for p in ab_model.parameters())} params")

# ── Clinical normalisation (shared for ABMIL and Transformer) ──────────────
clin_tr_raw = train_df[CLINICAL_COLS].values.astype(np.float32)
clin_te_raw = test_df[CLINICAL_COLS].values.astype(np.float32)
clin_med    = np.nanmedian(clin_tr_raw, axis=0)
for X in (clin_tr_raw, clin_te_raw):
    for j in range(X.shape[1]):
        X[np.isnan(X[:, j]), j] = clin_med[j]
clin_mu   = clin_tr_raw.mean(0); clin_sd = clin_tr_raw.std(0) + 1e-8
clin_te_norm = (clin_te_raw - clin_mu) / clin_sd

# ── Load reservoir test data ───────────────────────────────────────────────
def load_res(split):
    d = np.load(os.path.join(DATA, f'reservoir_{split}.npz'), allow_pickle=True)
    return d['keys'], d['cells'], d['types'].astype(np.int64)

te_keys, te_cells_raw, te_types = load_res('test')

def key_to_idx(keys_arr, clin_df):
    k2p = {k: i for i, k in enumerate(keys_arr)}
    return np.array([k2p.get(f"{r.year}|{r.album_id}", -1) for _, r in clin_df.iterrows()])

te_idx    = key_to_idx(te_keys, test_df)
valid_te  = te_idx >= 0
te_c_raw  = te_cells_raw[te_idx[valid_te]].astype(np.float32)   # (N, K, 384)
te_t_arr  = te_types[te_idx[valid_te]]                           # (N, K)
clin_te_v = clin_te_norm[valid_te]                               # (N, 18)
y_te_valid = y_te[valid_te]
print(f"Test samples with reservoir cells: {len(te_c_raw)}")

# ── ABMIL: gradient × input for clinical ─────────────────────────────────
grad_accum_ab  = np.zeros(CLIN_DIM, dtype=np.float64)  # |grad × input| magnitude
grad_dir_ab    = np.zeros(CLIN_DIM, dtype=np.float64)  # raw grad direction
n_grad = min(len(te_c_raw), 500)
perm   = np.random.permutation(len(te_c_raw))[:n_grad]

for idx in perm:
    c_t  = torch.from_numpy(te_c_raw[idx:idx+1])
    t_t  = torch.from_numpy(te_t_arr[idx:idx+1])
    cl   = torch.tensor(clin_te_v[idx:idx+1], requires_grad=True)
    hi   = torch.ones(1, dtype=torch.bool)
    logit, _ = ab_model(c_t, t_t, cl, hi)
    logit.backward()
    g = cl.grad.detach().numpy()[0]
    grad_accum_ab += g * clin_te_v[idx]   # grad × input (magnitude)
    grad_dir_ab   += g                    # raw gradient (direction)

grad_clin_ab = grad_accum_ab / n_grad    # height: mean |grad × input|
grad_dir_ab  = grad_dir_ab  / n_grad    # colour: mean gradient sign

# ── Cell-type attention ────────────────────────────────────────────────────
ct_attn_pos  = np.zeros(N_TYPES, dtype=np.float64)   # mean attention in positives
ct_attn_neg  = np.zeros(N_TYPES, dtype=np.float64)   # mean attention in negatives
ct_count_pos = np.zeros(N_TYPES, dtype=np.int64)
ct_count_neg = np.zeros(N_TYPES, dtype=np.int64)
bs = 64

with torch.no_grad():
    for s in range(0, len(te_c_raw), bs):
        c_b  = torch.from_numpy(te_c_raw[s:s+bs])
        t_b  = torch.from_numpy(te_t_arr[s:s+bs])
        cl_b = torch.tensor(clin_te_v[s:s+bs])
        hi_b = torch.ones(len(c_b), dtype=torch.bool)
        _, attn = ab_model(c_b, t_b, cl_b, hi_b)   # (B, K)
        attn_np  = attn.cpu().numpy()
        types_np = te_t_arr[s:s+bs]
        labels_np = y_te_valid[s:s+bs]
        for bi in range(len(attn_np)):
            for k in range(MAXCELLS):
                ti = int(types_np[bi, k])
                if ti >= N_TYPES: continue
                aw = float(attn_np[bi, k])
                if labels_np[bi] == 1:
                    ct_attn_pos[ti] += aw; ct_count_pos[ti] += 1
                else:
                    ct_attn_neg[ti] += aw; ct_count_neg[ti] += 1

mean_attn_pos = np.where(ct_count_pos>0, ct_attn_pos/ct_count_pos, 0)
mean_attn_neg = np.where(ct_count_neg>0, ct_attn_neg/ct_count_neg, 0)
ct_attn_importance = (mean_attn_pos + mean_attn_neg) / 2   # average attention
ct_attn_direction  = mean_attn_pos - mean_attn_neg          # more in cases = +

# ── Combined plot for ABMIL ────────────────────────────────────────────────
fig_ab, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig_ab.patch.set_facecolor('#F8F8F8')
fig_ab.suptitle('Gated ABMIL — Feature Importance', fontsize=13,
                fontweight='bold', color='#1A237E', y=1.01)

# — Clinical panel —
clin_abs = np.abs(grad_clin_ab)
order1 = np.argsort(clin_abs)[::-1]
h1 = clin_abs[order1]; lab1 = [CLIN_LABELS[i] for i in order1]
c1 = direction_color(grad_dir_ab[order1])   # colour from mean gradient direction
for ax in (ax1,): ax.set_facecolor('#F8F8F8')
ax1.barh(np.arange(len(h1))[::-1], h1, color=c1, edgecolor='white',
         linewidth=0.5, height=0.75)
ax1.set_yticks(np.arange(len(h1))[::-1]); ax1.set_yticklabels(lab1, fontsize=9)
ax1.set_xlabel('Mean |grad × input|', fontsize=9, fontweight='bold')
ax1.set_title('Clinical features (gradient attribution)', fontsize=10)
ax1.grid(axis='x', alpha=0.3); ax1.spines[['top','right']].set_visible(False)

# — Cell-type attention panel —
order2 = np.argsort(ct_attn_importance)[::-1]
h2 = ct_attn_importance[order2]; lab2 = [CT_LABELS[i] for i in order2]
c2 = direction_color(ct_attn_direction[order2])
ax2.set_facecolor('#F8F8F8')
ax2.barh(np.arange(len(h2))[::-1], h2, color=c2, edgecolor='white',
         linewidth=0.5, height=0.75)
ax2.set_yticks(np.arange(len(h2))[::-1]); ax2.set_yticklabels(lab2, fontsize=9)
ax2.set_xlabel('Mean attention weight', fontsize=9, fontweight='bold')
ax2.set_title('Cell types (attention weight)\n'
              'red = higher attention in cases', fontsize=10)
ax2.grid(axis='x', alpha=0.3); ax2.spines[['top','right']].set_visible(False)

from matplotlib.patches import Patch
for ax in (ax1, ax2):
    ax.legend(handles=[Patch(facecolor=CMAP_POS, label='↑ risk'),
                        Patch(facecolor=CMAP_NEG, label='↓ risk')],
              loc='lower right', fontsize=8, framealpha=0.8)

plt.tight_layout()
fig_ab.savefig(os.path.join(RESULTS, 'feature_importance_abmil.png'),
               dpi=600, bbox_inches='tight')
plt.close(); print("Saved: feature_importance_abmil.png")

del ab_model
gc.collect()

# ══════════════════════════════════════════════════════════════════════════
# 4.  Transformer MIL — Clinical gradient + CLS attention per cell type
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("4. Transformer MIL — Gradient attribution + CLS attention")
print("="*60)

# Correct TransformerMIL architecture (matches saved weights)
class TransformerMIL(nn.Module):
    def __init__(self, cell_dim=CELL_DIM, n_types=N_TYPES, type_dim=32,
                 hidden=256, n_heads=4, n_layers=2, ffn_mul=2,
                 clin_dim=len(CLINICAL_COLS), clin_out=64, dropout=0.3):
        super().__init__()
        self.type_emb   = nn.Embedding(n_types+1, type_dim, padding_idx=n_types)
        self.input_proj = nn.Sequential(
            nn.Linear(cell_dim+type_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout))
        self.cls_token  = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden*ffn_mul,
            dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                                  enable_nested_tensor=False)
        self.clin_enc   = nn.Sequential(
            nn.Linear(clin_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, clin_out), nn.GELU())
        self.deconf     = nn.Linear(clin_out, hidden, bias=False)
        self.head       = nn.Sequential(
            nn.Linear(hidden+clin_out, 256), nn.LayerNorm(256),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 1))
        self.clin_head  = nn.Sequential(
            nn.Linear(clin_out, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, cells, types, clin, has_img):
        B, K, D = cells.shape
        te  = self.type_emb(types)
        x   = self.input_proj(torch.cat([cells, te], dim=-1))
        cls = self.cls_token.expand(B, -1, -1)
        h   = self.transformer(torch.cat([cls, x], dim=1))
        bag = h[:, 0, :]
        ce  = self.clin_enc(clin)
        cd  = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        bag = bag - (bag*cd).sum(-1, keepdim=True) * cd
        logits_f = self.head(torch.cat([bag, ce], dim=-1)).squeeze(-1)
        logits_c = self.clin_head(ce).squeeze(-1)
        return has_img.float() * logits_f + (1-has_img.float()) * logits_c

_ckpt_tr = torch.load(os.path.join(RESULTS, 'transformer_mil_best.pt'),
                      map_location='cpu', weights_only=False)
state_tr = _ckpt_tr['state_dict'] if isinstance(_ckpt_tr, dict) and 'state_dict' in _ckpt_tr else _ckpt_tr
tr_model = TransformerMIL()
tr_model.load_state_dict(state_tr, strict=False); tr_model.eval()
print(f"Transformer loaded: {sum(p.numel() for p in tr_model.parameters())} params")

# ── Clinical gradient attribution ─────────────────────────────────────────
grad_accum_tr = np.zeros(CLIN_DIM, dtype=np.float64)  # height: grad × input
grad_dir_tr   = np.zeros(CLIN_DIM, dtype=np.float64)  # colour: mean gradient
for idx in perm:
    c_t  = torch.from_numpy(te_c_raw[idx:idx+1])
    t_t  = torch.from_numpy(te_t_arr[idx:idx+1])
    cl   = torch.tensor(clin_te_v[idx:idx+1], requires_grad=True)
    hi   = torch.ones(1, dtype=torch.bool)
    logit = tr_model(c_t, t_t, cl, hi)
    logit.backward()
    g = cl.grad.detach().numpy()[0]
    grad_accum_tr += g * clin_te_v[idx]   # magnitude
    grad_dir_tr   += g                    # direction

grad_clin_tr = grad_accum_tr / n_grad
grad_dir_tr  = grad_dir_tr  / n_grad

# ── CLS attention per cell type (last transformer layer) ─────────────────
ct_cls_pos  = np.zeros(N_TYPES, dtype=np.float64)
ct_cls_neg  = np.zeros(N_TYPES, dtype=np.float64)
ct_cnt_pos2 = np.zeros(N_TYPES, dtype=np.int64)
ct_cnt_neg2 = np.zeros(N_TYPES, dtype=np.int64)

with torch.no_grad():
    for s in range(0, min(len(te_c_raw), 300), 32):
        c_b  = torch.from_numpy(te_c_raw[s:s+32])
        t_b  = torch.from_numpy(te_t_arr[s:s+32])
        cl_b = torch.tensor(clin_te_v[s:s+32])
        B    = c_b.size(0)

        # Build input sequence
        te_b = tr_model.type_emb(t_b)
        x    = tr_model.input_proj(torch.cat([c_b, te_b], dim=-1))
        cls  = tr_model.cls_token.expand(B, -1, -1)
        x_in = torch.cat([cls, x], dim=1)   # (B, K+1, H)

        # Run transformer then extract CLS attention from last layer
        x_out = tr_model.transformer(x_in)

        # Get last-layer attention on the input to that layer
        last = tr_model.transformer.layers[-1]
        x_norm = last.norm1(x_in)
        _, attn_w = last.self_attn(x_norm, x_norm, x_norm,
                                   need_weights=True, average_attn_weights=True)
        # attn_w: (B, K+1, K+1); row 0 = CLS → all positions
        cls_attn = attn_w[:, 0, 1:].cpu().numpy()   # (B, K)

        types_np  = te_t_arr[s:s+32]
        labels_np = y_te_valid[s:s+32]
        for bi in range(B):
            for k in range(MAXCELLS):
                ti = int(types_np[bi, k])
                if ti >= N_TYPES: continue
                aw = float(cls_attn[bi, k])
                if labels_np[bi] == 1:
                    ct_cls_pos[ti] += aw; ct_cnt_pos2[ti] += 1
                else:
                    ct_cls_neg[ti] += aw; ct_cnt_neg2[ti] += 1

mean_cls_pos = np.where(ct_cnt_pos2>0, ct_cls_pos/ct_cnt_pos2, 0)
mean_cls_neg = np.where(ct_cnt_neg2>0, ct_cls_neg/ct_cnt_neg2, 0)
tr_attn_imp  = (mean_cls_pos + mean_cls_neg) / 2
tr_attn_dir  = mean_cls_pos - mean_cls_neg

# ── Combined plot for Transformer ──────────────────────────────────────────
fig_tr, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig_tr.patch.set_facecolor('#F8F8F8')
fig_tr.suptitle('Transformer MIL — Feature Importance', fontsize=13,
                fontweight='bold', color='#1A237E', y=1.01)

clin_abs_tr = np.abs(grad_clin_tr)
order3 = np.argsort(clin_abs_tr)[::-1]
ax1.set_facecolor('#F8F8F8')
ax1.barh(np.arange(CLIN_DIM)[::-1], clin_abs_tr[order3],
         color=direction_color(grad_dir_tr[order3]),   # colour from mean gradient direction
         edgecolor='white', linewidth=0.5, height=0.75)
ax1.set_yticks(np.arange(CLIN_DIM)[::-1])
ax1.set_yticklabels([CLIN_LABELS[i] for i in order3], fontsize=9)
ax1.set_xlabel('Mean |grad × input|', fontsize=9, fontweight='bold')
ax1.set_title('Clinical features (gradient attribution)', fontsize=10)
ax1.grid(axis='x', alpha=0.3); ax1.spines[['top','right']].set_visible(False)

order4 = np.argsort(tr_attn_imp)[::-1]
ax2.set_facecolor('#F8F8F8')
ax2.barh(np.arange(N_TYPES)[::-1], tr_attn_imp[order4],
         color=direction_color(tr_attn_dir[order4]),
         edgecolor='white', linewidth=0.5, height=0.75)
ax2.set_yticks(np.arange(N_TYPES)[::-1])
ax2.set_yticklabels([CT_LABELS[i] for i in order4], fontsize=9)
ax2.set_xlabel('Mean CLS attention weight', fontsize=9, fontweight='bold')
ax2.set_title('Cell types (CLS token attention, last layer)\n'
              'red = higher in cases', fontsize=10)
ax2.grid(axis='x', alpha=0.3); ax2.spines[['top','right']].set_visible(False)

for ax in (ax1, ax2):
    ax.legend(handles=[Patch(facecolor=CMAP_POS, label='↑ risk'),
                        Patch(facecolor=CMAP_NEG, label='↓ risk')],
              loc='lower right', fontsize=8, framealpha=0.8)

plt.tight_layout()
fig_tr.savefig(os.path.join(RESULTS, 'feature_importance_transformer.png'),
               dpi=600, bbox_inches='tight')
plt.close(); print("Saved: feature_importance_transformer.png")

del tr_model, state_tr
gc.collect()
