# ---------------------------------------------------------------------------
# 03. Cell-type-aware Transformer MIL. CLS-token bag aggregation with
#     focal F-beta (beta^2 = 10) loss and F10 threshold tuning.
#
# Inputs:  data/reservoir_{train,val,test}.npz, train/val/test clinical CSVs
# Outputs: results/transformer_mil_best.pt, results/transformer_mil.pt,
#          results/transformer_mil_{val,test}_probs.npy,
#          results/transformer_mil_results.csv,
#          results/transformer_mil_evaluation.png
# ---------------------------------------------------------------------------

import os, gc, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

BASE    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results');  os.makedirs(RESULTS, exist_ok=True)
device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Constants ────────────────────────────────────────────────────────────────
BETA2     = 10
MIN_TP_FP = 0.1
MAX_CELLS = 32
CELL_DIM  = 384
N_TYPES   = 11
PAD_TYPE  = N_TYPES

CELL_TYPES = [
    'BAND_NEUTROPHIL','BASOPHIL','EOSINOPHIL','ERYTHROBLAST',
    'GIANT_PLATELET','LYMPHOCYTE','METAMYELOCYTE','MONOCYTE',
    'MYELOCYTE','PLATELET_AGGREGATION','SEGMENTED_NEUTROPHIL',
]

CLINICAL_COLS = [
    'age','gender','hb','hct','wbc','plt','mch','mchc',
    'mcv','rdw','ba','eo','lym','metamyelo','mo','myelo','ne','band'
]

# Architecture
TYPE_DIM  = 32
HIDDEN    = 256
N_HEADS   = 4
N_LAYERS  = 2
FFN_MUL   = 2        # FFN = HIDDEN × FFN_MUL
CLIN_OUT  = 64
DROPOUT   = 0.3

# Training
N_EPOCHS  = 70
PATIENCE  = 5
LR        = 2e-4
BATCH_PAT = 48       # slightly smaller than ABMIL due to wider model
SEED      = 42

np.random.seed(SEED); torch.manual_seed(SEED)

print("=" * 60)
print("07c: CellType-Aware TransformerMIL")
print(f"  F10 β²={BETA2} | MAX_CELLS={MAX_CELLS} | hidden={HIDDEN}")
print(f"  {N_LAYERS}L × {N_HEADS}H Transformer | type_dim={TYPE_DIM}")
print(f"  TP/FP>{MIN_TP_FP} | Device={device}")
print("=" * 60)

# ── F10 utilities ────────────────────────────────────────────────────────────
def f10(tp, fp, fn):
    d = (1+BETA2)*tp + BETA2*fn + fp
    return (1+BETA2)*tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=500):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, n):
        yp = (y_score >= t)
        tp = int((yp  & (y_true==1)).sum())
        fp = int((yp  & (y_true==0)).sum())
        fn = int((~yp & (y_true==1)).sum())
        if tp+fp == 0: continue
        if fp > 0 and tp < MIN_TP_FP * fp: continue
        v = f10(tp, fp, fn)
        if v > best_f: best_f, best_t = v, t
    return best_t, best_f

def find_f1_threshold(y_true, y_score, n=500):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, n):
        yp = (y_score >= t)
        tp = int((yp  & (y_true==1)).sum()); fp = int((yp  & (y_true==0)).sum())
        fn = int((~yp & (y_true==1)).sum())
        if tp+fp==0 or tp+fn==0: continue
        prec = tp/(tp+fp); rec = tp/(tp+fn)
        v = 2*prec*rec/(prec+rec+1e-8)
        if v > best_f: best_f, best_t = v, t
    return best_t, best_f

def eval_preds(y_true, y_score, thr):
    yp   = (y_score >= thr).astype(int)
    tp   = int(((yp==1)&(y_true==1)).sum()); fp = int(((yp==1)&(y_true==0)).sum())
    fn   = int(((yp==0)&(y_true==1)).sum()); tn = int(((yp==0)&(y_true==0)).sum())
    prec = tp/(tp+fp) if tp+fp>0 else 0
    rec  = tp/(tp+fn) if tp+fn>0 else 0
    return dict(auroc=float(roc_auc_score(y_true,y_score)),
                f10=f10(tp,fp,fn), f1=2*prec*rec/(prec+rec+1e-8),
                prec=prec, rec=rec, tp=tp, fp=fp, fn=fn, tn=tn)

# ── Clinical data ─────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA,fname), dtype={'year':str,'album_id':str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    return df

print("\nLoading clinical data...")
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')
for df, n in [(train_df,'Train'),(val_df,'Val'),(test_df,'Test')]:
    print(f"  {n}: {len(df)} | pos={int(df['event'].sum())} ({100*df['event'].mean():.1f}%)")

# ── Load reservoir ─────────────────────────────────────────────────────────────
def load_reservoir(split, clin_df):
    path = os.path.join(DATA, f'reservoir_{split}.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Reservoir not found: {path}\nRun 01c_celltype_agg.py first.")
    data = np.load(path, allow_pickle=True)
    res_keys  = data['keys']
    res_cells = data['cells']   # (N_res, MAX_CELLS, 384) float16
    res_types = data['types']   # (N_res, MAX_CELLS) uint8
    key2idx   = {k: i for i, k in enumerate(res_keys)}

    keys_list = [f"{r['year']}|{r['album_id']}" for _, r in clin_df.iterrows()]
    N = len(keys_list)
    cells_arr = np.zeros((N, MAX_CELLS, CELL_DIM), dtype=np.float16)
    types_arr = np.full((N, MAX_CELLS), PAD_TYPE, dtype=np.uint8)
    has_img   = np.zeros(N, dtype=bool)
    for i, k in enumerate(keys_list):
        if k in key2idx:
            j = key2idx[k]
            cells_arr[i] = res_cells[j]
            types_arr[i] = res_types[j]
            has_img[i]   = True
    return cells_arr, types_arr, has_img

print("\nLoading reservoir (cells + cell types)...")
train_cells, train_types, train_hasimg = load_reservoir('train', train_df)
val_cells,   val_types,   val_hasimg   = load_reservoir('val',   val_df)
test_cells,  test_types,  test_hasimg  = load_reservoir('test',  test_df)

for nm, ca, hi in [('train',train_cells,train_hasimg),('val',val_cells,val_hasimg),
                   ('test',test_cells,test_hasimg)]:
    print(f"  {nm}: {ca.shape} | {hi.sum()} with images | {ca.nbytes/1e6:.0f} MB")

scaler = StandardScaler()
def get_clin(df, fit=False):
    c = df[CLINICAL_COLS].fillna(df[CLINICAL_COLS].median()).values.astype(np.float32)
    return scaler.fit_transform(c) if fit else scaler.transform(c)

train_clin   = get_clin(train_df, fit=True).astype(np.float32)
val_clin     = get_clin(val_df).astype(np.float32)
test_clin    = get_clin(test_df).astype(np.float32)
train_labels = train_df['event'].values.astype(np.float32)
val_labels   = val_df['event'].values.astype(np.float32)
test_labels  = test_df['event'].values.astype(np.float32)

# ── Transformer MIL ──────────────────────────────────────────────────────────
class TransformerMIL(nn.Module):
    """
    Cell-type-aware Transformer MIL.

    Input per patient:
        cells   (B, K, CELL_DIM)   — image embeddings (normalized float32)
        types   (B, K)             — cell-type integer IDs
        clin    (B, clin_dim)      — clinical features
        has_img (B,)               — flag: patient has cell images

    Processing:
        1. Embed cell types → (B, K, type_dim)
        2. Concatenate image + type → (B, K, CELL_DIM+type_dim)
        3. Project to hidden dim → (B, K, H)
        4. Prepend CLS token → (B, K+1, H)
        5. Transformer encoder (Pre-LN, batch_first)
        6. CLS output = bag representation
        7. Clinical encoder + deconfounding (same as ABMIL)
        8. Classification head
    """
    def __init__(self, cell_dim=CELL_DIM, n_types=N_TYPES, type_dim=TYPE_DIM,
                 hidden=HIDDEN, n_heads=N_HEADS, n_layers=N_LAYERS,
                 ffn_mul=FFN_MUL, clin_dim=len(CLINICAL_COLS),
                 clin_out=CLIN_OUT, dropout=DROPOUT):
        super().__init__()

        # Cell-type embedding
        self.type_emb = nn.Embedding(n_types+1, type_dim, padding_idx=n_types)

        # Input projection: (cell_dim + type_dim) → hidden
        self.input_proj = nn.Sequential(
            nn.Linear(cell_dim + type_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)

        # Transformer encoder (Pre-LN = norm_first)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads,
            dim_feedforward=hidden * ffn_mul,
            dropout=dropout, batch_first=True,
            norm_first=True,   # Pre-LayerNorm (more stable)
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                                  enable_nested_tensor=False)

        # Clinical encoder
        self.clin_enc = nn.Sequential(
            nn.Linear(clin_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, clin_out), nn.GELU(),
        )
        self.deconf = nn.Linear(clin_out, hidden, bias=False)

        # Classification heads
        self.head = nn.Sequential(
            nn.Linear(hidden + clin_out, 256), nn.LayerNorm(256),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 1),
        )
        self.clin_head = nn.Sequential(
            nn.Linear(clin_out, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, cells, types, clin, has_img):
        B, K, D = cells.shape

        # 1. Type embedding
        te = self.type_emb(types)              # (B, K, type_dim)
        x  = torch.cat([cells, te], dim=-1)   # (B, K, D+type_dim)

        # 2. Project to hidden
        h = self.input_proj(x)                # (B, K, H)

        # 3. Prepend CLS
        cls = self.cls_token.expand(B, -1, -1) # (B, 1, H)
        h   = torch.cat([cls, h], dim=1)       # (B, K+1, H)

        # 4. Transformer (no masking — all positions valid; padding cells from reservoir
        #    use repeat-sampled cells so no true padding needed)
        h = self.transformer(h)               # (B, K+1, H)

        # 5. CLS token output = bag representation
        bag = h[:, 0, :]                      # (B, H)

        # 6. Clinical + deconfounding
        ce  = self.clin_enc(clin)
        cd  = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        bag = bag - (bag * cd).sum(-1, keepdim=True) * cd   # deconfound

        # 7. Classification
        logits_full = self.head(torch.cat([bag, ce], dim=-1)).squeeze(-1)
        logits_clin = self.clin_head(ce).squeeze(-1)
        return has_img.float() * logits_full + (1 - has_img.float()) * logits_clin


def fbeta_focal(logits, labels, gamma=2.0):
    probs  = torch.sigmoid(logits); labels = labels.float()
    n_pos  = labels.sum().clamp(min=1); n_neg = (1-labels).sum().clamp(min=1)
    pos_w  = (BETA2 * n_neg / n_pos).clamp(1, 100)
    pt     = probs * labels + (1-probs)*(1-labels)
    bce    = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_w, reduction='none')
    return ((1-pt)**gamma * bce).mean()


# ── Training ──────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("Training TransformerMIL")
print("="*55)

model = TransformerMIL().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")

n_train = len(train_labels)
n_pos   = int(train_labels.sum()); n_neg = n_train - n_pos
sample_w = np.where(train_labels==1, float(n_neg)/n_pos, 1.0)
sample_p = sample_w / sample_w.sum()

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4,
                               betas=(0.9, 0.999))
steps_ep  = max(1, n_train // BATCH_PAT)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LR, steps_per_epoch=steps_ep,
    epochs=N_EPOCHS, pct_start=0.15, anneal_strategy='cos',
    div_factor=10, final_div_factor=100)

@torch.no_grad()
def infer(cells_arr, types_arr, clin_arr, has_arr):
    model.eval()
    probs = []
    for s in range(0, len(cells_arr), BATCH_PAT):
        e   = min(s+BATCH_PAT, len(cells_arr))
        bc  = torch.FloatTensor(cells_arr[s:e].astype(np.float32)).to(device)
        bt  = torch.LongTensor(types_arr[s:e].astype(np.int64)).to(device)
        bci = torch.FloatTensor(clin_arr[s:e]).to(device)
        bhi = torch.BoolTensor(has_arr[s:e]).to(device)
        logits = model(bc, bt, bci, bhi)
        probs.extend(torch.sigmoid(logits).cpu().numpy())
        del bc, bt, bci, bhi, logits
    return np.array(probs)

best_val_f10 = -1; best_epoch = 0; no_improve = 0
history = []
print(f"  Train={n_train} | pos={n_pos} neg={n_neg}")
print(f"  Epochs={N_EPOCHS}, Patience={PATIENCE}, Batch={BATCH_PAT}\n")

for epoch in range(1, N_EPOCHS+1):
    model.train(); t0 = time.time()
    perm  = np.random.choice(n_train, n_train, replace=True, p=sample_p)
    total_loss = 0.0; n_steps = 0

    for s in range(0, len(perm), BATCH_PAT):
        idx = perm[s: s+BATCH_PAT]

        # Augmentation: shuffle cell order (permutation-equivariance test)
        cell_idx = np.random.choice(MAX_CELLS, MAX_CELLS, replace=False)
        bc  = torch.FloatTensor(train_cells[idx][:, cell_idx].astype(np.float32)).to(device)
        bt  = torch.LongTensor(train_types[idx][:, cell_idx].astype(np.int64)).to(device)
        bci = torch.FloatTensor(train_clin[idx]).to(device)
        bhi = torch.BoolTensor(train_hasimg[idx]).to(device)
        bl  = torch.FloatTensor(train_labels[idx]).to(device)

        optimizer.zero_grad()
        logits = model(bc, bt, bci, bhi)
        loss   = fbeta_focal(logits, bl)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step()

        total_loss += loss.item(); n_steps += 1
        del bc, bt, bci, bhi, bl, logits
        if n_steps % 80 == 0: gc.collect()

    val_p  = infer(val_cells, val_types, val_clin, val_hasimg)
    va     = roc_auc_score(val_labels, val_p)
    vt, vf = find_f10_threshold(val_labels, val_p)

    improved = vf > best_val_f10
    if improved:
        best_val_f10 = vf; best_epoch = epoch; no_improve = 0
        torch.save(model.state_dict(), os.path.join(RESULTS,'transformer_mil_best.pt'))
    else:
        no_improve += 1

    ep_time = time.time() - t0
    history.append({'epoch':epoch, 'loss':total_loss/max(n_steps,1),
                    'val_auroc':va, 'val_f10':vf, 'time':ep_time})

    if epoch <= 5 or epoch % 5 == 0 or improved:
        flag = " ***" if improved else ""
        print(f"  Ep {epoch:3d}: Loss={total_loss/n_steps:.4f} | "
              f"AUROC={va:.4f} | F10={vf:.4f} | {ep_time:.1f}s{flag}")

    if no_improve >= PATIENCE:
        print(f"  Early stopping at epoch {epoch}"); break

# ── Evaluation ────────────────────────────────────────────────────────────────
print(f"\nBest epoch: {best_epoch}, Val F10={best_val_f10:.4f}")
model.load_state_dict(torch.load(os.path.join(RESULTS,'transformer_mil_best.pt'),
                                  map_location=device))

val_probs  = infer(val_cells,  val_types,  val_clin,  val_hasimg)
test_probs = infer(test_cells, test_types, test_clin, test_hasimg)

thr_f10, _ = find_f10_threshold(val_labels, val_probs)
thr_f1,  _ = find_f1_threshold(val_labels,  val_probs)

m_val   = eval_preds(val_labels,  val_probs,  thr_f10)
m_test  = eval_preds(test_labels, test_probs, thr_f10)
m_test1 = eval_preds(test_labels, test_probs, thr_f1)

print(f"\nTransformerMIL (F10 thr={thr_f10:.3f}):")
print(f"  Val:  AUROC={m_val['auroc']:.4f} | F10={m_val['f10']:.4f} | "
      f"Recall={m_val['rec']:.4f} | TP/FP={m_val['tp']}/{m_val['fp']}")
print(f"  Test: AUROC={m_test['auroc']:.4f} | F10={m_test['f10']:.4f} | "
      f"Recall={m_test['rec']:.4f} | TP/FP={m_test['tp']}/{m_test['fp']}")
print(f"  Test (F1 thr={thr_f1:.3f}): F1={m_test1['f1']:.4f}")

np.save(os.path.join(RESULTS,'transformer_mil_val_probs.npy'),  val_probs)
np.save(os.path.join(RESULTS,'transformer_mil_test_probs.npy'), test_probs)
torch.save({'state_dict': {k:v.cpu() for k,v in model.state_dict().items()},
            'history': history, 'thr_f10': thr_f10, 'thr_f1': thr_f1},
           os.path.join(RESULTS,'transformer_mil.pt'))

# ── Results table ─────────────────────────────────────────────────────────────
row = {'Model':'TransformerMIL CellType (F10 thr)',
       'Val AUROC':m_val['auroc'], 'Val F10':m_val['f10'], 'Val Recall':m_val['rec'],
       'Test AUROC':m_test['auroc'], 'Test F10':m_test['f10'],
       'Test Recall':m_test['rec'], 'Test Precision':m_test['prec'],
       'Test F1':m_test1['f1'],
       'Test TP':m_test['tp'], 'Test FP':m_test['fp'], 'Test FN':m_test['fn']}
res_df = pd.DataFrame([row])
print("\n" + "="*75)
print("07c SUMMARY  (TransformerMIL, F10 β²=10, TP/FP>0.1)")
print("="*75)
print(res_df.to_string(index=False, float_format='{:.4f}'.format))
res_df.to_csv(os.path.join(RESULTS,'transformer_mil_results.csv'), index=False)

# ── Visualise cell-type attention via aggregated representation ───────────────
# Compute mean attention activation per cell type from a batch of test patients
print("\nComputing cell-type attention statistics...")
model.eval()
type_repr_sums = np.zeros((N_TYPES, HIDDEN), dtype=np.float64)
type_counts    = np.zeros(N_TYPES, dtype=np.int64)

with torch.no_grad():
    for s in range(0, min(len(test_cells), 200*BATCH_PAT), BATCH_PAT):
        e  = min(s+BATCH_PAT, len(test_cells))
        bc = torch.FloatTensor(test_cells[s:e].astype(np.float32)).to(device)
        bt = torch.LongTensor(test_types[s:e].astype(np.int64)).to(device)
        te = model.type_emb(bt)
        x  = torch.cat([bc, te], dim=-1)
        h  = model.input_proj(x)   # (B, K, H)

        h_np  = h.cpu().numpy()     # (B, K, H)
        t_np  = test_types[s:e]     # (B, K) uint8

        for ti in range(N_TYPES):
            mask = (t_np == ti)             # (B, K) bool
            if mask.any():
                type_repr_sums[ti] += h_np[mask].sum(axis=0)
                type_counts[ti]    += mask.sum()
        del bc, bt, te, x, h, h_np

gc.collect()
type_repr_means = np.where(type_counts[:,None]>0,
                           type_repr_sums / type_counts[:,None].clip(1),
                           0.0)
type_norms = np.linalg.norm(type_repr_means, axis=1)

# ── Plots ─────────────────────────────────────────────────────────────────────
hist_df = pd.DataFrame(history)
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('07c: CellType-Aware Transformer MIL (F10 β²=10)', fontsize=13, fontweight='bold')

ax = axes[0,0]
ax.plot(hist_df['epoch'], hist_df['loss'], 'b-', lw=2)
ax.set_title('Train Loss'); ax.set_xlabel('Epoch'); ax.grid(alpha=0.3)

ax = axes[0,1]
ax.plot(hist_df['epoch'], hist_df['val_auroc'], 'g-', lw=2, label='Val AUROC')
ax.plot(hist_df['epoch'], hist_df['val_f10'],   'r-', lw=2, label='Val F10')
ax.axvline(best_epoch, color='gray', ls='--', alpha=0.7)
ax.set_title('Val Metrics'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0,2]
ax.plot(hist_df['epoch'], hist_df['time'], 'purple', lw=2)
ax.set_title('Epoch Time (s)'); ax.set_xlabel('Epoch'); ax.grid(alpha=0.3)

from sklearn.metrics import roc_curve
ax = axes[1,0]
fpr, tpr, _ = roc_curve(test_labels, test_probs)
ax.plot(fpr, tpr, 'darkorange', lw=2, label=f"TransformerMIL AUC={m_test['auroc']:.4f}")
ax.plot([0,1],[0,1],'k--',alpha=0.4)
ax.set_title('Test ROC'); ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,1]
metrics_n = ['AUROC','F10','Recall','Precision','F1']
vals = [m_test['auroc'], m_test['f10'], m_test['rec'], m_test['prec'], m_test1['f1']]
bars = ax.bar(range(len(metrics_n)), vals, color=['steelblue','darkorange','green','purple','crimson'], alpha=0.8)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{b.get_height():.3f}',
            ha='center', va='bottom', fontsize=9)
ax.set_xticks(range(len(metrics_n))); ax.set_xticklabels(metrics_n)
ax.set_ylim(0,1.15); ax.set_title('Test Metrics'); ax.grid(alpha=0.3, axis='y')

ax = axes[1,2]
sorted_idx = np.argsort(type_norms)[::-1]
colors = plt.cm.tab20(np.linspace(0, 1, N_TYPES))
ax.barh(range(N_TYPES),
        type_norms[sorted_idx],
        color=colors)
ax.set_yticks(range(N_TYPES))
ax.set_yticklabels([CELL_TYPES[i] for i in sorted_idx], fontsize=8)
ax.set_title('Cell-Type Representation Norms\n(L2 norm of avg encoded repr.)')
ax.set_xlabel('L2 Norm'); ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
fig.savefig(os.path.join(RESULTS,'transformer_mil_evaluation.png'), dpi=600, bbox_inches='tight')
plt.close()
print(f"Saved: results/transformer_mil_evaluation.png")

print("\n" + "="*55)
print("TARGET CHECK")
print("="*55)
ok_a = m_test['auroc'] >= 0.85
ok_f = m_test1['f1'] >= 0.17
ok_r = m_test['tp'] + m_test['fn'] > 0 and m_test['rec'] >= 0.85
ok_p = m_test['tp'] > MIN_TP_FP * m_test['fp'] if m_test['fp'] > 0 else True
print(f"  AUROC={m_test['auroc']:.4f} {'✓' if ok_a else '✗'} (≥0.85)")
print(f"  F10  ={m_test['f10']:.4f}")
print(f"  F1   ={m_test1['f1']:.4f} {'✓' if ok_f else '✗'} (≥0.17)")
print(f"  Recall={m_test['rec']:.4f} {'✓' if ok_r else '✗'} (≥0.85)")
print(f"  TP/FP={m_test['tp']}/{m_test['fp']} {'✓' if ok_p else '✗'} (>0.1)")

print("\n07c TransformerMIL DONE")
