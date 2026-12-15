"""
005_abmil_cox.py
================
Improved ABMIL with Cox partial-likelihood loss, cell-type auxiliary
classification head, and attention entropy regularisation.

Key differences from 006_abmil.py
─────────────────────────────────
1. **Cox partial-likelihood loss (primary)**: replaces binary focal BCE.
   The model outputs a log-hazard scalar per smear. Training uses
   AML/MDS cases (event=1, time≈1 day) vs controls (event=0, time≈700 days)
   from the training xlsx. Breslow approximation handles tied event times.

2. **Cell-type auxiliary loss**: a lightweight linear head predicts the cell
   type (11-class) for every non-padded cell in the bag. This forces the cell
   encoder to maintain type-discriminative representations, giving the
   attention mechanism richer single-cell signal to attend to.

3. **Attention entropy regularisation**: softmax attention entropy is
   encouraged toward a target of log(K/2) nats (attend to roughly half the
   cells). Too-low entropy collapses to a single cell; too-high entropy
   ignores all structure. The regularisation coefficient λ_ent scales this.

4. **Early stopping on concordance index** (C-index on validation set) rather
   than F10, aligning model selection with the survival prediction objective.

5. **Output**: log-hazard score (not a sigmoid probability). For AUROC the
   raw log-hazard is used directly (higher = more risk).

Hyperparameters
───────────────
  λ_aux   : cell-type auxiliary loss weight (default 0.3)
  λ_ent   : attention entropy regularisation weight (default 0.05)
  TARGET_H: target attention entropy in nats (default log(K/2))
  PATIENCE : early stopping patience in epochs (default 10)

Inputs
──────
  data/reservoir_{train,val,test}.npz          (cells + types)
  data/{training,validation,test}_set_clinical.csv  (clinical features)
  data/original/{training,validation,test}_set.xlsx (time_to_event + group)

Outputs
───────
  results/abmil_cox_val_probs.npy
  results/abmil_cox_test_probs.npy
  results/abmil_cox_best.pt
  results/abmil_cox_results.csv
  results/abmil_cox_evaluation.png
"""

import os, gc, time, warnings, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
#from lifelines.statistics import concordance_index
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cox_eval import cox_eval, print_cox

BASE    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'abmil_cox')
os.makedirs(RESULTS, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Hyperparameters ───────────────────────────────────────────────────────────
MAX_CELLS = 32
CELL_DIM  = 384
N_TYPES   = 11       # non-blast leukocyte types (0..10)
PAD_TYPE  = N_TYPES  # padding index

CELL_TYPES = [
    'BAND_NEUTROPHIL','BASOPHIL','EOSINOPHIL','ERYTHROBLAST',
    'GIANT_PLATELET','LYMPHOCYTE','METAMYELOCYTE','MONOCYTE',
    'MYELOCYTE','PLATELET_AGGREGATION','SEGMENTED_NEUTROPHIL',
]

CLINICAL_COLS = [
    'age','gender','hb','hct','wbc','plt','mch','mchc',
    'mcv','rdw','ba','eo','lym','metamyelo','mo','myelo','ne','band'
]

TYPE_DIM  = 16
HIDDEN    = 128
ATTN_DIM  = 64
CLIN_OUT  = 64
DROPOUT   = 0.30
N_EPOCHS  = 80
PATIENCE  = 10      # early stopping based on val C-index
LR        = 3e-4
BATCH_PAT = 128     # samples per mini-batch (Cox needs larger batches)
SEED      = 42
LAMBDA_AUX = 0.30   # cell-type auxiliary loss weight
LAMBDA_ENT = 0.05   # attention entropy regularisation weight
TARGET_H   = np.log(MAX_CELLS / 2.0)  # ≈ log(16) ≈ 2.77 nats

np.random.seed(SEED); torch.manual_seed(SEED)

print("=" * 65)
print("02b: ABMIL + Cox Loss + Cell-Type Aux Head + Attn Entropy Reg")
print(f"  MAX_CELLS={MAX_CELLS} | λ_aux={LAMBDA_AUX} | λ_ent={LAMBDA_ENT}")
print(f"  Target attention entropy: {TARGET_H:.2f} nats (≈ {MAX_CELLS//2} cells)")
print(f"  Device: {device}")
print("=" * 65)

# ── F-beta helpers (for threshold search at evaluation time) ─────────────────
BETA2 = 10
MIN_TP_FP = 0.1

def f10(tp, fp, fn):
    d = (1 + BETA2)*tp + BETA2*fn + fp
    return (1 + BETA2)*tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=500):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, n):
        yp = (y_score >= t)
        tp = int((yp  & (y_true==1)).sum())
        fp = int((yp  & (y_true==0)).sum())
        fn = int((~yp & (y_true==1)).sum())
        if tp + fp == 0: continue
        if fp > 0 and tp < MIN_TP_FP * fp: continue
        v = f10(tp, fp, fn)
        if v > best_f: best_f, best_t = v, t
    return best_t, best_f

def eval_preds(y_true, y_score, thr):
    yp   = (y_score >= thr).astype(int)
    tp   = int(((yp==1)&(y_true==1)).sum())
    fp   = int(((yp==1)&(y_true==0)).sum())
    fn   = int(((yp==0)&(y_true==1)).sum())
    tn   = int(((yp==0)&(y_true==0)).sum())
    prec = tp/(tp+fp) if tp+fp>0 else 0
    rec  = tp/(tp+fn) if tp+fn>0 else 0
    return dict(auroc=float(roc_auc_score(y_true, y_score)),
                f10=f10(tp,fp,fn), prec=prec, rec=rec,
                tp=tp, fp=fp, fn=fn, tn=tn)

# ── Data loading ──────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year':str,'album_id':str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    return df

def load_survival_labels(split_name):
    """Load time_to_event and event from the xlsx metadata."""
    fname_map = {'train':'training_set','val':'validation_set','test':'test_set'}
    path = os.path.join(DATA, f"{fname_map[split_name]}_clinical.csv")
    df = pd.read_csv(path, usecols=['album_id','year','event','time_to_event'])
    df['album_id'] = df['album_id'].astype(str).str.strip()
    df['year']     = df['year'].astype(str).str.strip()
    #df['event']    = df['group'].isin(['preleukemia','mds','aml']).astype(np.float32)
    # Clip time to minimum 1 day to avoid zero-duration rows
    df['time_to_event'] = df['time_to_event'].clip(lower=1.0)
    return df[['album_id','year','time_to_event','event']]

def load_reservoir(split, clin_df):
    path = os.path.join(DATA, f'reservoir_{split}.npz')
    data = np.load(path, allow_pickle=True)
    # Pre-load full arrays into RAM once — avoids re-reading the compressed
    # NPZ file on every loop iteration (which causes an apparent hang).
    res_keys  = data['keys']
    res_cells = data['cells']   # (N_res, MAX_CELLS, CELL_DIM) float16
    res_types = data['types']   # (N_res, MAX_CELLS) uint8
    key2idx = {k: i for i, k in enumerate(res_keys)}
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

print("\nLoading clinical data...")
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

def get_survival_arrays(clin_df):
    """Extract time_to_event and event directly from the clinical CSV (no xlsx needed)."""
    t = pd.to_numeric(clin_df.get('time_to_event', pd.Series(dtype=float)),
                      errors='coerce').fillna(1.0).clip(lower=1.0).values.astype(np.float32)
    e = clin_df['event'].fillna(0).values.astype(np.float32) if 'event' in clin_df.columns \
        else np.zeros(len(clin_df), dtype=np.float32)
    return t, e

print("Loading survival labels from clinical CSVs...")
train_times, train_events = get_survival_arrays(train_df)
val_times,   val_events   = get_survival_arrays(val_df)
test_times,  test_events  = get_survival_arrays(test_df)

for nm, ev, ti in [('train', train_events, train_times),
                   ('val',   val_events,   val_times),
                   ('test',  test_events,  test_times)]:
    print(f"  {nm}: {len(ev)} | events={int(ev.sum())} | "
          f"median_time={np.median(ti[ev==1]):.0f}d (pos) / "
          f"{np.median(ti[ev==0]):.0f}d (neg)")

print("\nLoading reservoir...")
train_cells, train_types, train_hasimg = load_reservoir('train', train_df)
val_cells,   val_types,   val_hasimg   = load_reservoir('val',   val_df)
test_cells,  test_types,  test_hasimg  = load_reservoir('test',  test_df)

scaler = StandardScaler()
def get_clin(df, fit=False):
    c = df[CLINICAL_COLS].fillna(df[CLINICAL_COLS].median()).values.astype(np.float32)
    return scaler.fit_transform(c) if fit else scaler.transform(c)

train_clin = get_clin(train_df, fit=True).astype(np.float32)
val_clin   = get_clin(val_df).astype(np.float32)
test_clin  = get_clin(test_df).astype(np.float32)

# Binary labels for AUROC monitoring during training
train_labels = train_events
val_labels   = val_df['event'].values.astype(np.float32)
test_labels  = test_df['event'].values.astype(np.float32)

# ── Model ─────────────────────────────────────────────────────────────────────
class ABMILCox(nn.Module):
    """
    ABMIL with:
    - Gated attention (unchanged)
    - Log-hazard output head (Cox)  ← replaces sigmoid logit
    - Cell-type auxiliary head (11-class, per-cell)
    - Attention entropy regularisation (computed externally from attn weights)
    """
    def __init__(self, cell_dim=CELL_DIM, n_types=N_TYPES, type_dim=TYPE_DIM,
                 clin_dim=len(CLINICAL_COLS), hidden=HIDDEN, attn_dim=ATTN_DIM,
                 clin_out=CLIN_OUT, dropout=DROPOUT):
        super().__init__()

        # Cell-type embedding
        self.type_emb = nn.Embedding(n_types + 1, type_dim, padding_idx=n_types)

        # Cell encoder: image + type → hidden
        inp = cell_dim + type_dim
        self.cell_enc = nn.Sequential(
            nn.Linear(inp, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )

        # Gated attention
        self.attn_V = nn.Linear(hidden, attn_dim)
        self.attn_U = nn.Linear(hidden, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1, bias=False)

        # Clinical branch
        self.clin_enc = nn.Sequential(
            nn.Linear(clin_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, clin_out), nn.GELU(),
        )
        self.deconf = nn.Linear(clin_out, hidden, bias=False)

        # Log-hazard head (Cox output — no sigmoid)
        self.hazard_head = nn.Sequential(
            nn.Linear(hidden + clin_out, 128), nn.LayerNorm(128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 1),
        )
        # Clinical-only hazard fallback
        self.clin_hazard = nn.Sequential(
            nn.Linear(clin_out, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1),
        )

        # Cell-type auxiliary head (per-cell, 11-class)
        self.celltype_head = nn.Linear(hidden, n_types)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
        nn.init.normal_(self.type_emb.weight, std=0.02)

    def forward(self, cells, types, clin, has_img, return_attn=False):
        """
        Returns
        -------
        log_hazard : (B,)        log relative hazard per smear
        attn       : (B, K, 1)  attention weights  (if return_attn=True)
        celltype_logits : (B*K, N_TYPES)  per-cell type logits (always)
        """
        B, K, D = cells.shape

        # Type embedding + cell encoder
        te = self.type_emb(types)                          # (B, K, type_dim)
        x  = torch.cat([cells, te], dim=-1)               # (B, K, cell_dim+type_dim)
        h  = self.cell_enc(x.reshape(B*K, -1))            # (B*K, hidden)
        h_bag = h.reshape(B, K, -1)                       # (B, K, hidden)

        # Cell-type predictions for auxiliary loss
        ct_logits = self.celltype_head(h)                 # (B*K, N_TYPES)

        # Gated attention
        V = torch.tanh(self.attn_V(h_bag))
        U = torch.sigmoid(self.attn_U(h_bag))
        A = torch.softmax(self.attn_w(V * U), dim=1)     # (B, K, 1)
        bag = (A * h_bag).sum(dim=1)                      # (B, hidden)

        # Clinical + deconfounding
        ce  = self.clin_enc(clin)
        cd  = F.normalize(self.deconf(ce), dim=-1, eps=1e-8)
        bag = bag - (bag * cd).sum(-1, keepdim=True) * cd

        # Log-hazard output
        log_h_full = self.hazard_head(torch.cat([bag, ce], dim=-1)).squeeze(-1)
        log_h_clin = self.clin_hazard(ce).squeeze(-1)
        log_hazard = has_img.float() * log_h_full + (1 - has_img.float()) * log_h_clin

        if return_attn:
            return log_hazard, A, ct_logits
        return log_hazard, ct_logits


# ── Loss functions ────────────────────────────────────────────────────────────

def cox_partial_loss(log_hazards, durations, events):
    """
    Negative Cox partial log-likelihood (Breslow approximation).

    Sort by descending duration so that risk set at time t[i] (when sorted
    ascending) equals samples from i onwards; equivalently, the cumulative
    log-sum-exp from the front when sorted descending equals the risk set.

    Handles tied event times via the Breslow approach (assumes sequential).
    """
    # Sort by descending duration
    order      = torch.argsort(durations, descending=True)
    log_h      = log_hazards[order]
    ev         = events[order].float()
    n_events   = ev.sum().clamp(min=1)

    # cumulative log-sum-exp along sorted order = log(risk set at each time)
    log_cumsum = torch.logcumsumexp(log_h, dim=0)

    # Partial log-likelihood contribution at each observed event
    log_lik = (log_h - log_cumsum) * ev
    return -log_lik.sum() / n_events


def celltype_aux_loss(ct_logits, types_flat):
    """
    Cross-entropy over non-padded cells for cell-type prediction.
    ct_logits : (B*K, N_TYPES)
    types_flat: (B*K,) long  — PAD_TYPE for padded positions
    """
    mask = (types_flat != PAD_TYPE)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=ct_logits.device)
    return F.cross_entropy(ct_logits[mask], types_flat[mask])


def attention_entropy_reg(attn, target_h=TARGET_H):
    """
    Penalise deviation of mean attention entropy from target_h.
    attn: (B, K, 1) — softmax weights already applied.
    Returns a scalar penalty.
    """
    a = attn.squeeze(-1).clamp(min=1e-9)           # (B, K)
    H = -(a * a.log()).sum(dim=1)                   # (B,) — Shannon entropy
    return ((H - target_h)**2).mean()


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer(cells_arr, types_arr, clin_arr, has_arr, batch=128):
    model.eval()
    log_hazards = []
    N = len(cells_arr)
    for s in range(0, N, batch):
        e = min(s + batch, N)
        bc  = torch.FloatTensor(cells_arr[s:e].astype(np.float32)).to(device)
        bt  = torch.LongTensor(types_arr[s:e].astype(np.int64)).to(device)
        bci = torch.FloatTensor(clin_arr[s:e]).to(device)
        bhi = torch.BoolTensor(has_arr[s:e]).to(device)
        lh, _ = model(bc, bt, bci, bhi)
        log_hazards.extend(lh.cpu().numpy())
        del bc, bt, bci, bhi, lh
    return np.array(log_hazards)


# ── Concordance-index helper ──────────────────────────────────────────────────
def c_index(scores, times, events):
    """Harrell's C-index via lifelines (higher scores = more risk)."""
    try:
        return float(concordance_index(times, -scores, events))
    except Exception:
        return float('nan')


# ── Model + optimizer ─────────────────────────────────────────────────────────
print("\n" + "="*65)
print("Training ABMILCox (Cox PL + CellType Aux + Attn Entropy Reg)")
print("="*65)

model = ABMILCox().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")

n_train  = len(train_labels)
n_pos    = int(train_events.sum())
n_neg    = n_train - n_pos
# Oversample positives (needed because Cox PL still benefits from balanced batches)
sample_w = np.where(train_events==1, float(n_neg)/n_pos, 1.0)
sample_p = sample_w / sample_w.sum()

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
total_steps = N_EPOCHS * (n_train // BATCH_PAT + 1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=LR/20)

train_times_t  = torch.FloatTensor(train_times).to(device)
train_events_t = torch.FloatTensor(train_events).to(device)

best_val_cindex = -1.0; best_epoch = 0; no_improve = 0
history = []
print(f"  Train={n_train} | pos={n_pos} neg={n_neg}")
print(f"  Epochs={N_EPOCHS}, Patience={PATIENCE}, Batch={BATCH_PAT}\n")

for epoch in range(1, N_EPOCHS + 1):
    model.train()
    t0 = time.time()
    perm = np.random.choice(n_train, n_train, replace=True, p=sample_p)
    total_loss = total_cox = total_aux = total_ent = 0.0; n_steps = 0

    for s in range(0, len(perm), BATCH_PAT):
        idx = perm[s: s + BATCH_PAT]
        # Random cell-order augmentation
        cell_idx = np.random.permutation(MAX_CELLS)

        bc  = torch.FloatTensor(train_cells[idx][:, cell_idx].astype(np.float32)).to(device)
        bt  = torch.LongTensor(train_types[idx][:, cell_idx].astype(np.int64)).to(device)
        bci = torch.FloatTensor(train_clin[idx]).to(device)
        bhi = torch.BoolTensor(train_hasimg[idx]).to(device)
        bd  = train_times_t[idx]
        be  = train_events_t[idx]

        optimizer.zero_grad()
        log_h, ct_logits, attn_w = model(bc, bt, bci, bhi, return_attn=True)[0], \
                                    model(bc, bt, bci, bhi, return_attn=True)[2], \
                                    model(bc, bt, bci, bhi, return_attn=True)[1]
        # Avoid triple forward — call once
        optimizer.zero_grad()
        log_h, attn_w, ct_logits = model(bc, bt, bci, bhi, return_attn=True)

        # 1. Cox partial likelihood
        L_cox = cox_partial_loss(log_h, bd, be)

        # 2. Cell-type auxiliary loss (non-padded cells only)
        types_flat = bt.reshape(-1)                     # (B*K,)
        L_aux = celltype_aux_loss(ct_logits, types_flat)

        # 3. Attention entropy regularisation
        L_ent = attention_entropy_reg(attn_w)

        loss = L_cox + LAMBDA_AUX * L_aux + LAMBDA_ENT * L_ent
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step()

        total_loss += loss.item(); total_cox += L_cox.item()
        total_aux  += L_aux.item(); total_ent += L_ent.item()
        n_steps += 1
        del bc, bt, bci, bhi, bd, be, log_h, attn_w, ct_logits, loss
        if n_steps % 50 == 0: gc.collect()

    # Validation metrics
    val_lh = infer(val_cells, val_types, val_clin, val_hasimg)
    val_ci = c_index(val_lh, val_times, val_events)
    val_au = roc_auc_score(val_labels, val_lh)

    improved = val_ci > best_val_cindex
    if improved:
        best_val_cindex = val_ci; best_epoch = epoch; no_improve = 0
        torch.save(model.state_dict(), os.path.join(RESULTS, 'abmil_cox_best.pt'))
    else:
        no_improve += 1

    ep_time = time.time() - t0
    history.append({'epoch': epoch,
                    'cox_loss': total_cox/max(n_steps,1),
                    'aux_loss': total_aux/max(n_steps,1),
                    'ent_reg':  total_ent/max(n_steps,1),
                    'val_cindex': val_ci, 'val_auroc': val_au})

    if epoch <= 5 or epoch % 5 == 0 or improved:
        flag = " ***" if improved else ""
        print(f"  Ep {epoch:3d}: Cox={total_cox/n_steps:.4f} Aux={total_aux/n_steps:.4f} "
              f"Ent={total_ent/n_steps:.4f} | Val C-idx={val_ci:.4f} AUROC={val_au:.4f} "
              f"| {ep_time:.1f}s{flag}")

    if no_improve >= PATIENCE:
        print(f"  Early stopping at epoch {epoch} (no C-index improvement for {PATIENCE} epochs)")
        break

# ── Evaluation ────────────────────────────────────────────────────────────────
print(f"\nBest epoch: {best_epoch}, Val C-index={best_val_cindex:.4f}")
model.load_state_dict(torch.load(os.path.join(RESULTS,'abmil_cox_best.pt'), map_location=device))

val_lh  = infer(val_cells,  val_types,  val_clin,  val_hasimg)
test_lh = infer(test_cells, test_types, test_clin, test_hasimg)

# Save log-hazard arrays (can be used as risk scores directly)
np.save(os.path.join(RESULTS,'abmil_cox_val_probs.npy'),  val_lh)
np.save(os.path.join(RESULTS,'abmil_cox_test_probs.npy'), test_lh)

# Threshold search: convert log-hazard to ranking, find F10 threshold on val
# (Use val_lh ranks for threshold search since output is unbounded)
val_probs_norm  = (val_lh  - val_lh.min())  / (val_lh.max()  - val_lh.min() + 1e-9)
test_probs_norm = (test_lh - val_lh.min())  / (val_lh.max()  - val_lh.min() + 1e-9)
thr_f10, _ = find_f10_threshold(val_labels, val_probs_norm)

val_ci_final  = c_index(val_lh,  val_times,  val_events)
test_ci_final = c_index(test_lh, test_times, test_events)

m_val  = eval_preds(val_labels,  val_probs_norm,  thr_f10)
m_test = eval_preds(test_labels, test_probs_norm, thr_f10)

print(f"\nABMIL-Cox (F10 thr={thr_f10:.3f}):")
print(f"  Val:  AUROC={m_val['auroc']:.4f}  C-index={val_ci_final:.4f}  "
      f"F10={m_val['f10']:.4f}  Recall={m_val['rec']:.4f}")
print(f"  Test: AUROC={m_test['auroc']:.4f}  C-index={test_ci_final:.4f}  "
      f"F10={m_test['f10']:.4f}  Recall={m_test['rec']:.4f}")

# ── Cox PH evaluation via cox_eval utility ────────────────────────────────────
print("\n── Cox PH evaluation (external Cox fitter on log-hazard scores) ──")
cx_val  = cox_eval(val_lh,  val_df,  BASE, 'val')
cx_test = cox_eval(test_lh, test_df, BASE, 'test')
print_cox('Val',  cx_val)
print_cox('Test', cx_test)

# ── Results CSV ───────────────────────────────────────────────────────────────
row = {
    'Model':          'ABMIL-Cox (CellType Aux + Attn Entropy)',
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
    'Lambda aux':     LAMBDA_AUX,
    'Lambda ent':     LAMBDA_ENT,
}
res_df = pd.DataFrame([row])
res_df.to_csv(os.path.join(RESULTS,'abmil_cox_results.csv'), index=False)
print(f"\nSaved results to results/abmil_cox_results.csv")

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
    _out.to_csv(os.path.join(RESULTS, f'abmil_cox_{_split}_predictions.csv'), index=False)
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
    _png = os.path.join(RESULTS, f'cm_abmil_cox_{_yr}y.png')
    _row = _draw_time_cm(test_probs_norm, _has_5y_te, _yp_te, test_times,
                         _yr, _days, 'ABMIL-Cox', _png)
    if _row:
        _time_rows.append(_row)
if _time_rows:
    pd.DataFrame(_time_rows).to_csv(
        os.path.join(RESULTS, 'abmil_cox_time_stratified.csv'), index=False)
    print("Saved time-stratified CSV.")

# ── Training curves ───────────────────────────────────────────────────────────
from sklearn.metrics import roc_curve
hist_df = pd.DataFrame(history)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('02b: ABMIL-Cox (Cox PL + CellType Aux + Attn Entropy)', fontsize=13, fontweight='bold')

ax = axes[0,0]
ax.plot(hist_df['epoch'], hist_df['cox_loss'], 'b-', lw=2, label='Cox PL')
ax.set_title('Cox Loss'); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0,1]
ax.plot(hist_df['epoch'], hist_df['aux_loss'], 'orange', lw=2, label='CellType Aux')
ax.plot(hist_df['epoch'], hist_df['ent_reg'],  'purple', lw=2, label='Attn Entropy Reg')
ax.set_title('Auxiliary Losses'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0,2]
ax.plot(hist_df['epoch'], hist_df['val_cindex'], 'g-', lw=2, label='Val C-index')
ax.plot(hist_df['epoch'], hist_df['val_auroc'],  'r--', lw=2, label='Val AUROC')
ax.axvline(best_epoch, color='gray', ls='--', alpha=0.7, label=f'Best ep {best_epoch}')
ax.set_title('Val Metrics (C-index + AUROC)'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,0]
fpr, tpr, _ = roc_curve(test_labels, test_probs_norm)
ax.plot(fpr, tpr, 'steelblue', lw=2, label=f"ABMIL-Cox AUROC={m_test['auroc']:.4f}")
ax.plot([0,1],[0,1],'k--',alpha=0.4); ax.set_title('Test ROC')
ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,1]
names = ['AUROC', 'F10', 'Recall', 'Precision']
vals  = [m_test['auroc'], m_test['f10'], m_test['rec'], m_test['prec']]
bars  = ax.bar(range(len(names)), vals,
               color=['steelblue','darkorange','green','purple'], alpha=0.8)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
            f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
ax.set_ylim(0, 1.15); ax.set_title('Test Metrics'); ax.grid(alpha=0.3, axis='y')

ax = axes[1,2]
cmetrics = ['Val C-idx', 'Test C-idx', 'Val AUROC', 'Test AUROC']
cvals    = [val_ci_final, test_ci_final, m_val['auroc'], m_test['auroc']]
bars2    = ax.bar(range(len(cmetrics)), cvals,
                  color=['#2196F3','#F44336','#4CAF50','#FF9800'], alpha=0.8)
for b in bars2:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
            f'{b.get_height():.4f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(range(len(cmetrics))); ax.set_xticklabels(cmetrics)
ax.set_ylim(0, 1.15); ax.set_title('Cox vs Classification'); ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
fig.savefig(os.path.join(RESULTS,'abmil_cox_evaluation.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(RESULTS,'abmil_cox_evaluation.svg'), bbox_inches='tight')

plt.close()
print(f"Saved: results/abmil_cox_evaluation.png")
print("02b ABMIL-Cox DONE")
