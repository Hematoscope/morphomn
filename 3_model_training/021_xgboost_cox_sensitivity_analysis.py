"""
021_xgboost_cox_sensitivity_analysis.py
=========================================
Sensitivity analysis for XGBoost Cox (survival:cox) using the same
cell-type feature set as 015_xgboost_celltype_model_training.py.

Mirrors 026_xgboost_sensitivity_analysis.py but uses the Cox objective.

Problem addressed
-----------------
Samples with time_to_event < 60 days AND event = 1 currently exist only in
the training set. This introduces potential bias because those patients
present very early in follow-up and differ systematically from the rest.

Strategy
--------
1. Load all three splits and concatenate.
2. Drop every sample where event = 1 AND time_to_event < 60 days.
3. Re-assign remaining event = 1 cases randomly: 60% train, 20% val, 20% test
   (stratified random split, seed=42).
4. Event = 0 (control) patients keep their original split assignment.
5. Train the same three XGBoost Cox models (Clinical / Morphology / All).

XGBoost Cox label encoding:
  +time_to_event → event  (event == 1)
  -time_to_event → censored (event == 0)

Evaluation:
  • AUROC / F10 on val-set normalised scores
  • Time-stratified confusion matrices at 1 / 2 / 3 / 5 years
    (future converters with TTE > cutoff counted as controls)

Output → results/xgboost_cox/
    xgboost_cox_sensitivity_performance.csv
    split_counts_cox.csv
    cm_xgb_cox_sens_{clinical,morphology,all}.png
    cm_xgb_cox_sens_{clinical,morphology,all}_{1,2,3,5}y.png
    feat_importance_xgb_cox_sens_{clinical,morphology,all}.png
"""

import os, warnings, gc, ctypes, sys, json
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'xgboost_cox')
os.makedirs(RESULTS, exist_ok=True)

try:
    _libc = ctypes.CDLL('libc.so.6')
    def _trim(): _libc.malloc_trim(0)
except Exception:
    def _trim(): pass

import psutil
def mem(): return f'avail={psutil.virtual_memory().available//1024//1024}MB'

# ── Constants ──────────────────────────────────────────────────────────────────
EARLY_EVENT_DAYS = 60
BETA2    = 10
MAX_FPR  = 0.12   # FPR ceiling: threshold is capped at 12 % false-positive rate
N_TREES  = 2000
ES_ROUNDS = 50
SEED     = 42
YEAR_CUTOFFS = [(1, 365), (2, 730), (3, 1095), (5, 1825)]
DAYS_5Y  = 5 * 365   # lenient TP / positive-class window

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
CELL_TYPES = [
    'BAND_NEUTROPHIL', 'BASOPHIL', 'EOSINOPHIL', 'ERYTHROBLAST',
    'GIANT_PLATELET', 'LYMPHOCYTE', 'METAMYELOCYTE', 'MONOCYTE',
    'MYELOCYTE', 'PLASMA_CELL', 'PLATELET_AGGREGATION', 'SEGMENTED_NEUTROPHIL',
]
DISPLAY_NAMES = {
    'age':              'Age (years)',
    'plt':              'Platelet (E9/L)',
    'mo':               'Monocyte (%)',
    'rdw':              'RDW (%)',
    'wbc':              'WBC (E9/L)',
    'mcv':              'MCV (fL)',
    'mch':              'MCH (pg)',
    'hct':              'HCT (E12/L)',
    'myelo':            'Myelocyte (%)',
    'frac_erythroblast':'Erythroblast (%, image)',
    'frac_monocyte':    'Monocyte (%, image)',
    'eo':               'Eosinophil (%)',
    'ne':               'Neutrophil (%)',
    'hb':               'Hemoglobin (g/L)',
    'ba':               'Basophil (%)',
    'lym':              'Lymphocyte (%)',
    'frac_giant_platelet':         'Giant platelet (%, image)',
    'frac_segmented_neutrophil':   'Segm Neutrophil (%, image)',
}

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')

# ── Load selected imaging features ────────────────────────────────────────────
print('Loading selected imaging features …')
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f'  Selected features: {len(SIG_COLS)}')
sig_by_ct = {ct: [c for c in SIG_COLS if f'_{ct}_' in c] for ct in CELL_TYPES}

# ── Metrics ────────────────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2)*tp + b2*fn + fp
    return (1 + b2)*tp / d if d > 0 else 0.0

def find_f10_threshold(scores, meta_df, days_5y=DAYS_5Y, n=600, max_fpr=MAX_FPR):
    """F10-maximising threshold using lenient labels (positive = event within 5 years),
    subject to a 12 % FPR ceiling.  Mirrors 008_xgboost_cox_celltype.py and 012."""
    e      = meta_df['event'].values
    tte    = meta_df['time_to_event'].values
    has_5y = (e == 1) & (tte <= days_5y)
    neg    = ~has_5y
    n_neg  = int(neg.sum())
    if has_5y.sum() == 0:
        return float(np.nanmin(scores))
    best_t, best_f = float(np.nanmin(scores)), -1.0
    for t in np.linspace(np.nanmin(scores), np.nanmax(scores), n):
        yp = scores >= t
        tp = int(( yp &  has_5y).sum())
        fp = int(( yp &  neg   ).sum())
        fn = int((~yp &  has_5y).sum())
        if tp + fp == 0:
            continue
        if n_neg > 0 and fp / n_neg > max_fpr:
            continue
        v = _f_beta(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, float(t)
    return best_t

def compute_metrics(y_true, y_score, thr):
    yp = (y_score >= thr).astype(int)
    tp = int(((yp == 1) & (y_true == 1)).sum()); fp = int(((yp == 1) & (y_true == 0)).sum())
    fn = int(((yp == 0) & (y_true == 1)).sum()); tn = int(((yp == 0) & (y_true == 0)).sum())
    prec = tp/(tp+fp) if tp+fp > 0 else 0.0; rec = tp/(tp+fn) if tp+fn > 0 else 0.0
    pc, rc, _ = precision_recall_curve(y_true, y_score)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                auroc=float(roc_auc_score(y_true, y_score)),
                prauc=float(auc(rc, pc)),
                f10=_f_beta(tp, fp, fn), f1=2*prec*rec/(prec+rec+1e-9),
                prec=prec, recall=rec, npv=tn/(tn+fn) if tn+fn>0 else 0.0, ppv=prec)

# Raw log-hazard scores are used directly — no min-max normalisation.
# The F10 threshold is then a fixed log-hazard value, portable across cohorts.

# ── Confusion matrix helpers ───────────────────────────────────────────────────
def draw_cm(name, tp, fp, fn, tn, out_path):
    n_pos = tp + fn; n_neg = fp + tn
    vals   = np.array([[fn/max(n_pos,1), tp/max(n_pos,1)],
                       [tn/max(n_neg,1), fp/max(n_neg,1)]])
    counts = np.array([[fn, tp], [tn, fp]])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.imshow(vals, cmap='Blues', vmin=0.0, vmax=1.0, aspect='equal')
    for r in range(2):
        for c in range(2):
            v = vals[r, c]; tc = 'white' if v > 0.5 else 'black'
            ax.text(c, r-0.10, f'{v*100:.1f}%',
                    ha='center', va='center', fontsize=18, fontweight='bold', color=tc)
            ax.text(c, r+0.20, f'N={counts[r,c]}',
                    ha='center', va='center', fontsize=12, color=tc, alpha=0.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Negative','Positive'], fontsize=12)
    ax.set_yticks([0,1]); ax.set_yticklabels(['Positive','Negative'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=13, labelpad=10)
    ax.set_ylabel('Class',     fontsize=13, labelpad=10)
    ax.set_title(name, fontsize=14, pad=14); ax.grid(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight'); plt.close()
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight'); plt.close()


def draw_time_cm(scores, has_5y, yp, year, days, tte, title, out_path):
    """Horizon-specific confusion matrix with structurally fixed TP/FN.

    TP and FN are derived from pre-computed has_5y (event within 5y) and
    yp (binary predictions at the shared threshold) — both computed ONCE
    before the horizon loop so they are identical for every horizon.

    FP and TN use only patients followed past *days* with no 5y event.
    AUROC is computed on the horizon-eligible subset (positives + elig. negatives).
    """
    tte   = np.asarray(tte, dtype=float)

    # Fixed positive class: event within 5y (invariant across horizons)
    tp = int(( yp & has_5y).sum())
    fn = int((~yp & has_5y).sum())

    # Horizon-eligible negatives: not 5y-positive, followed past days_h
    neg_elig = ~has_5y & (tte > days)
    fp = int(( yp & neg_elig).sum())
    tn = int((~yp & neg_elig).sum())

    if tp + fn == 0 or fp + tn == 0:
        print(f'  [{year}y] no eligible positives or negatives — skipping'); return None

    # AUROC on the horizon-eligible subset
    elig  = has_5y | neg_elig
    lbl_e = has_5y[elig].astype(int)
    sc_e  = scores[elig]
    try:
        _auroc = float(roc_auc_score(lbl_e, sc_e))
    except Exception:
        _auroc = float('nan')

    n_pos = tp + fn; n_neg = fp + tn
    vals   = np.array([[fn/max(n_pos,1), tp/max(n_pos,1)],
                       [tn/max(n_neg,1), fp/max(n_neg,1)]])
    counts = np.array([[fn, tp], [tn, fp]])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.imshow(vals, cmap='Blues', vmin=0, vmax=1, aspect='equal')
    for r in range(2):
        for c in range(2):
            v = vals[r,c]; tc = 'white' if v > 0.5 else 'black'
            ax.text(c, r-0.10, f'{v*100:.1f}%', ha='center', va='center',
                    fontsize=18, fontweight='bold', color=tc)
            ax.text(c, r+0.20, f'N={counts[r,c]}', ha='center', va='center',
                    fontsize=12, color=tc, alpha=0.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Negative','Positive'], fontsize=12)
    ax.set_yticks([0,1]); ax.set_yticklabels(['Positive','Negative'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=13, labelpad=10)
    ax.set_ylabel('Class',     fontsize=13, labelpad=10)
    ax.set_title(f'{title} — ≤{year}y\nAUROC={_auroc:.4f} | N={n_pos+n_neg} (pos={tp+fn})',
                 fontsize=11, pad=10)
    ax.grid(False); plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight'); plt.close()
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight'); plt.close()

    print(f'  [{year}y] AUROC={_auroc:.4f} | TP={tp} FP={fp} FN={fn} TN={tn}')

def plot_shap_importance(model, feat_names, X_shap, title, out_path, top_n=25):
    print(f'  Computing SHAP on {len(X_shap)} patients …')
    Ds = xgb.DMatrix(X_shap)
    sf = model.predict(Ds, pred_contribs=True,
                       iteration_range=(0, model.best_iteration+1))
    sv = sf[:, :-1]; mean_abs = np.abs(sv).mean(axis=0)
    r_dir = np.zeros(sv.shape[1])
    for j in range(sv.shape[1]):
        fv, s2 = X_shap[:, j], sv[:, j]; msk = ~np.isnan(fv)
        if msk.sum() >= 2 and fv[msk].std() > 1e-9:
            r_dir[j] = float(np.corrcoef(fv[msk], s2[msk])[0, 1])
    idx = np.argsort(mean_abs)[-top_n:]
    top_abs   = mean_abs[idx]
    top_names = [DISPLAY_NAMES.get(feat_names[i], feat_names[i]) for i in idx]
    colours   = ['#e05c2b' if r_dir[i] >= 0 else '#4472c4' for i in idx]
    fig, ax = plt.subplots(figsize=(10, max(5, top_n*.32)))
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    ax.barh(range(len(top_abs)), top_abs, color=colours, edgecolor='none')
    ax.set_yticks(range(len(top_abs))); ax.set_yticklabels(top_names, fontsize=8)
    ax.set_xlabel('Mean |SHAP value| (log-hazard ratio contribution)',
                  fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.legend(handles=[
        mpatches.Patch(facecolor='#e05c2b', label='Higher value → higher risk'),
        mpatches.Patch(facecolor='#4472c4', label='Higher value → lower risk'),
    ], fontsize=9, loc='lower right')
    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight', facecolor='white')

    plt.close()
    print(f'  Saved: {out_path}')

# ── Custom AUROC metric for early stopping ─────────────────────────────────────
def _auroc_metric(predt, dtrain):
    labels_cox = dtrain.get_label()
    y_bin = (labels_cox > 0).astype(int)
    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return 'auroc', 0.5
    return 'auroc', float(roc_auc_score(y_bin, predt))

# ════════════════════════════════════════════════════════════════════════════
# BUILD FILTERED SPLITS
# ════════════════════════════════════════════════════════════════════════════
def load_clin(fname, split_label):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    df['_orig_split'] = split_label
    for c in CLINICAL_COLS:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    df['event']         = df['event'].fillna(0).astype(int)
    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce').clip(lower=1.0)
    return df

print('\n=== Building filtered splits ===')
print(f'  Exclusion rule: event=1 AND time_to_event < {EARLY_EVENT_DAYS} days\n')

all_df = pd.concat([
    load_clin('training_set_clinical.csv',   'train'),
    load_clin('validation_set_clinical.csv', 'validation'),
    load_clin('test_set_clinical.csv',       'test'),
], ignore_index=True)

print(f'Total before filter: {len(all_df)}  '
      f'(event=1: {all_df["event"].sum()}, event=0: {(all_df["event"]==0).sum()})')

early_mask = (all_df['event'] == 1) & (all_df['time_to_event'] < EARLY_EVENT_DAYS)
n_excl     = early_mask.sum()
print(f'Excluded (event=1 & TTE<{EARLY_EVENT_DAYS}d): {n_excl}')

all_df = all_df[~early_mask].reset_index(drop=True)
print(f'Remaining: {len(all_df)}  '
      f'(event=1: {all_df["event"].sum()}, event=0: {(all_df["event"]==0).sum()})')

# Load henkilotunnus (patient ID) from Theerin CSVs and merge by year+album_id
_theerin_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(BASE))),
                            'data', 'Preleukemia_mgg', 'clinical_data', 'Theerin')
_hetu_df = pd.concat([
    pd.read_csv(os.path.join(_theerin_dir, 'training_set.csv'),
                usecols=['year', 'album_id', 'henkilotunnus']),
    pd.read_csv(os.path.join(_theerin_dir, 'validation_set.csv'),
                usecols=['year', 'album_id', 'henkilotunnus']),
    pd.read_csv(os.path.join(_theerin_dir, 'test_set.csv'),
                usecols=['year', 'album_id', 'henkilotunnus']),
], ignore_index=True).drop_duplicates(subset=['year', 'album_id'])
all_df = all_df.merge(_hetu_df, on=['year', 'album_id'], how='left')
n_missing = all_df['henkilotunnus'].isna().sum()
if n_missing:
    print(f'  [WARN] {n_missing} rows missing henkilotunnus after merge — using album_id as fallback')
    all_df['henkilotunnus'] = all_df['henkilotunnus'].fillna(all_df['album_id'].astype(str))
print(f'  Loaded henkilotunnus for {all_df["henkilotunnus"].notna().sum()}/{len(all_df)} rows')

ctrl_df  = all_df[all_df['event'] == 0].copy()
event_df = all_df[all_df['event'] == 1].copy().reset_index(drop=True)

# Split at PATIENT level so all samples from the same patient stay together
rng_split = np.random.default_rng(SEED)
patients  = event_df['henkilotunnus'].unique()
n_total   = len(patients)
shuffled  = rng_split.permutation(n_total)
n_tr      = int(np.round(n_total * 0.60))
n_va      = int(np.round(n_total * 0.20))
pat_train = set(patients[shuffled[:n_tr]])
pat_val   = set(patients[shuffled[n_tr:n_tr + n_va]])
pat_test  = set(patients[shuffled[n_tr + n_va:]])

print(f'  Patient-level split: {len(pat_train)} train / {len(pat_val)} val / {len(pat_test)} test patients')

event_df['_split'] = event_df['henkilotunnus'].map(
    lambda p: 'train' if p in pat_train else ('validation' if p in pat_val else 'test')
)

ctrl_df = ctrl_df.copy(); ctrl_df['_split'] = ctrl_df['_orig_split']
combined = pd.concat([ctrl_df, event_df], ignore_index=True)

train_df = combined[combined['_split'] == 'train'].reset_index(drop=True)
val_df   = combined[combined['_split'] == 'validation'].reset_index(drop=True)
test_df  = combined[combined['_split'] == 'test'].reset_index(drop=True)

print('\nFinal splits:')
for name, df in [('train', train_df), ('validation', val_df), ('test', test_df)]:
    n_ev = df['event'].sum(); n_ct = (df['event']==0).sum()
    print(f'  {name:12s}: {len(df):5d}  (event={n_ev}, control={n_ct})')

split_counts = pd.DataFrame([
    {'split': name, 'total': len(df), 'event': int(df['event'].sum()),
     'control': int((df['event']==0).sum())}
    for name, df in [('train', train_df), ('validation', val_df), ('test', test_df)]
])
split_counts.to_csv(os.path.join(RESULTS, 'split_counts_cox.csv'), index=False)
print('Saved: split_counts_cox.csv')

# ════════════════════════════════════════════════════════════════════════════
# LOAD FEATURES
# ════════════════════════════════════════════════════════════════════════════
print('\nLoading fractions …')
img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()
frac_cols = [c for c in img_nb.columns if c.startswith('frac_') and c != 'frac_blast']
_frac_tmp = img_nb[['year', 'album_id'] + frac_cols].copy()
frac_arr  = _frac_tmp[frac_cols].values.astype(np.float32)
frac_lookup = {(str(y), str(a)): i
               for i, (y, a) in enumerate(zip(_frac_tmp['year'], _frac_tmp['album_id']))}
del _frac_tmp, img_nb; gc.collect()
N_FRAC = len(frac_cols)
print(f'  frac cols: {N_FRAC} | entries: {len(frac_lookup)} | {mem()}')

print('Building patient index …')
keys   = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'])
ct_yr  = keys['year'].cast(pl.Utf8).to_list()
ct_al  = keys['album_id'].cast(pl.Utf8).to_list()
del keys; gc.collect()
ct_index = {(str(y).strip(), str(a).strip()): i for i,(y,a) in enumerate(zip(ct_yr, ct_al))}
del ct_yr, ct_al; gc.collect()

def make_idx(df):
    return np.array([ct_index.get((str(y).strip(), str(a).strip()), -1)
                     for y, a in zip(df['year'], df['album_id'])])

tr_idx = make_idx(train_df); va_idx = make_idx(val_df); te_idx = make_idx(test_df)

def fill_X(df_list, idx_list, use_clin=True, use_img=True):
    N_CLIN = len(CLINICAL_COLS) if use_clin else 0
    N_IMG  = len(SIG_COLS) if use_img else 0
    N_TOT  = N_CLIN + N_IMG + N_FRAC

    splits = [(df, idx, np.full((len(df), N_TOT), np.nan, dtype=np.float32))
              for df, idx in zip(df_list, idx_list)]

    if use_clin:
        for j, c in enumerate(CLINICAL_COLS):
            for df, _, X in splits:
                if c in df.columns: X[:, j] = df[c].values.astype(np.float32)

    if use_img:
        col_offset = N_CLIN; sig_pos = {c: i for i, c in enumerate(SIG_COLS)}
        for ct in CELL_TYPES:
            ct_cols = sig_by_ct[ct]
            if not ct_cols: continue
            batch = pl.read_parquet(CT_PARQUET, columns=ct_cols).to_numpy().astype(np.float32)
            for _, idx, X in splits:
                v = idx >= 0
                if not v.any(): continue
                rows = np.where(v)[0]
                for k, col in enumerate(ct_cols):
                    X[rows, col_offset + sig_pos[col]] = batch[idx[v], k]
            del batch; gc.collect(); _trim()

    frac_start = N_CLIN + N_IMG
    for df, _, X in splits:
        for row_i, (y, a) in enumerate(zip(df['year'], df['album_id'])):
            key = (str(y).strip(), str(a).strip())
            if key in frac_lookup:
                X[row_i, frac_start:frac_start + N_FRAC] = frac_arr[frac_lookup[key]]

    out = []
    for df, _, X in splits:
        y_bin = df['event'].values.astype(np.float32)
        t     = df['time_to_event'].fillna(1.0).values.astype(np.float32)
        y_cox = np.where(y_bin == 1, t, -t)
        out.append((X, y_bin, y_cox))
    return out

# ════════════════════════════════════════════════════════════════════════════
# TRAINING WRAPPER
# ════════════════════════════════════════════════════════════════════════════
def train_model(use_clin, use_img, title, out_prefix):
    print(f'\n{"="*60}')
    print(f'Model: {title}  {mem()}')
    N_CLIN = len(CLINICAL_COLS) if use_clin else 0
    N_IMG  = len(SIG_COLS) if use_img else 0
    N_TOT  = N_CLIN + N_IMG + N_FRAC
    feat_names = (CLINICAL_COLS if use_clin else []) + \
                 (SIG_COLS if use_img else []) + frac_cols
    print(f'  Features: {N_TOT}  (clin={N_CLIN}, img={N_IMG}, frac={N_FRAC})')

    # Pass 1: X_tr
    print(f'\nPass 1: Filling X_tr …  {mem()}')
    (X_tr, y_tr, y_cox_tr), = fill_X([train_df], [tr_idx], use_clin, use_img)
    print(f'  X_tr: {X_tr.shape}  NaN%: {100*np.isnan(X_tr).mean():.1f}  {mem()}')

    rng_shap = np.random.default_rng(SEED)
    shap_idx = rng_shap.choice(len(X_tr), len(X_tr), replace=False)
    X_shap   = X_tr[shap_idx].copy()

    print('Building DMatrix …')
    Dtr = xgb.DMatrix(X_tr, label=y_cox_tr)
    del X_tr; gc.collect(); _trim()
    print(f'  X_tr freed  {mem()}')

    # Pass 2: X_va
    print(f'\nPass 2: Filling X_va …  {mem()}')
    (X_va, y_va, y_cox_va), = fill_X([val_df], [va_idx], use_clin, use_img)
    Dva = xgb.DMatrix(X_va, label=y_cox_va)
    del X_va; gc.collect(); _trim()
    print(f'  X_va freed  {mem()}')

    # Train
    params = dict(
        objective='survival:cox',
        eval_metric='cox-nloglik',
        grow_policy='lossguide', max_leaves=31, max_depth=0,
        learning_rate=0.02,
        subsample=0.70, colsample_bytree=0.80, colsample_bylevel=0.50,
        min_child_weight=10, gamma=0.5,
        reg_alpha=0.1, reg_lambda=3.0,
        tree_method='hist', seed=SEED, verbosity=0,
    )
    evals_result = {}
    print(f'\nTraining (up to {N_TREES} rounds, ES={ES_ROUNDS}) …  {mem()}')
    model = xgb.train(
        params, Dtr, num_boost_round=N_TREES,
        evals=[(Dva, 'val')],
        early_stopping_rounds=ES_ROUNDS,
        custom_metric=_auroc_metric, maximize=True,
        evals_result=evals_result, verbose_eval=False,
    )
    best_n = model.best_iteration + 1
    print(f'  Best round: {best_n}  '
          f'val cox-nloglik={evals_result["val"]["cox-nloglik"][model.best_iteration]:.4f}  {mem()}')
    del Dtr, Dva; gc.collect(); _trim()

    # Pass 3: inference
    print(f'\nPass 3: Filling X_va + X_te for inference …  {mem()}')
    (X_va, y_va, _), (X_te, y_te, _) = fill_X(
        [val_df, test_df], [va_idx, te_idx], use_clin, use_img)
    te_times = test_df['time_to_event'].fillna(1.0).values

    va_raw   = model.predict(xgb.DMatrix(X_va), iteration_range=(0, best_n))
    te_raw   = model.predict(xgb.DMatrix(X_te), iteration_range=(0, best_n))
    va_probs = va_raw   # raw log-hazard scores
    te_probs = te_raw

    thr   = find_f10_threshold(va_probs, val_df)
    m_val = compute_metrics(y_va, va_probs, thr)
    m_tst = compute_metrics(y_te, te_probs, thr)

    print(f'\nF10 threshold (val, 12% FPR cap): {thr:.4f}')
    print(f'Val  AUROC={m_val["auroc"]:.4f}  F10={m_val["f10"]:.4f}  '
          f'Recall={m_val["recall"]:.4f}  Prec={m_val["prec"]:.4f}')
    print(f'Test AUROC={m_tst["auroc"]:.4f}  F10={m_tst["f10"]:.4f}  '
          f'Recall={m_tst["recall"]:.4f}  Prec={m_tst["prec"]:.4f}')

    # Overall confusion matrix
    draw_cm(title, m_tst['tp'], m_tst['fp'], m_tst['fn'], m_tst['tn'],
            os.path.join(RESULTS, f'cm_xgb_cox_sens_{out_prefix}.png'))

    # Time-stratified CMs (lenient labels: event within 5y = positive)
    # Pre-compute has_5y and yp ONCE so TP/FN are identical for every horizon.
    _e_te   = test_df['event'].values.astype(float)
    _tte_te = test_df['time_to_event'].values.astype(float)
    _has_5y = (_e_te == 1) & (_tte_te <= DAYS_5Y)
    _yp_te  = te_probs >= thr
    print(f'\nTime-stratified CMs …  (TP={int((_yp_te & _has_5y).sum())}  '
          f'FN={int((~_yp_te & _has_5y).sum())}  fixed across all horizons)')
    for yr, days in YEAR_CUTOFFS:
        png = os.path.join(RESULTS, f'cm_xgb_cox_sens_{out_prefix}_{yr}y.png')
        draw_time_cm(te_probs, _has_5y, _yp_te, yr, days, _tte_te,
                     f'{title} (Sensitivity)', png)

    # SHAP
    plot_shap_importance(model, feat_names, X_shap, title,
                         os.path.join(RESULTS, f'feat_importance_xgb_cox_sens_{out_prefix}.png'),
                         top_n=25)

    # Save probs
    np.save(os.path.join(RESULTS, f'xgb_cox_sens_{out_prefix}_val_probs.npy'),  va_probs)
    np.save(os.path.join(RESULTS, f'xgb_cox_sens_{out_prefix}_test_probs.npy'), te_probs)
    model.save_model(os.path.join(RESULTS, f'xgb_cox_sens_{out_prefix}.json'))

    # Predictions CSV
    val_meta = val_df[['year', 'album_id']].copy(); val_meta['split'] = 'validation'
    tst_meta = test_df[['year', 'album_id']].copy(); tst_meta['split'] = 'test'
    for meta, y, prb in [(val_meta, y_va, va_probs), (tst_meta, y_te, te_probs)]:
        meta['true_label'] = y.astype(int)
        meta['prob']       = prb.round(6)
        meta['pred']       = (prb >= thr).astype(int)
    pd.concat([val_meta, tst_meta], ignore_index=True).to_csv(
        os.path.join(RESULTS, f'xgb_cox_sens_{out_prefix}_predictions.csv'), index=False)

    del X_va, X_te, X_shap; gc.collect(); _trim()
    return {'model': title, 'val': m_val, 'test': m_tst, 'threshold': thr}

# ════════════════════════════════════════════════════════════════════════════
# RUN
# ════════════════════════════════════════════════════════════════════════════
all_results = []

r = train_model(use_clin=True, use_img=False,
                title='Cox-XGBoost Sensitivity — Clinical',
                out_prefix='clinical')
all_results.append(r)

r = train_model(use_clin=False, use_img=True,
                title='Cox-XGBoost Sensitivity — Morphology',
                out_prefix='morphology')
all_results.append(r)

r = train_model(use_clin=True, use_img=True,
                title='Cox-XGBoost Sensitivity — All',
                out_prefix='all')
all_results.append(r)

# ── Performance summary ────────────────────────────────────────────────────────
COL_ORDER = ['model', 'split', 'tp', 'fp', 'tn', 'fn', 'auroc', 'prauc',
             'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']
rows = []
for r in all_results:
    rows.append({'model': r['model'], 'split': 'validation', **r['val']})
    rows.append({'model': r['model'], 'split': 'test',       **r['test']})

df_out = pd.DataFrame(rows)[COL_ORDER]
for c in ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']:
    df_out[c] = df_out[c].round(4)

out_csv = os.path.join(RESULTS, 'xgboost_cox_sensitivity_performance.csv')
df_out.to_csv(out_csv, index=False)
print(f'\n\nPerformance summary saved to {out_csv}:')
print(df_out.to_string(index=False))
print('\nDone.')
