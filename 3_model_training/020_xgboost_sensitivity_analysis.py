#!/usr/bin/env python3
"""
020_xgboost_sensitivity_analysis.py
=====================================
Sensitivity analysis: XGBoost celltype models with a corrected event split.

Problem addressed
-----------------
Samples with time_to_event < 60 days AND event = 1 currently exist only in
the training set. This introduces a potential bias because those patients
present very early in follow-up and differ systematically from the rest.

Strategy
--------
1. Load all three splits (train / validation / test) and concatenate.
2. Drop every sample where event = 1 AND time_to_event < 60 days.
3. Re-assign the remaining event = 1 cases randomly: 60% train, 20% val,
   20% test (stratified random split, seed=42).
4. Event = 0 (control) patients keep their original split assignment.
5. Train the same three XGBoost models as 015_xgboost_celltype_model_training.py
   (Clinical / Morphology / All) on the resulting splits.

Outputs → results/xgboost_sensitivity/
    cm_xgb_sens_{clinical,morphology,all}.png
    feat_importance_xgb_sens_{clinical,morphology,all}.png
    xgb_sens_{clinical,morphology,all}.json
    xgb_sens_{clinical,morphology,all}_val_probs.npy
    xgb_sens_{clinical,morphology,all}_test_probs.npy
    xgb_sens_{clinical,morphology,all}_predictions.csv
    xgboost_sensitivity_performance.csv
    split_counts.csv      (number of event / control per split after filtering)

Usage (from project root):
    python scripts/remote/030_xgboost_sensitivity_analysis.py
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
RESULTS = os.path.join(BASE, 'results', 'xgboost_sensitivity')
os.makedirs(RESULTS, exist_ok=True)

try:
    _libc = ctypes.CDLL('libc.so.6')
    def _trim(): _libc.malloc_trim(0)
except Exception:
    def _trim(): pass

import psutil
def mem():
    return f'avail={psutil.virtual_memory().available//1024//1024}MB'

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
    'frac_giant_platelet':          'Giant platelet (%, image)',
    'frac_segmented_neutrophil':    'Segm Neutrophil (%, image)',
}

BETA2 = 10; N_TREES = 2000; ES_ROUNDS = 50; SEED = 42; SHAP_SAMPLE = 2000


EARLY_EVENT_DAYS = 60   # threshold: event=1 AND time < this → excluded

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')

# ── Load selected imaging features ────────────────────────────────────────────
print('Loading selected imaging features …')
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f'  Selected features: {len(SIG_COLS)}')

sig_by_ct = {ct: [c for c in SIG_COLS if f'_{ct}_' in c] for ct in CELL_TYPES}
for ct, cols in sig_by_ct.items():
    print(f'  {ct}: {len(cols)} features')

# ── Metrics ───────────────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2)*tp + b2*fn + fp
    return (1 + b2)*tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(.005, .995, n):
        yp = y_score >= t
        tp = int((yp & (y_true == 1)).sum()); fp = int((yp & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0: continue
        v = _f_beta(tp, fp, fn)
        if v > best_f: best_f, best_t = v, t
    return best_t

def compute_metrics(y_true, y_score, thr):
    yp = (y_score >= thr).astype(int)
    tp = int(((yp == 1) & (y_true == 1)).sum()); fp = int(((yp == 1) & (y_true == 0)).sum())
    fn = int(((yp == 0) & (y_true == 1)).sum()); tn = int(((yp == 0) & (y_true == 0)).sum())
    prec = tp/(tp+fp) if tp+fp > 0 else 0.0; rec = tp/(tp+fn) if tp+fn > 0 else 0.0
    npv  = tn/(tn+fn) if tn+fn > 0 else 0.0; f1  = 2*prec*rec/(prec+rec+1e-9)
    auroc = float(roc_auc_score(y_true, y_score))
    pc, rc, _ = precision_recall_curve(y_true, y_score)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, auroc=auroc, prauc=float(auc(rc, pc)),
                f1=f1, f10=_f_beta(tp, fp, fn), prec=prec, recall=rec, npv=npv, ppv=prec)

# ── Confusion matrix ──────────────────────────────────────────────────────────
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
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight')

    plt.close()

def plot_shap_importance(model, feat_names, X_shap, title, out_path, top_n=25):
    print(f'  Computing SHAP on {len(X_shap)} patients …')
    Ds = xgb.DMatrix(X_shap)
    sf = model.predict(Ds, pred_contribs=True,
                       iteration_range=(0, model.best_iteration+1))
    sv = sf[:, :-1]; mean_abs = np.abs(sv).mean(axis=0)
    r_dir = np.zeros(sv.shape[1])
    for j in range(sv.shape[1]):
        fv, s2 = X_shap[:, j], sv[:, j]; mask = ~np.isnan(fv)
        if mask.sum() >= 2 and fv[mask].std() > 1e-9:
            r_dir[j] = float(np.corrcoef(fv[mask], s2[mask])[0, 1])
    idx = np.argsort(mean_abs)[-top_n:]
    top_abs   = mean_abs[idx]
    top_names = [DISPLAY_NAMES.get(feat_names[i], feat_names[i]) for i in idx]
    colours   = ['#e05c2b' if r_dir[i] >= 0 else '#4472c4' for i in idx]
    fig, ax = plt.subplots(figsize=(10, max(5, top_n*.32)))
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    ax.barh(range(len(top_abs)), top_abs, color=colours, edgecolor='none')
    ax.set_yticks(range(len(top_abs))); ax.set_yticklabels(top_names, fontsize=8)
    ax.set_xlabel('Mean |SHAP value| (log-odds)', fontsize=11, fontweight='bold')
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


# ════════════════════════════════════════════════════════════════════════════
# BUILD FILTERED SPLITS
# ════════════════════════════════════════════════════════════════════════════

def load_clin(fname, split_label):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    df['_orig_split'] = split_label
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    df['event']         = df['event'].fillna(0).astype(int)
    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce')
    return df

print('\n=== Building filtered splits ===')
print(f'  Exclusion rule: event=1 AND time_to_event < {EARLY_EVENT_DAYS} days\n')

all_df = pd.concat([
    load_clin('training_set_clinical.csv',   'train'),
    load_clin('validation_set_clinical.csv', 'validation'),
    load_clin('test_set_clinical.csv',       'test'),
], ignore_index=True)

print(f'Total samples before filter: {len(all_df)}  '
      f'(event=1: {all_df["event"].sum()}, event=0: {(all_df["event"]==0).sum()})')

# Identify early events
early_mask  = (all_df['event'] == 1) & (all_df['time_to_event'] < EARLY_EVENT_DAYS)
n_excluded  = early_mask.sum()
print(f'Excluded (event=1 & time<{EARLY_EVENT_DAYS}d): {n_excluded}')

all_df = all_df[~early_mask].reset_index(drop=True)
print(f'Remaining: {len(all_df)}  '
      f'(event=1: {all_df["event"].sum()}, event=0: {(all_df["event"]==0).sum()})')

# Controls keep their original split
ctrl_df  = all_df[all_df['event'] == 0].copy()

# Event=1 patients → random 60/20/20
event_df = all_df[all_df['event'] == 1].copy().reset_index(drop=True)
rng_split = np.random.default_rng(SEED)
shuffled  = rng_split.permutation(len(event_df))
n_total   = len(event_df)
n_tr      = int(np.round(n_total * 0.60))
n_va      = int(np.round(n_total * 0.20))
# remaining → test (handles rounding remainders)
tr_idx_ev = shuffled[:n_tr]
va_idx_ev = shuffled[n_tr:n_tr + n_va]
te_idx_ev = shuffled[n_tr + n_va:]

event_df['_split'] = ''
event_df.loc[tr_idx_ev, '_split'] = 'train'
event_df.loc[va_idx_ev, '_split'] = 'validation'
event_df.loc[te_idx_ev, '_split'] = 'test'

ctrl_df  = ctrl_df.copy()
ctrl_df['_split'] = ctrl_df['_orig_split']

combined = pd.concat([ctrl_df, event_df], ignore_index=True)

train_df = combined[combined['_split'] == 'train'].reset_index(drop=True)
val_df   = combined[combined['_split'] == 'validation'].reset_index(drop=True)
test_df  = combined[combined['_split'] == 'test'].reset_index(drop=True)

print(f'\nFinal splits:')
for name, df in [('train', train_df), ('validation', val_df), ('test', test_df)]:
    n_ev = df['event'].sum(); n_ct = (df['event']==0).sum()
    print(f'  {name:12s}: {len(df):5d}  (event={n_ev}, control={n_ct})')

# Save split counts for reference
split_counts = pd.DataFrame([
    {'split': name, 'total': len(df), 'event': int(df['event'].sum()),
     'control': int((df['event']==0).sum())}
    for name, df in [('train', train_df), ('validation', val_df), ('test', test_df)]
])
split_counts.to_csv(os.path.join(RESULTS, 'split_counts.csv'), index=False)
print(f'\nSaved: split_counts.csv')

# ════════════════════════════════════════════════════════════════════════════
# LOAD FEATURES
# ════════════════════════════════════════════════════════════════════════════

# ── Fractions ─────────────────────────────────────────────────────────────────
print('\nLoading fractions …')
img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()
frac_cols = [c for c in img_nb.columns if c.startswith('frac_') and c != 'frac_blast']
_frac_tmp = img_nb[['year', 'album_id'] + frac_cols].copy()
_frac_tmp['year']     = _frac_tmp['year'].astype(str).str.strip()
_frac_tmp['album_id'] = _frac_tmp['album_id'].astype(str).str.strip()
frac_arr    = _frac_tmp[frac_cols].values.astype(np.float32)
frac_lookup = {(str(y), str(a)): i
               for i, (y, a) in enumerate(zip(_frac_tmp['year'], _frac_tmp['album_id']))}
del _frac_tmp, img_nb; gc.collect()
N_FRAC = len(frac_cols)
print(f'  frac cols: {N_FRAC} | entries: {len(frac_lookup)} | {mem()}')

# ── Patient index from CT parquet ─────────────────────────────────────────────
print('Building patient index …')
keys   = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'])
ct_yr  = keys['year'].cast(pl.Utf8).to_list()
ct_al  = keys['album_id'].cast(pl.Utf8).to_list()
del keys; gc.collect()
ct_index = {(str(y).strip(), str(a).strip()): i
            for i, (y, a) in enumerate(zip(ct_yr, ct_al))}
del ct_yr, ct_al; gc.collect()

def make_idx(df):
    return np.array([ct_index.get((str(y).strip(), str(a).strip()), -1)
                     for y, a in zip(df['year'], df['album_id'])])

tr_idx = make_idx(train_df)
va_idx = make_idx(val_df)
te_idx = make_idx(test_df)


# ── fill_X ────────────────────────────────────────────────────────────────────
def fill_X(df_list, idx_list, use_clin=True, use_img=True):
    N_CLIN_USED = len(CLINICAL_COLS) if use_clin else 0
    N_IMG_USED  = len(SIG_COLS) if use_img else 0
    N_TOTAL     = N_CLIN_USED + N_IMG_USED + N_FRAC

    splits = [(df, idx, np.full((len(df), N_TOTAL), np.nan, dtype=np.float32))
              for df, idx in zip(df_list, idx_list)]

    if use_clin:
        for j, c in enumerate(CLINICAL_COLS):
            for df, _, X in splits:
                if c in df.columns:
                    X[:, j] = df[c].values.astype(np.float32)

    if use_img:
        col_offset = N_CLIN_USED
        sig_pos = {c: i for i, c in enumerate(SIG_COLS)}
        for ct in CELL_TYPES:
            ct_cols = sig_by_ct[ct]
            if not ct_cols:
                continue
            batch = pl.read_parquet(CT_PARQUET, columns=ct_cols).to_numpy().astype(np.float32)
            for _, idx, X in splits:
                v = idx >= 0
                if not v.any():
                    continue
                rows = np.where(v)[0]
                for k, col in enumerate(ct_cols):
                    X[rows, col_offset + sig_pos[col]] = batch[idx[v], k]
            del batch; gc.collect(); _trim()

    frac_start = N_CLIN_USED + N_IMG_USED
    for df, _, X in splits:
        for row_i, (y, a) in enumerate(zip(df['year'], df['album_id'])):
            key = (str(y).strip(), str(a).strip())
            if key in frac_lookup:
                X[row_i, frac_start:frac_start + N_FRAC] = frac_arr[frac_lookup[key]]

    results = []
    for df, _, X in splits:
        y_lab = df['event'].values.astype(np.float32) if 'event' in df.columns \
                else np.zeros(len(df), dtype=np.float32)
        results.append((X, y_lab))
    return results


# ════════════════════════════════════════════════════════════════════════════
# TRAINING WRAPPER
# ════════════════════════════════════════════════════════════════════════════

def train_model(use_clin, use_img, title, out_prefix):
    print(f'\n{"="*60}')
    print(f'Model: {title}  {mem()}')
    N_CLIN_USED = len(CLINICAL_COLS) if use_clin else 0
    N_IMG_USED  = len(SIG_COLS) if use_img else 0
    N_TOTAL     = N_CLIN_USED + N_IMG_USED + N_FRAC
    feat_names  = (CLINICAL_COLS if use_clin else []) + \
                  (SIG_COLS if use_img else []) + frac_cols
    print(f'  Features: {N_TOTAL}  (clin={N_CLIN_USED}, img={N_IMG_USED}, frac={N_FRAC})')

    # Pass 1: X_tr
    print(f'\nPass 1: Filling X_tr …  {mem()}')
    (X_tr, y_tr), = fill_X([train_df], [tr_idx], use_clin=use_clin, use_img=use_img)
    print(f'  X_tr: {X_tr.shape}  NaN%: {100*np.isnan(X_tr).mean():.1f}  {mem()}')

    rng_shap = np.random.default_rng(SEED)
    shap_idx = rng_shap.choice(len(X_tr), len(X_tr), replace=False)
    X_shap   = X_tr[shap_idx].copy()

    pos_rate = float(y_tr.mean())
    spw      = max(1., 2.0 * (1 - pos_rate) / max(pos_rate, 1e-9))
    print(f'  pos_rate: {pos_rate:.4f}  scale_pos_weight (F10-weighted): {spw:.1f}')

    print('Building QuantileDMatrix(max_bin=255) …')
    Dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=255)
    del X_tr; gc.collect(); _trim()
    print(f'  X_tr freed  {mem()}')

    # Pass 2: X_va
    print(f'\nPass 2: Filling X_va …  {mem()}')
    (X_va, y_va), = fill_X([val_df], [va_idx], use_clin=use_clin, use_img=use_img)
    print(f'  X_va: {X_va.shape}  {mem()}')
    Dva = xgb.QuantileDMatrix(X_va, label=y_va, max_bin=255, ref=Dtr)
    del X_va; gc.collect(); _trim()
    print(f'  X_va freed  {mem()}')

    # Train
    params = dict(
        objective='binary:logistic',
        eval_metric='aucpr',
        grow_policy='lossguide', max_leaves=31, max_depth=0,
        learning_rate=0.02,
        subsample=0.70, colsample_bytree=0.80, colsample_bylevel=0.50,
        min_child_weight=10, gamma=0.5,
        reg_alpha=0.1, reg_lambda=3.0,
        scale_pos_weight=spw,
        tree_method='hist', max_bin=255, seed=SEED, verbosity=0,
    )
    evals_result = {}
    print(f'\nTraining (up to {N_TREES} rounds, ES={ES_ROUNDS}) …  {mem()}')
    model = xgb.train(params, Dtr, num_boost_round=N_TREES,
                      evals=[(Dtr, 'train'), (Dva, 'val')],
                      early_stopping_rounds=ES_ROUNDS,
                      evals_result=evals_result, verbose_eval=False)
    best_n = model.best_iteration + 1
    print(f'  Best round: {best_n}  '
          f'val AUCPR={evals_result["val"]["aucpr"][model.best_iteration]:.4f}  {mem()}')
    del Dtr, Dva; gc.collect(); _trim()

    # Pass 3: inference on val + test
    print(f'\nPass 3: Filling X_va + X_te for inference …  {mem()}')
    (X_va, y_va), (X_te, y_te) = fill_X(
        [val_df, test_df], [va_idx, te_idx], use_clin=use_clin, use_img=use_img)
    print(f'  X_va: {X_va.shape}, X_te: {X_te.shape}  {mem()}')

    va_probs = model.predict(xgb.DMatrix(X_va), iteration_range=(0, best_n))
    te_probs = model.predict(xgb.DMatrix(X_te), iteration_range=(0, best_n))

    thr   = find_f10_threshold(y_va, va_probs)
    m_val = compute_metrics(y_va, va_probs, thr)
    m_tst = compute_metrics(y_te, te_probs, thr)

    print(f'\nF10 threshold (val): {thr:.4f}')
    print(f'Val   AUROC={m_val["auroc"]:.4f}  F10={m_val["f10"]:.4f}  '
          f'Recall={m_val["recall"]:.4f}  Prec={m_val["prec"]:.4f}')
    print(f'Test  AUROC={m_tst["auroc"]:.4f}  F10={m_tst["f10"]:.4f}  '
          f'Recall={m_tst["recall"]:.4f}  Prec={m_tst["prec"]:.4f}')

    # Save outputs
    draw_cm(title, m_tst['tp'], m_tst['fp'], m_tst['fn'], m_tst['tn'],
            os.path.join(RESULTS, f'cm_xgb_sens_{out_prefix}.png'))
    plot_shap_importance(model, feat_names, X_shap, title,
                         os.path.join(RESULTS, f'feat_importance_xgb_sens_{out_prefix}.png'),
                         top_n=25)
    model.save_model(os.path.join(RESULTS, f'xgb_sens_{out_prefix}.json'))
    np.save(os.path.join(RESULTS, f'xgb_sens_{out_prefix}_val_probs.npy'),  va_probs)
    np.save(os.path.join(RESULTS, f'xgb_sens_{out_prefix}_test_probs.npy'), te_probs)

    val_meta = val_df[['year', 'album_id']].copy(); val_meta['split'] = 'validation'
    tst_meta = test_df[['year', 'album_id']].copy(); tst_meta['split'] = 'test'
    for meta, y_arr, prb in [(val_meta, y_va, va_probs), (tst_meta, y_te, te_probs)]:
        meta['true_label'] = y_arr.astype(int)
        meta['prob']       = prb.round(6)
        meta['pred']       = (prb >= thr).astype(int)
    pred_df = pd.concat([val_meta, tst_meta], ignore_index=True)
    pred_df.to_csv(os.path.join(RESULTS, f'xgb_sens_{out_prefix}_predictions.csv'),
                   index=False)
    print(f'  Predictions: {len(pred_df)} rows')

    del X_va, X_te, X_shap; gc.collect(); _trim()
    return {'model': title, 'val': m_val, 'test': m_tst, 'threshold': thr}


# ════════════════════════════════════════════════════════════════════════════
# RUN ALL THREE MODELS
# ════════════════════════════════════════════════════════════════════════════

all_results = []

r = train_model(use_clin=True,  use_img=False,
                title='XGBoost Sensitivity — Clinical Only',
                out_prefix='clinical')
all_results.append(r)

r = train_model(use_clin=False, use_img=True,
                title='XGBoost Sensitivity — Morphology (p95/p05, age-adj.)',
                out_prefix='morphology')
all_results.append(r)

r = train_model(use_clin=True,  use_img=True,
                title='XGBoost Sensitivity — All (Clinical + Morphology)',
                out_prefix='all')
all_results.append(r)


# ── Performance summary ───────────────────────────────────────────────────────
COL_ORDER = ['model', 'split', 'tp', 'fp', 'tn', 'fn', 'auroc', 'prauc',
             'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']
rows = []
for r in all_results:
    rows.append({'model': r['model'], 'split': 'validation', **r['val']})
    rows.append({'model': r['model'], 'split': 'test',       **r['test']})

df_out = pd.DataFrame(rows)[COL_ORDER]
for c in ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']:
    df_out[c] = df_out[c].round(4)

out_csv = os.path.join(RESULTS, 'xgboost_sensitivity_performance.csv')
df_out.to_csv(out_csv, index=False)
print(f'\n\nPerformance summary (saved to {out_csv}):')
print(df_out.to_string(index=False))

# ── Comparison barplots (test set) ────────────────────────────────────────────
_metrics_cfg = [
    ('prec',   'Precision',   'tab:blue'),
    ('recall', 'Sensitivity', 'tab:orange'),
    ('auroc',  'AUROC',       'tab:green'),
    ('prauc',  'PRAUC',       'tab:red'),
]
_test_rows   = df_out[df_out['split'] == 'test'].reset_index(drop=True)
_model_names = [r['model'] for r in all_results]
_short_names = ['Clinical', 'Morphology', 'All']

for metric_key, metric_label, color in _metrics_cfg:
    vals = [_test_rows.loc[_test_rows['model'] == m, metric_key].values[0]
            for m in _model_names]
    fig_bp, ax_bp = plt.subplots(figsize=(5, 4))
    bars = ax_bp.bar(_short_names, vals, color=color, edgecolor='black', width=0.5)
    ax_bp.set_ylim(0, 1.05)
    ax_bp.set_ylabel(metric_label, fontsize=12)
    ax_bp.set_title(f'XGBoost Sensitivity — {metric_label} (Test Set)', fontsize=11)
    ax_bp.axhline(0.5, color='grey', linestyle='--', linewidth=0.8, alpha=0.6)
    for bar, val in zip(bars, vals):
        ax_bp.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    ax_bp.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    fig_bp.savefig(os.path.join(RESULTS, f'barplot_test_{metric_key}_xgb_sens.png'), dpi=600, bbox_inches='tight')
    fig_bp.savefig(os.path.join(RESULTS, f'barplot_test_{metric_key}_xgb_sens.svg'), bbox_inches='tight')

    plt.close(fig_bp)
    print(f'Saved barplot: barplot_test_{metric_key}_xgb_sens.png')

print('\nDone.')
