"""
010_xgboost_cox_celltype_ablation_topk.py
===========================================
Feature-budget ablation for XGBoost Cox (survival:cox objective) using the
same per-cell-type p95/p05 imaging features as 015_xgboost_celltype_model_training.py.

Tests TOP_KS = [100, 500, 1000, 2000, 3000] age-adjusted imaging features.
For each K three models are trained:
  • Clinical   : 18 clinical + fracs  (K-independent, trained once)
  • Morphology : top-K imaging + fracs
  • All        : clinical + top-K imaging + fracs

Feature ranking loaded from data/imaging_feature_pvalues.csv (produced by
005_xgboost_celltype_feature_selection.py).

XGBoost Cox label encoding:
  +time_to_event → event  (event == 1)
  -time_to_event → censored (event == 0)

Evaluation:
  • AUROC / F10 on val-set normalised scores
  • Time-stratified confusion matrices at 1 / 2 / 3 / 5 years (test set)
  • Future converters (TTE > cutoff) counted as controls at that horizon

Output → results/xgboost_cox/
    xgboost_cox_topk_ablation.csv
    barplot_cox_topk_{f10,auroc}.png
    cm_xgb_cox_topk_{K}_{clinical,morphology,all}_{1,2,3,5}y.png
"""

import os, warnings, gc, ctypes, sys, json
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
TOP_KS      = [100, 500, 1000, 2000, 3000]
BETA2       = 10
N_TREES     = 2000
ES_ROUNDS   = 50
SEED        = 42
YEAR_CUTOFFS = [(1, 365), (2, 730), (3, 1095), (5, 1825)]

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
CELL_TYPES = [
    'BAND_NEUTROPHIL', 'BASOPHIL', 'EOSINOPHIL', 'ERYTHROBLAST',
    'GIANT_PLATELET', 'LYMPHOCYTE', 'METAMYELOCYTE', 'MONOCYTE',
    'MYELOCYTE', 'PLASMA_CELL', 'PLATELET_AGGREGATION', 'SEGMENTED_NEUTROPHIL',
]

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')

# ── Load pre-ranked feature list ───────────────────────────────────────────────
_pval_path = os.path.join(DATA, 'imaging_feature_pvalues.csv')
if not os.path.exists(_pval_path):
    raise FileNotFoundError(
        f"{_pval_path} not found.\n"
        "Run 005_xgboost_celltype_feature_selection.py first."
    )
print('Loading pre-ranked feature scores …')
pval_df = pd.read_csv(_pval_path).sort_values('norm_score', ascending=False).reset_index(drop=True)
print(f'  Total ranked features: {len(pval_df)}')

# ── Metrics ────────────────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(y_score.min(), y_score.max(), n):
        yp = y_score >= t
        tp = int((yp & (y_true == 1)).sum())
        fp = int((yp & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0: continue
        v = _f_beta(tp, fp, fn)
        if v > best_f: best_f, best_t = v, t
    return best_t

def compute_metrics(y_true, y_score, thr):
    yp  = (y_score >= thr).astype(int)
    tp  = int(((yp == 1) & (y_true == 1)).sum())
    fp  = int(((yp == 1) & (y_true == 0)).sum())
    fn  = int(((yp == 0) & (y_true == 1)).sum())
    tn  = int(((yp == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec  = tp / (tp + fn) if tp + fn > 0 else 0.0
    pc, rc, _ = precision_recall_curve(y_true, y_score)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                auroc=float(roc_auc_score(y_true, y_score)),
                prauc=float(auc(rc, pc)),
                f10=_f_beta(tp, fp, fn), f1=2*prec*rec/(prec+rec+1e-9),
                prec=prec, recall=rec, npv=tn/(tn+fn) if tn+fn>0 else 0.0)

# Raw log-hazard scores used directly — no min-max normalisation needed.

# ── Data loading ───────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    if 'time_to_event' in df.columns:
        df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce').clip(lower=1.0)
    return df

print('\nLoading clinical CSVs …')
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')
for df, n in [(train_df, 'Train'), (val_df, 'Val'), (test_df, 'Test')]:
    print(f'  {n}: {len(df)} | pos={int(df["event"].sum())}')

print('Loading fractions …')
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
print(f'  frac cols: {N_FRAC} | lookup entries: {len(frac_lookup)}  {mem()}')

print('Building patient index …')
keys   = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'])
ct_yr  = keys['year'].cast(pl.Utf8).to_list()
ct_al  = keys['album_id'].cast(pl.Utf8).to_list()
del keys; gc.collect()
ct_index = {(str(y).strip(), str(a).strip()): i for i, (y, a) in enumerate(zip(ct_yr, ct_al))}
del ct_yr, ct_al; gc.collect()

def make_idx(df):
    return np.array([ct_index.get((str(y).strip(), str(a).strip()), -1)
                     for y, a in zip(df['year'], df['album_id'])])

tr_idx = make_idx(train_df)
va_idx = make_idx(val_df)
te_idx = make_idx(test_df)

# ── Feature matrix builder ─────────────────────────────────────────────────────
def fill_X(df_list, idx_list, sig_cols, use_clin=True, use_img=True):
    N_CLIN = len(CLINICAL_COLS) if use_clin else 0
    N_IMG  = len(sig_cols) if use_img else 0
    N_TOT  = N_CLIN + N_IMG + N_FRAC

    splits = [(df, idx, np.full((len(df), N_TOT), np.nan, dtype=np.float32))
              for df, idx in zip(df_list, idx_list)]

    if use_clin:
        for j, c in enumerate(CLINICAL_COLS):
            for df, _, X in splits:
                if c in df.columns: X[:, j] = df[c].values.astype(np.float32)

    if use_img and sig_cols:
        col_offset = N_CLIN
        sig_pos    = {c: i for i, c in enumerate(sig_cols)}
        sig_by_ct  = {ct: [c for c in sig_cols if f'_{ct}_' in c] for ct in CELL_TYPES}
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

# ── Custom AUROC metric for early stopping ─────────────────────────────────────
def _auroc_metric(predt, dtrain):
    labels_cox = dtrain.get_label()
    y_bin = (labels_cox > 0).astype(int)
    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return 'auroc', 0.5
    return 'auroc', float(roc_auc_score(y_bin, predt))

# ── Time-stratified confusion matrix ──────────────────────────────────────────
def draw_time_cm(scores, labels, times, thr, year, days, title, out_path):
    """Positive = event within ≤ days; negative = everyone else
    (future converters with TTE > days count as controls at this horizon)."""
    y  = ((labels == 1) & (times <= days)).astype(int)
    s  = scores
    if y.sum() == 0 or y.sum() == len(y):
        print(f'  [{year}y] no label variation — skipping')
        return None
    yp = (s >= thr).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum()); tn = int(((yp == 0) & (y == 0)).sum())
    _auroc = float(roc_auc_score(y, s))
    n_pos = tp + fn; n_neg = fp + tn
    vals   = np.array([[fn/max(n_pos,1), tp/max(n_pos,1)],
                       [tn/max(n_neg,1), fp/max(n_neg,1)]])
    counts = np.array([[fn, tp], [tn, fp]])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.imshow(vals, cmap='Blues', vmin=0, vmax=1, aspect='equal')
    for r in range(2):
        for c in range(2):
            v = vals[r,c]; cnt = counts[r,c]; tc = 'white' if v>0.5 else 'black'
            ax.text(c, r-0.10, f'{v*100:.1f}%', ha='center', va='center',
                    fontsize=18, fontweight='bold', color=tc)
            ax.text(c, r+0.20, f'N={cnt}', ha='center', va='center',
                    fontsize=12, color=tc, alpha=0.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Negative','Positive'], fontsize=12)
    ax.set_yticks([0,1]); ax.set_yticklabels(['Positive','Negative'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=13, labelpad=10)
    ax.set_ylabel('Class',     fontsize=13, labelpad=10)
    ax.set_title(f'{title} — ≤{year}y\nAUROC={_auroc:.4f} | N={len(y)} (pos={int(y.sum())})',
                 fontsize=11, pad=10)
    ax.grid(False); plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight'); plt.close()
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight'); plt.close()

    print(f'  [{year}y] AUROC={_auroc:.4f} | TP={tp} FP={fp} FN={fn} TN={tn}')
    return dict(year=year, cutoff_days=days, auroc=_auroc,
                tp=tp, fp=fp, fn=fn, tn=tn, n_eligible=len(y), n_pos=int(y.sum()))

# ── Training function ──────────────────────────────────────────────────────────
def train_model(sig_cols, use_clin, use_img, label):
    N_CLIN = len(CLINICAL_COLS) if use_clin else 0
    N_IMG  = len(sig_cols) if use_img else 0
    print(f'  [{label}] features: clin={N_CLIN} img={N_IMG} frac={N_FRAC}  {mem()}')

    # Pass 1: build training DMatrix
    (X_tr, y_tr, y_cox_tr), = fill_X([train_df], [tr_idx], sig_cols, use_clin, use_img)
    Dtr = xgb.DMatrix(X_tr, label=y_cox_tr)
    del X_tr; gc.collect(); _trim()

    # Pass 2: validation DMatrix
    (X_va, y_va, y_cox_va), = fill_X([val_df], [va_idx], sig_cols, use_clin, use_img)
    Dva = xgb.DMatrix(X_va, label=y_cox_va)
    del X_va; gc.collect(); _trim()

    params = dict(
        objective='survival:cox',
        eval_metric='cox-nloglik',
        tree_method='hist',
        grow_policy='lossguide', max_leaves=31, max_depth=0,
        learning_rate=0.02,
        subsample=0.70, colsample_bytree=0.80, colsample_bylevel=0.50,
        min_child_weight=10, gamma=0.5,
        reg_alpha=0.1, reg_lambda=3.0,
        seed=SEED, verbosity=0,
    )
    er = {}
    model = xgb.train(
        params, Dtr, num_boost_round=N_TREES,
        evals=[(Dva, 'val')],
        early_stopping_rounds=ES_ROUNDS,
        custom_metric=_auroc_metric, maximize=True,
        evals_result=er, verbose_eval=False,
    )
    best_n = model.best_iteration + 1
    print(f'    best_round={best_n}  val_cox-nloglik={er["val"]["cox-nloglik"][model.best_iteration]:.4f}  {mem()}')
    del Dtr, Dva; gc.collect(); _trim()

    # Pass 3: inference
    (X_va, y_va, _), (X_te, y_te, _) = fill_X(
        [val_df, test_df], [va_idx, te_idx], sig_cols, use_clin, use_img)
    te_times = test_df['time_to_event'].fillna(1.0).values

    va_raw = model.predict(xgb.DMatrix(X_va), iteration_range=(0, best_n))
    te_raw = model.predict(xgb.DMatrix(X_te), iteration_range=(0, best_n))
    va_probs = va_raw   # raw log-hazard scores
    te_probs = te_raw

    thr    = find_f10_threshold(y_va, va_probs)
    m_val  = compute_metrics(y_va, va_probs, thr)
    m_test = compute_metrics(y_te, te_probs, thr)
    del X_va, X_te; gc.collect(); _trim()

    return m_val, m_test, thr, te_probs, y_te, te_times

# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
all_rows = []
COL_ORDER = ['top_k', 'model', 'split', 'tp', 'fp', 'tn', 'fn',
             'auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv']

# ── Clinical (K-independent) ──────────────────────────────────────────────────
print('\n' + '='*60)
print('Training CLINICAL model (K-independent, Cox) …')
m_val_clin, m_test_clin, thr_clin, te_probs_clin, y_te_clin, te_times_clin = \
    train_model([], True, False, 'clinical')
for k in TOP_KS:
    all_rows.append({'top_k': k, 'model': 'clinical', 'split': 'validation', **m_val_clin})
    all_rows.append({'top_k': k, 'model': 'clinical', 'split': 'test',       **m_test_clin})
print(f'  Val  AUROC={m_val_clin["auroc"]:.4f}  F10={m_val_clin["f10"]:.4f}  Recall={m_val_clin["recall"]:.4f}')
print(f'  Test AUROC={m_test_clin["auroc"]:.4f}  F10={m_test_clin["f10"]:.4f}  Recall={m_test_clin["recall"]:.4f}')

# Time-stratified CMs for clinical
for yr, days in YEAR_CUTOFFS:
    png = os.path.join(RESULTS, f'cm_xgb_cox_topk_clin_{yr}y.png')
    draw_time_cm(te_probs_clin, y_te_clin, te_times_clin, thr_clin,
                 yr, days, 'Cox-XGBoost Clinical', png)

# ── Loop over K ───────────────────────────────────────────────────────────────
for k in TOP_KS:
    print(f'\n{"="*60}')
    print(f'TOP_K = {k}  {mem()}')
    top_cols = pval_df.head(k)['feature'].tolist()
    print(f'  Selected {len(top_cols)} imaging features')

    # Morphology
    print('  Training MORPHOLOGY …')
    m_val, m_test, thr_m, te_probs_m, y_te_m, te_times_m = \
        train_model(top_cols, False, True, f'morphology_k{k}')
    all_rows.append({'top_k': k, 'model': 'morphology', 'split': 'validation', **m_val})
    all_rows.append({'top_k': k, 'model': 'morphology', 'split': 'test',       **m_test})
    print(f'    Val  F10={m_val["f10"]:.4f}  AUROC={m_val["auroc"]:.4f}')
    print(f'    Test F10={m_test["f10"]:.4f}  AUROC={m_test["auroc"]:.4f}')
    for yr, days in YEAR_CUTOFFS:
        png = os.path.join(RESULTS, f'cm_xgb_cox_topk_{k}_morph_{yr}y.png')
        draw_time_cm(te_probs_m, y_te_m, te_times_m, thr_m,
                     yr, days, f'Cox-XGBoost Morph K={k}', png)

    # All
    print('  Training ALL …')
    m_val, m_test, thr_a, te_probs_a, y_te_a, te_times_a = \
        train_model(top_cols, True, True, f'all_k{k}')
    all_rows.append({'top_k': k, 'model': 'all', 'split': 'validation', **m_val})
    all_rows.append({'top_k': k, 'model': 'all', 'split': 'test',       **m_test})
    print(f'    Val  F10={m_val["f10"]:.4f}  AUROC={m_val["auroc"]:.4f}')
    print(f'    Test F10={m_test["f10"]:.4f}  AUROC={m_test["auroc"]:.4f}')
    for yr, days in YEAR_CUTOFFS:
        png = os.path.join(RESULTS, f'cm_xgb_cox_topk_{k}_all_{yr}y.png')
        draw_time_cm(te_probs_a, y_te_a, te_times_a, thr_a,
                     yr, days, f'Cox-XGBoost All K={k}', png)

# ── Save CSV ───────────────────────────────────────────────────────────────────
df_out = pd.DataFrame(all_rows)
for c in ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv']:
    df_out[c] = df_out[c].round(4)
out_csv = os.path.join(RESULTS, 'xgboost_cox_topk_ablation.csv')
df_out.to_csv(out_csv, index=False)
print(f'\nSaved: {out_csv}')
print(df_out.to_string(index=False))

# ── Bar plots: validation F10 and AUROC ───────────────────────────────────────
val_plot  = df_out[df_out['split'] == 'validation'].copy()
test_plot = df_out[df_out['split'] == 'test'].copy()
MODEL_ORDER = ['clinical', 'morphology', 'all']
K_LABELS    = {k: f'K={k}' for k in TOP_KS}
PALETTE = {
    'clinical':   '#4472C4',
    'morphology': ['#FFCC66', '#FF9933', '#FF6600', '#CC3300', '#990000'],
    'all':        ['#99DD55', '#70AD47', '#538135', '#375623', '#1E3A0F'],
}

for metric, ylabel, suffix in [('f10', 'F10-score', 'f10'), ('auroc', 'AUROC', 'auroc')]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    fig.patch.set_facecolor('white')
    for plot_df, split_name, ax in [(val_plot, 'Validation', axes[0]),
                                    (test_plot, 'Test', axes[1])]:
        ax.set_facecolor('white')
        x_pos, bar_h, bar_c, xtick_pos, xtick_labels = [], [], [], [], []
        cur = 0; group_gap = 0.5; bar_w = 0.55

        # Clinical bar
        v = plot_df[(plot_df['model'] == 'clinical') & (plot_df['top_k'] == 1000)][metric].values[0]
        x_pos.append(cur); bar_h.append(v); bar_c.append(PALETTE['clinical'])
        xtick_pos.append(cur); xtick_labels.append('Clinical')
        cur += 1 + group_gap

        # Morphology × K
        mid = cur + (len(TOP_KS)-1)*bar_w / 2
        for i, k in enumerate(TOP_KS):
            v = plot_df[(plot_df['model'] == 'morphology') & (plot_df['top_k'] == k)][metric].values[0]
            x_pos.append(cur); bar_h.append(v); bar_c.append(PALETTE['morphology'][i])
            cur += bar_w
        xtick_pos.append(mid); xtick_labels.append('Morphology')
        cur += group_gap

        # All × K
        mid = cur + (len(TOP_KS)-1)*bar_w / 2
        for i, k in enumerate(TOP_KS):
            v = plot_df[(plot_df['model'] == 'all') & (plot_df['top_k'] == k)][metric].values[0]
            x_pos.append(cur); bar_h.append(v); bar_c.append(PALETTE['all'][i])
            cur += bar_w
        xtick_pos.append(mid); xtick_labels.append('All')

        bars = ax.bar(x_pos, bar_h, color=bar_c, width=bar_w*0.9, edgecolor='none')
        for bar, val in zip(bars, bar_h):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7, rotation=90)
        ax.set_xticks(xtick_pos); ax.set_xticklabels(xtick_labels, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12); ax.set_ylim(0, 1.1)
        ax.set_title(f'Cox-XGBoost Top-K — {ylabel} ({split_name})', fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
        # K legend
        from matplotlib.patches import Patch
        leg = ([Patch(facecolor=PALETTE['morphology'][i], label=f'K={k}') for i, k in enumerate(TOP_KS)])
        ax.legend(handles=leg, fontsize=8, loc='lower right')

    plt.tight_layout()
    out_png = os.path.join(RESULTS, f'barplot_cox_topk_{suffix}.png')
    fig.savefig(out_png, dpi=600, bbox_inches='tight'); plt.close()
    fig.savefig(out_png.replace('.png', '.svg'), bbox_inches='tight'); plt.close()

    print(f'Saved barplot: {out_png}')

print('\nDone.')
