"""
009_xgboost_celltype_ablation_topk.py
=====================
Ablation study: train three XGBoost models for each of three feature budgets
(TOP_K = 100, 500, 1000 age-adjusted imaging features).

For each K the three models are:
  • Clinical   : 18 clinical + 11 fracs (K-independent, trained once)
  • Morphology : top-K imaging features + 11 fracs
  • All        : clinical + top-K imaging features + 11 fracs

Feature ranking is loaded from the pre-computed effect-size CSV
(data/imaging_feature_pvalues.csv) so the score test is NOT re-run.

Output → results/
    xgboost_topk_ablation.csv          — val+test metrics for every (K, model)
    barplot_topk_val_f10.png           — bar chart of validation F10
"""

import os, warnings, gc, ctypes, sys, json
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

try:
    _libc = ctypes.CDLL('libc.so.6')
    def _trim(): _libc.malloc_trim(0)
except Exception:
    def _trim(): pass

import psutil
def mem(): return f'avail={psutil.virtual_memory().available//1024//1024}MB'

# ── Constants ──────────────────────────────────────────────────────────────────
TOP_KS = [100, 500, 1000]

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
CELL_TYPES = [
    'BAND_NEUTROPHIL', 'BASOPHIL', 'EOSINOPHIL', 'ERYTHROBLAST',
    'GIANT_PLATELET', 'LYMPHOCYTE', 'METAMYELOCYTE', 'MONOCYTE',
    'MYELOCYTE', 'PLASMA_CELL', 'PLATELET_AGGREGATION', 'SEGMENTED_NEUTROPHIL',
]

BETA2 = 10; N_TREES = 2000; ES_ROUNDS = 50; SEED = 42; SHAP_SAMPLE = 1000


CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')

# ── Load pre-ranked feature list ───────────────────────────────────────────────
# This file is produced by 005_xgboost_celltype_feature_selection.py.
# Run that script first if the file does not exist.
_pval_path = os.path.join(DATA, 'imaging_feature_pvalues.csv')
if not os.path.exists(_pval_path):
    raise FileNotFoundError(
        f"{_pval_path} not found.\n"
        "Run 005_xgboost_celltype_feature_selection.py first to generate it."
    )
print('Loading pre-ranked feature scores …')
pval_df = pd.read_csv(_pval_path)
pval_df = pval_df.sort_values('norm_score', ascending=False).reset_index(drop=True)
print(f'  Total ranked features: {len(pval_df)}')

# ── Metrics ───────────────────────────────────────────────────────────────────
def _f_beta(tp,fp,fn,b2=BETA2):
    d=(1+b2)*tp+b2*fn+fp; return (1+b2)*tp/d if d>0 else 0.0
def find_f10_threshold(y_true,y_score,n=600):
    best_t,best_f=0.5,-1.0
    for t in np.linspace(.005,.995,n):
        yp=y_score>=t; tp=int((yp&(y_true==1)).sum()); fp=int((yp&(y_true==0)).sum())
        fn=int((~yp&(y_true==1)).sum())
        if tp+fp==0: continue
        v=_f_beta(tp,fp,fn)
        if v>best_f: best_f,best_t=v,t
    return best_t
def compute_metrics(y_true,y_score,thr):
    yp=(y_score>=thr).astype(int)
    tp=int(((yp==1)&(y_true==1)).sum()); fp=int(((yp==1)&(y_true==0)).sum())
    fn=int(((yp==0)&(y_true==1)).sum()); tn=int(((yp==0)&(y_true==0)).sum())
    prec=tp/(tp+fp) if tp+fp>0 else 0.0; rec=tp/(tp+fn) if tp+fn>0 else 0.0
    npv=tn/(tn+fn) if tn+fn>0 else 0.0; f1=2*prec*rec/(prec+rec+1e-9)
    auroc=float(roc_auc_score(y_true,y_score))
    pc,rc,_=precision_recall_curve(y_true,y_score)
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,auroc=auroc,prauc=float(auc(rc,pc)),
                f1=f1,f10=_f_beta(tp,fp,fn),prec=prec,recall=rec,npv=npv,ppv=prec)

# ── Load clinical CSVs ────────────────────────────────────────────────────────
def load_clin(fname):
    df=pd.read_csv(os.path.join(DATA,fname),dtype={'year':str,'album_id':str})
    df['year']=df['year'].str.strip(); df['album_id']=df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns: df[c]=pd.to_numeric(df[c],errors='coerce')
    if 'gender' in df.columns:
        df['gender']=df['gender'].astype(str).str.upper().str.startswith('M').astype(float)
    return df

print('\nLoading clinical CSVs …')
train_df=load_clin('training_set_clinical.csv')
val_df  =load_clin('validation_set_clinical.csv')
test_df =load_clin('test_set_clinical.csv')

print('Loading fractions …')
img_nb=pd.read_parquet(os.path.join(DATA,'image_features.parquet'))
img_nb['year']=img_nb['year'].astype(str).str.strip()
img_nb['album_id']=img_nb['album_id'].astype(str).str.strip()
frac_cols=[c for c in img_nb.columns if c.startswith('frac_') and c!='frac_blast']
_frac_tmp = img_nb[['year','album_id']+frac_cols].copy()
_frac_tmp['year']     = _frac_tmp['year'].astype(str).str.strip()
_frac_tmp['album_id'] = _frac_tmp['album_id'].astype(str).str.strip()
frac_arr    = _frac_tmp[frac_cols].values.astype(np.float32)
frac_lookup = {(str(y), str(a)): i
               for i, (y, a) in enumerate(zip(_frac_tmp['year'], _frac_tmp['album_id']))}
del _frac_tmp, img_nb; gc.collect()
N_FRAC = len(frac_cols)
print(f'  frac cols: {N_FRAC} | frac_lookup entries: {len(frac_lookup)}  {mem()}')

print('Building patient index …')
keys=pl.read_parquet(CT_PARQUET, columns=['year','album_id'])
ct_yr=keys['year'].cast(pl.Utf8).to_list(); ct_al=keys['album_id'].cast(pl.Utf8).to_list()
del keys; gc.collect()
ct_index={(str(y).strip(),str(a).strip()):i for i,(y,a) in enumerate(zip(ct_yr,ct_al))}
del ct_yr,ct_al; gc.collect()
def make_idx(df):
    return np.array([ct_index.get((str(y).strip(),str(a).strip()),-1)
                     for y,a in zip(df['year'],df['album_id'])])
tr_idx=make_idx(train_df); va_idx=make_idx(val_df); te_idx=make_idx(test_df)

# ── fill_X ────────────────────────────────────────────────────────────────────
def fill_X(df_list, idx_list, sig_cols, use_clin=True, use_img=True):
    N_CLIN_USED = len(CLINICAL_COLS) if use_clin else 0
    N_IMG_USED  = len(sig_cols) if use_img else 0
    N_TOTAL     = N_CLIN_USED + N_IMG_USED + N_FRAC

    splits = [(df, idx, np.full((len(df), N_TOTAL), np.nan, dtype=np.float32))
              for df, idx in zip(df_list, idx_list)]

    if use_clin:
        for j, c in enumerate(CLINICAL_COLS):
            for df, _, X in splits:
                if c in df.columns: X[:, j] = df[c].values.astype(np.float32)

    if use_img and sig_cols:
        col_offset = N_CLIN_USED
        sig_pos = {c: i for i, c in enumerate(sig_cols)}
        # Group selected cols by cell type
        sig_by_ct = {ct: [c for c in sig_cols if f'_{ct}_' in c] for ct in CELL_TYPES}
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

    frac_start = N_CLIN_USED + N_IMG_USED
    for df, _, X in splits:
        for row_i, (y, a) in enumerate(zip(df['year'], df['album_id'])):
            key = (str(y).strip(), str(a).strip())
            if key in frac_lookup:
                X[row_i, frac_start:frac_start + N_FRAC] = frac_arr[frac_lookup[key]]

    return [( X, df['event'].values.astype(np.float32) if 'event' in df.columns
              else np.zeros(len(df), np.float32) )
            for df, _, X in splits]

# ── Training function ─────────────────────────────────────────────────────────
def train_model(sig_cols, use_clin, use_img, label):
    N_CLIN_USED = len(CLINICAL_COLS) if use_clin else 0
    N_IMG_USED  = len(sig_cols) if use_img else 0
    N_TOTAL     = N_CLIN_USED + N_IMG_USED + N_FRAC

    # Pass 1
    (X_tr, y_tr), = fill_X([train_df], [tr_idx], sig_cols, use_clin, use_img)
    rng = np.random.default_rng(SEED)
    shap_idx = rng.choice(len(X_tr), min(SHAP_SAMPLE, len(X_tr)), replace=False)
    X_shap = X_tr[shap_idx].copy()
    pos_rate = float(y_tr.mean())
    spw = max(1., 2.0*(1-pos_rate)/max(pos_rate, 1e-9))
    Dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=255)
    del X_tr; gc.collect(); _trim()

    # Pass 2
    (X_va, y_va), = fill_X([val_df], [va_idx], sig_cols, use_clin, use_img)
    Dva = xgb.QuantileDMatrix(X_va, label=y_va, max_bin=255, ref=Dtr)
    del X_va; gc.collect(); _trim()

    params = dict(objective='binary:logistic', eval_metric='aucpr',
                  grow_policy='lossguide', max_leaves=31, max_depth=0,
                  learning_rate=0.02, subsample=0.70,
                  colsample_bytree=0.80, colsample_bylevel=0.50,
                  min_child_weight=10, gamma=0.5,
                  reg_alpha=0.1, reg_lambda=3.0,
                  scale_pos_weight=spw,
                  tree_method='hist', max_bin=255, seed=SEED, verbosity=0)
    er = {}
    model = xgb.train(params, Dtr, num_boost_round=N_TREES,
                      evals=[(Dtr,'train'),(Dva,'val')],
                      early_stopping_rounds=ES_ROUNDS, evals_result=er, verbose_eval=False)
    best_n = model.best_iteration + 1
    print(f'    {label}: best_round={best_n}  val_AUCPR={er["val"]["aucpr"][model.best_iteration]:.4f}  {mem()}')
    del Dtr, Dva; gc.collect(); _trim()

    # Pass 3
    (X_va, y_va), (X_te, y_te) = fill_X([val_df, test_df], [va_idx, te_idx],
                                          sig_cols, use_clin, use_img)
    va_probs = model.predict(xgb.DMatrix(X_va), iteration_range=(0, best_n))
    te_probs = model.predict(xgb.DMatrix(X_te), iteration_range=(0, best_n))
    thr    = find_f10_threshold(y_va, va_probs)
    m_val  = compute_metrics(y_va, va_probs, thr)
    m_test = compute_metrics(y_te, te_probs, thr)
    del X_va, X_te, X_shap; gc.collect(); _trim()
    return m_val, m_test, thr, model


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
all_rows = []
COL_ORDER = ['top_k','model','split','tp','fp','tn','fn',
             'auroc','prauc','f1','f10','prec','recall','npv']

# ── Clinical model (K-independent) ───────────────────────────────────────────
print('\n' + '='*60)
print('Training CLINICAL model (K-independent) …')
m_val_clin, m_test_clin, _, _ = train_model([], True, False, 'clinical')
for k in TOP_KS:
    all_rows.append({'top_k': k, 'model': 'clinical', 'split': 'validation', **m_val_clin})
    all_rows.append({'top_k': k, 'model': 'clinical', 'split': 'test',       **m_test_clin})
print(f'  Val  AUROC={m_val_clin["auroc"]:.4f}  F10={m_val_clin["f10"]:.4f}  Recall={m_val_clin["recall"]:.4f}')
print(f'  Test AUROC={m_test_clin["auroc"]:.4f}  F10={m_test_clin["f10"]:.4f}  Recall={m_test_clin["recall"]:.4f}')

# ── Loop over K ───────────────────────────────────────────────────────────────
for k in TOP_KS:
    print(f'\n{"="*60}')
    print(f'TOP_K = {k}  {mem()}')

    top_cols = pval_df.head(k)['feature'].tolist()
    print(f'  Selected {len(top_cols)} imaging features')

    # Morphology
    print(f'  Training MORPHOLOGY …')
    m_val, m_test, _, _ = train_model(top_cols, False, True, f'morphology_k{k}')
    all_rows.append({'top_k': k, 'model': 'morphology', 'split': 'validation', **m_val})
    all_rows.append({'top_k': k, 'model': 'morphology', 'split': 'test',       **m_test})
    print(f'    Val  F10={m_val["f10"]:.4f}  AUROC={m_val["auroc"]:.4f}')
    print(f'    Test F10={m_test["f10"]:.4f}  AUROC={m_test["auroc"]:.4f}')

    # All
    print(f'  Training ALL …')
    m_val, m_test, _, _ = train_model(top_cols, True, True, f'all_k{k}')
    all_rows.append({'top_k': k, 'model': 'all', 'split': 'validation', **m_val})
    all_rows.append({'top_k': k, 'model': 'all', 'split': 'test',       **m_test})
    print(f'    Val  F10={m_val["f10"]:.4f}  AUROC={m_val["auroc"]:.4f}')
    print(f'    Test F10={m_test["f10"]:.4f}  AUROC={m_test["auroc"]:.4f}')


# ── Save CSV ──────────────────────────────────────────────────────────────────
df_out = pd.DataFrame(all_rows)
for c in ['auroc','prauc','f1','f10','prec','recall','npv']:
    df_out[c] = df_out[c].round(4)
out_csv = os.path.join(RESULTS, 'xgboost_topk_ablation.csv')
df_out.to_csv(out_csv, index=False)
print(f'\nSaved metrics: {out_csv}')
print(df_out.to_string(index=False))


# ── Bar plot: validation F10 ──────────────────────────────────────────────────
val_df_plot = df_out[df_out['split'] == 'validation'].copy()
test_df_plot = df_out[df_out['split'] == 'test'].copy()

MODEL_ORDER  = ['clinical', 'morphology', 'all']
MODEL_LABELS = {
    'clinical':   'Clinical',
    'morphology': 'Morphology',
    'all':        'All',
}
K_LABELS = {100: 'K=100', 500: 'K=500', 1000: 'K=1000'}

# Colours: three shades per model family
PALETTE = {
    'clinical':   '#4472C4',   # blue  (same for all K — one bar)
    'morphology': ['#FF9933', '#FF6600', '#CC3300'],   # orange gradient
    'all':        ['#70AD47', '#538135', '#375623'],   # green gradient
}

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
fig.patch.set_facecolor('white')
metrics = [('f10', 'F10-score', axes[0]),
           ('auroc', 'AUROC', axes[1])]

for metric, ylabel, ax in metrics:
    ax.set_facecolor('white')

    x_pos = []
    bar_heights = []
    bar_colours = []
    bar_labels  = []
    xtick_pos   = []
    xtick_labels = []

    cur = 0
    group_gap = 0.5
    bar_w = 0.55

    # Clinical: one bar (same for all K)
    v = val_df_plot[(val_df_plot['model'] == 'clinical') &
                    (val_df_plot['top_k'] == 1000)][metric].values[0]
    x_pos.append(cur); bar_heights.append(v)
    bar_colours.append(PALETTE['clinical']); bar_labels.append('Clinical')
    xtick_pos.append(cur); xtick_labels.append('Clinical')
    cur += 1 + group_gap

    # Morphology × K
    mid = cur + (len(TOP_KS)-1)*bar_w / 2
    for i, k in enumerate(TOP_KS):
        v = val_df_plot[(val_df_plot['model']=='morphology') &
                        (val_df_plot['top_k']==k)][metric].values[0]
        x_pos.append(cur); bar_heights.append(v)
        bar_colours.append(PALETTE['morphology'][i])
        bar_labels.append(f'Morph {K_LABELS[k]}')
        cur += bar_w
    xtick_pos.append(mid); xtick_labels.append('Morphology')
    cur += group_gap

    # All × K
    mid = cur + (len(TOP_KS)-1)*bar_w / 2
    for i, k in enumerate(TOP_KS):
        v = val_df_plot[(val_df_plot['model']=='all') &
                        (val_df_plot['top_k']==k)][metric].values[0]
        x_pos.append(cur); bar_heights.append(v)
        bar_colours.append(PALETTE['all'][i])
        bar_labels.append(f'All {K_LABELS[k]}')
        cur += bar_w
    xtick_pos.append(mid); xtick_labels.append('All')

    bars = ax.bar(x_pos, bar_heights, width=bar_w*0.9,
                  color=bar_colours, edgecolor='white', linewidth=0.5)

    # Value labels on bars
    for bar, h in zip(bars, bar_heights):
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003,
                f'{h:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_labels, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    #ax.set_title(ylabel, fontsize=13, fontweight='bold', pad=10)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Legend for K
    legend_handles = [
        mpatches.Patch(facecolor=PALETTE['morphology'][i], label=K_LABELS[k])
        for i, k in enumerate(TOP_KS)
    ]
    legend_handles.append(mpatches.Patch(facecolor=PALETTE['clinical'], label='Clinical'))
    #ax.legend(handles=legend_handles, fontsize=9, loc='lower right')
    ax.legend(handles=legend_handles, fontsize=9, loc='upper left')

    ymin = min(bar_heights) * 0.93
    ymax = max(bar_heights) * 1.06
    ax.set_ylim(ymin, ymax)

#fig.suptitle('XGBoost Ablation: Feature Budget (p95/p05 per-cell-type features)\nValidation Set',
#             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
out_png = os.path.join(RESULTS, 'barplot_topk_val_f10.png')
fig.savefig(out_png, dpi=600, bbox_inches='tight', facecolor='white')
fig.savefig(out_png.replace('.png', '.svg'), bbox_inches='tight', facecolor='white')

plt.close()
print(f'\nSaved bar plot: {out_png}')
