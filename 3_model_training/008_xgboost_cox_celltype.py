"""
008_xgboost_cox_celltype.py
==============================
XGBoost Cox proportional-hazards model using per-cell-type morphological features
(same feature set as 015_xgboost_celltype_model_training.py, Cox objective).

Three model variants trained:
  all        : 18 clinical + selected per-cell-type features + cell-type fractions
  morphology : selected per-cell-type features + cell-type fractions  (no clinical)
  clinical   : 18 clinical features only

Selected features are p95 / mean / p05 per embedding dimension per cell type,
loaded from data/selected_imaging_features.json (~12,110 features after age-adjusted
significance filtering by script 005).

Cell-type FRACTIONS (frac_* columns from image_features.parquet) are included.
Cell counts (n_cells, n_cells_*, etc.) are intentionally excluded.

Outputs → results/xgboost_cox/
-----------------------------------
  xgb_cox_celltype_model.json              (all)
  xgb_cox_celltype_morphology_model.json
  xgb_cox_celltype_clinical_model.json
  xgb_cox_celltype_{all|morphology|clinical}_feature_importance.csv
  xgb_cox_celltype_{all|morphology|clinical}_{train|validation|test}_predictions.csv
  xgb_cox_celltype_results.csv             (all models × all splits)
  cm_xgb_cox_celltype_{all|morph|clin}_{1|2|3|5}y.png
  xgb_cox_celltype_{all|morphology|clinical}_time_stratified.csv
"""

import os, gc, sys, json, warnings
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cox_eval import cox_eval, print_cox

# ── Paths ─────────────────────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'xgboost_cox')
os.makedirs(RESULTS, exist_ok=True)

CT_PARQUET = os.path.join(DATA, 'image_features_celltype.parquet')

# ── Hyperparameters ───────────────────────────────────────────────────────────
BETA2       = 10
MAX_FPR     = 0.12   # FPR ceiling: threshold is capped at 12 % false-positive rate
N_TREES     = 1000
ES_ROUNDS   = 75
LR          = 0.03
SEED        = 42
N_SEEDS     = 5

_YEAR_CUTOFFS = [(1, 365), (2, 730), (3, 1095), (5, 1825)]
_DAYS_5Y = 5 * 365

CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]

print("=" * 65)
print("013b: XGBoost Cox PH — celltype features (p95/mean/p05)")
print(f"  N_TREES={N_TREES} | LR={LR} | N_SEEDS={N_SEEDS}")
print("=" * 65)

# ── Utilities ─────────────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0

def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    n_neg = int((y_true == 0).sum())
    for t in np.linspace(y_score.min(), y_score.max(), n):
        yp = y_score >= t
        tp = int(( yp & (y_true == 1)).sum())
        fp = int(( yp & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0: continue
        #if n_neg > 0 and fp / n_neg > MAX_FPR: continue   # FPR ceiling
        v = _f_beta(tp, fp, fn)
        if v > best_f: best_f, best_t = v, t
    return best_t, best_f

def compute_metrics(y_true, y_score, thr):
    yp   = (y_score >= thr).astype(int)
    tp   = int(((yp==1)&(y_true==1)).sum()); fp = int(((yp==1)&(y_true==0)).sum())
    fn   = int(((yp==0)&(y_true==1)).sum()); tn = int(((yp==0)&(y_true==0)).sum())
    prec = tp/(tp+fp) if tp+fp>0 else 0.
    rec  = tp/(tp+fn) if tp+fn>0 else 0.
    p_c, r_c, _ = precision_recall_curve(y_true, y_score)
    return dict(auroc=float(roc_auc_score(y_true,y_score)), prauc=float(auc(r_c,p_c)),
                f10=_f_beta(tp,fp,fn), f1=2*prec*rec/(prec+rec+1e-9),
                prec=prec, rec=rec, tp=tp, fp=fp, fn=fn, tn=tn, thr=thr)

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
    if 'time_to_event' in df.columns:
        df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce').clip(lower=1.0)
    return df

print("\nLoading clinical data...")
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')
for df, n in [(train_df,'Train'),(val_df,'Val'),(test_df,'Test')]:
    print(f"  {n}: {len(df)} | pos={int(df['event'].sum()) if 'event' in df.columns else '?'}")

print("\nLoading selected imaging features...")
with open(os.path.join(DATA, 'selected_imaging_features.json')) as f:
    SIG_COLS = json.load(f)
print(f"  {len(SIG_COLS)} selected features (p95/mean/p05 per cell type)")

# Load fractions only (no counts: frac_* from image_features.parquet)
print("Loading cell-type fractions (proportions only)...")
_img = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
_img['year']     = _img['year'].astype(str).str.strip()
_img['album_id'] = _img['album_id'].astype(str).str.strip()
# frac_* = proportions; exclude frac_blast, n_cells, any count-like columns
frac_cols = [c for c in _img.columns
             if c.startswith('frac_') and c != 'frac_blast']
frac_df   = _img[['year', 'album_id'] + frac_cols].copy()
del _img; gc.collect()
print(f"  {len(frac_cols)} fraction columns: {frac_cols}")

# Load per-cell-type features (selected columns only, via polars for speed)
print("Loading per-cell-type imaging features...")
ct_df = pl.read_parquet(CT_PARQUET, columns=['year', 'album_id'] + SIG_COLS)
ct_df = ct_df.with_columns([
    pl.col('year').cast(pl.Utf8).str.strip_chars(),
    pl.col('album_id').cast(pl.Utf8).str.strip_chars(),
]).to_pandas()
print(f"  {ct_df.shape[0]:,} rows × {ct_df.shape[1]} cols")

# ── Merge splits ──────────────────────────────────────────────────────────────
def merge_split(clin_df):
    df = clin_df.merge(frac_df, on=['year','album_id'], how='left')
    df = df.merge(ct_df,       on=['year','album_id'], how='left')
    return df.reset_index(drop=True)

print("\nMerging splits...")
merged_tr = merge_split(train_df)
merged_va = merge_split(val_df)
merged_te = merge_split(test_df)
del frac_df, ct_df; gc.collect()
print(f"  Train: {len(merged_tr)} | Val: {len(merged_va)} | Test: {len(merged_te)}")

# ── Feature sets ──────────────────────────────────────────────────────────────
clin_cols  = [c for c in CLINICAL_COLS if c in merged_tr.columns]
morph_cols = [c for c in SIG_COLS + frac_cols if c in merged_tr.columns]
all_cols   = clin_cols + morph_cols

FEATURE_SETS = {'all': all_cols, 'clinical': clin_cols, 'morphology': morph_cols}
CS_TREE      = {'all': 0.20, 'clinical': 1.0, 'morphology': 0.20}
print(f"  all: {len(all_cols)} | clinical: {len(clin_cols)} | morphology: {len(morph_cols)}")

def extract_Xy(df, feat_cols):
    X        = df[feat_cols].values.astype(np.float32)
    y_binary = df['event'].values.astype(np.float32) if 'event' in df.columns else None
    if 'event' in df.columns and 'time_to_event' in df.columns:
        t = df['time_to_event'].fillna(1.0).values.astype(np.float32)
        e = df['event'].values.astype(np.float32)
        y_cox = np.where(e==1, t, -t)
    else:
        y_cox = None
    return X, y_binary, y_cox

# ── Helpers ───────────────────────────────────────────────────────────────────
BASE_PARAMS = dict(objective='survival:cox', eval_metric='cox-nloglik',
                   tree_method='hist', max_depth=5, min_child_weight=50,
                   subsample=0.8, reg_alpha=0.1, reg_lambda=3.0,
                   learning_rate=LR, verbosity=0)

def _cindex_metric(predt, dtrain):
    lc    = dtrain.get_label()
    tte   = np.abs(lc)
    event = (lc > 0).astype(int)
    ev_idx = np.where(event)[0]
    if len(ev_idx) == 0: return 'cindex', 0.5
    concordant = permissible = 0.0
    for i in ev_idx:
        longer = tte > tte[i]; n_j = int(longer.sum())
        if n_j == 0: continue
        s_j = predt[longer]
        concordant += float((s_j < predt[i]).sum()) + 0.5 * float((s_j == predt[i]).sum())
        permissible += n_j
    c = float(concordant / permissible) if permissible > 0 else 0.5
    return 'cindex', c

def _draw_time_cm(scores, has_5y, yp, times, year, days, model_name, out_path):
    """Lenient-label CM with structurally fixed TP/FN (pre-computed before loop)."""
    times = np.asarray(times, dtype=float)
    tp = int(( yp & has_5y).sum())
    fn = int((~yp & has_5y).sum())
    if tp + fn == 0:
        print(f"  [{year}y] no 5y positives — skipping"); return None
    neg_elig = ~has_5y & (times > days)
    fp = int(( yp & neg_elig).sum())
    tn = int((~yp & neg_elig).sum())
    if fp + tn == 0:
        print(f"  [{year}y] no eligible negatives — skipping"); return None
    elig  = has_5y | neg_elig
    lbl_e = has_5y[elig].astype(int)
    sc_e  = scores[elig]
    try:    _au = float(roc_auc_score(lbl_e, sc_e))
    except: _au = float('nan')
    n_pos=tp+fn; n_neg=fp+tn
    vals   = np.array([[fn/max(n_pos,1), tp/max(n_pos,1)],[tn/max(n_neg,1), fp/max(n_neg,1)]])
    counts = np.array([[fn,tp],[tn,fp]])
    fig, ax = plt.subplots(figsize=(5,4.6))
    ax.imshow(vals, cmap='Blues', vmin=0, vmax=1, aspect='equal')
    for r in range(2):
        for c in range(2):
            v=vals[r,c]; tc='white' if v>0.5 else 'black'
            ax.text(c,r-0.10,f'{v*100:.1f}%',ha='center',va='center',fontsize=18,fontweight='bold',color=tc)
            ax.text(c,r+0.20,f'N={counts[r,c]}',ha='center',va='center',fontsize=12,color=tc,alpha=0.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Negative','Positive'],fontsize=12)
    ax.set_yticks([0,1]); ax.set_yticklabels(['Positive','Negative'],fontsize=12)
    ax.set_xlabel('Predicted',fontsize=13,labelpad=10)
    ax.set_ylabel('Class',fontsize=13,labelpad=10)
    ax.set_title(f'{model_name} — ≤{year}y\nAUROC={_au:.4f} | N={n_pos+n_neg} (pos={tp+fn})',fontsize=12,pad=10)
    ax.grid(False); plt.tight_layout()
    fig.savefig(out_path,dpi=600,bbox_inches='tight'); plt.close()
    fig.savefig(out_path.replace('.png', '.svg'),bbox_inches='tight'); plt.close()

    print(f"  [{year}y] AUROC={_au:.4f} | TP={tp} FP={fp} FN={fn} TN={tn}")
    return dict(year=year,cutoff_days=days,auroc=_au,tp=tp,fp=fp,fn=fn,tn=tn,
                n_eligible=n_pos+n_neg,n_pos=tp+fn)

# ── Training loop ─────────────────────────────────────────────────────────────
all_results_rows = []
all_roc_data     = {}

def run_model(fs_name):
    feat_cols = FEATURE_SETS[fs_name]
    sfx       = '' if fs_name=='all' else f'_celltype_{fs_name}'
    if fs_name == 'all': sfx = '_celltype'

    X_tr, y_tr, y_cox_tr = extract_Xy(merged_tr, feat_cols)
    X_va, y_va, y_cox_va = extract_Xy(merged_va, feat_cols)
    X_te, y_te, _        = extract_Xy(merged_te, feat_cols)

    print(f"\n{'='*65}\nModel: {fs_name.upper()} ({len(feat_cols)} features)")
    print(f"  Train pos={y_tr.mean():.3f} | Val={y_va.mean():.3f} | Test={y_te.mean():.3f}")

    params   = {**BASE_PARAMS, 'colsample_bytree': CS_TREE[fs_name]}
    Dtr_fit  = xgb.DMatrix(X_tr, label=y_cox_tr, feature_names=feat_cols)
    Dva_fit  = xgb.DMatrix(X_va, label=y_cox_va, feature_names=feat_cols)
    Dte_pred = xgb.DMatrix(X_te,                 feature_names=feat_cols)
    Dtr_pred = xgb.DMatrix(X_tr,                 feature_names=feat_cols)

    val_scores_list=[];  test_scores_list=[];  train_scores_list=[];  best_iters=[]
    print(f"  Training ensemble ({N_SEEDS} seeds)...")
    for seed in range(N_SEEDS):
        bst = xgb.train({**params,'seed':seed}, Dtr_fit,
                        num_boost_round=N_TREES, evals=[(Dva_fit,'val')],
                        early_stopping_rounds=ES_ROUNDS, custom_metric=_cindex_metric,
                        maximize=True, verbose_eval=False)
        bi     = bst.best_iteration
        irange = (0, bi+1)
        best_iters.append(bi)
        vs  = bst.predict(Dva_fit,  iteration_range=irange)
        ts  = bst.predict(Dte_pred, iteration_range=irange)
        trs = bst.predict(Dtr_pred, iteration_range=irange)
        print(f"    Seed {seed}: best_iter={bi} | Val AUROC={roc_auc_score(y_va,vs):.4f}")
        val_scores_list.append(vs); test_scores_list.append(ts); train_scores_list.append(trs)
        del bst; gc.collect()

    del Dte_pred, Dtr_pred; gc.collect()

    val_probs   = np.mean(val_scores_list,   axis=0)
    test_probs  = np.mean(test_scores_list,  axis=0)
    train_probs = np.mean(train_scores_list, axis=0)

    thr, _  = find_f10_threshold(y_va, val_probs)
    m_tr    = compute_metrics(y_tr, train_probs, thr)
    m_va    = compute_metrics(y_va, val_probs,   thr)
    m_te    = compute_metrics(y_te, test_probs,  thr)

    print(f"\n  {fs_name.upper()} (thr={thr:.4f}):")
    for sn, m in [('Train',m_tr),('Val',m_va),('Test',m_te)]:
        print(f"    {sn}  AUROC={m['auroc']:.4f}  F10={m['f10']:.4f}  "
              f"Recall={m['rec']:.4f}  Prec={m['prec']:.4f}  TP={m['tp']} FP={m['fp']}")

    print(f"\n  Cox metrics ({fs_name})...")
    cox_va = cox_eval(val_probs,  merged_va, BASE, 'val')
    cox_te = cox_eval(test_probs, merged_te, BASE, 'test')
    print_cox('Val',  cox_va); print_cox('Test', cox_te)

    # npy
    np.save(os.path.join(RESULTS, f'xgb_cox{sfx}_val_probs.npy'),   val_probs)
    np.save(os.path.join(RESULTS, f'xgb_cox{sfx}_test_probs.npy'),  test_probs)
    np.save(os.path.join(RESULTS, f'xgb_cox{sfx}_val_labels.npy'),  y_va)
    np.save(os.path.join(RESULTS, f'xgb_cox{sfx}_test_labels.npy'), y_te)

    # prediction CSVs
    for _spl, _df, _probs, _labels in [
        ('train',      merged_tr, train_probs, y_tr),
        ('validation', merged_va, val_probs,   y_va),
        ('test',       merged_te, test_probs,  y_te),
    ]:
        _out               = _df[['album_id','year']].copy().reset_index(drop=True)
        _out['prob']       = _probs
        _out['pred']       = (_probs>=thr).astype(int)
        _out['true_label'] = _labels.astype(int)
        _out['split']      = _spl
        _out.to_csv(os.path.join(RESULTS, f'xgb_cox{sfx}_{_spl}_predictions.csv'), index=False)
    print(f"  Saved train/val/test predictions ({fs_name}).")

    # results rows
    for sn, m, cx in [('train',m_tr,{}),('validation',m_va,cox_va),('test',m_te,cox_te)]:
        all_results_rows.append({'model':fs_name,'split':sn,**m,
                                 **{f'cox_{k}':v for k,v in cx.items()}})

    # time-stratified CMs
    _test_times = pd.to_numeric(merged_te.get('time_to_event',pd.Series(dtype=float)),
                                errors='coerce').fillna(1.0).values
    _has_5y_te  = (y_te == 1) & (_test_times <= _DAYS_5Y)
    _yp_te      = test_probs >= thr
    print(f"  TP={int((_yp_te & _has_5y_te).sum())}  FN={int((~_yp_te & _has_5y_te).sum())}  (fixed)")
    _time_rows  = []
    for _yr, _days in _YEAR_CUTOFFS:
        _png = os.path.join(RESULTS, f'cm_xgb_cox{sfx}_{_yr}y.png')
        _row = _draw_time_cm(test_probs, _has_5y_te, _yp_te, _test_times,
                             _yr, _days, f'XGBoost-Cox-CT ({fs_name})', _png)
        if _row: _time_rows.append({**_row,'model':fs_name})
    if _time_rows:
        pd.DataFrame(_time_rows).to_csv(
            os.path.join(RESULTS, f'xgb_cox{sfx}_time_stratified.csv'), index=False)

    # feature importance + final model
    mean_best = int(np.round(np.mean(best_iters)))
    bst_final = xgb.train({**params,'seed':SEED}, Dtr_fit,
                          num_boost_round=mean_best, verbose_eval=False)
    bst_final.save_model(os.path.join(RESULTS, f'xgb_cox{sfx}_model.json'))
    fi = bst_final.get_score(importance_type='gain')
    fi_df = (pd.DataFrame({'feature':list(fi.keys()),'importance':list(fi.values())})
             .sort_values('importance',ascending=False))
    fi_df.to_csv(os.path.join(RESULTS, f'xgb_cox{sfx}_feature_importance.csv'), index=False)
    print(f"  Top features: {fi_df['feature'].values[:5].tolist()}")
    del bst_final, Dtr_fit, Dva_fit; gc.collect()

    all_roc_data[fs_name] = {}
    for sn, yt, ys in [('Validation',y_va,val_probs),('Test',y_te,test_probs)]:
        fp_, tp_, _ = roc_curve(yt, ys)
        all_roc_data[fs_name][sn] = (fp_, tp_, float(roc_auc_score(yt,ys)))

for fs in ['all', 'clinical', 'morphology']:
    run_model(fs)

pd.DataFrame(all_results_rows).to_csv(
    os.path.join(RESULTS, 'xgb_cox_celltype_results.csv'), index=False)
print(f"\nResults CSV saved.")

# Combined ROC plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
COLORS = {'all':'#1f77b4','clinical':'#ff7f0e','morphology':'#2ca02c'}
for ax, spl in zip(axes, ['Validation','Test']):
    for fs in ['all','clinical','morphology']:
        if fs not in all_roc_data: continue
        fp_, tp_, au = all_roc_data[fs][spl]
        ax.plot(fp_, tp_, lw=2, color=COLORS[fs], label=f'{fs} (AUROC={au:.4f})')
    ax.plot([0,1],[0,1],'k--',lw=1)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title(f'XGBoost Cox Celltype — {spl}')
    ax.legend(loc='lower right',fontsize=9); ax.grid(True,alpha=0.3)
plt.suptitle('XGBoost Cox PH — celltype features', fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(RESULTS,'xgb_cox_celltype_evaluation.png'),dpi=600,bbox_inches='tight')
fig.savefig(os.path.join(RESULTS,'xgb_cox_celltype_evaluation.svg'),bbox_inches='tight')

plt.close()
print(f"Evaluation plot saved.")

print("\n" + "="*65)
print("013b DONE")
print("="*65)
