# ---------------------------------------------------------------------------
# 09. XGBoost ablation on mean/max image embeddings (all / clinical / morphology).
#
# Inputs:  clinical CSVs, image_features.parquet (mean/max + cell-type fractions)
# Outputs: per-model confusion matrices, SHAP importances, JSON models,
#          val/test probability arrays and prediction CSVs in results/
# ---------------------------------------------------------------------------

import os, warnings, gc
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
CLINICAL_COLS = [
    'age', 'gender', 'hb', 'hct', 'wbc', 'plt', 'mch', 'mchc',
    'mcv', 'rdw', 'ba', 'eo', 'lym', 'metamyelo', 'mo', 'myelo', 'ne', 'band',
]
X_COLS = [f'X{i}' for i in range(384)]

DISPLAY_NAMES = {
    'age':              'Age (years)',
    'plt':              'Platelet (E9/L)',
    'mo':               'Monocytes (E9/L)',
    'rdw':              'RDW (%)',
    'wbc':              'WBC (E9/L)',
    'mcv':              'MCV (fL)',
    'mch':              'MCH (pg)',
    'hct':              'HCT (E12/L)',
    'myelo':            'Myelocyte (E9/L)',
    'frac_erythroblast':'Erythroblast (%)',
    'frac_monocyte':'Monocyte (%)',
    'eo':               'Eosinophil (E9/L)',
    'ne':               'Neutrophil (E9/L)',
    'hb':               'Hemoglobin (g/L)',
    'ba':               'Basophil (E9/L)',
    'lym':              'Lymphocyte (E9/L)',
}

BETA2      = 10
N_TREES    = 600       # max boosting rounds (early stopping applies)
ES_ROUNDS  = 40        # early stopping patience
SEED       = 42
BATCH_SIZE = 512       # patients per DataIter batch

# ── Colour map: black → deep red → white (shared with 08b) ────────────────────
CMAP = mcolors.LinearSegmentedColormap.from_list(
    'blk_red_wht',
    [(0.00, (0.00, 0.00, 0.00)),
     (0.50, (0.80, 0.00, 0.00)),
     (1.00, (1.00, 1.00, 1.00))],
)

def _text_color(p):
    return '#111111' if p > 0.72 else 'white'


# ── Metric helpers ─────────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0


def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.005, 0.995, n):
        yp = y_score >= t
        tp = int((yp  & (y_true == 1)).sum())
        fp = int((yp  & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0:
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
    prec  = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec   = tp / (tp + fn) if tp + fn > 0 else 0.0
    npv   = tn / (tn + fn) if tn + fn > 0 else 0.0
    f1    = 2 * prec * rec / (prec + rec + 1e-9)
    f10   = _f_beta(tp, fp, fn)
    auroc = float(roc_auc_score(y_true, y_score))
    pc, rc, _ = precision_recall_curve(y_true, y_score)
    prauc = float(auc(rc, pc))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                auroc=auroc, prauc=prauc,
                f1=f1, f10=f10,
                prec=prec, recall=rec,
                npv=npv, ppv=prec)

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


# ── SHAP feature importance plot ───────────────────────────────────────────────
def plot_shap_importance(model, feature_names, X_train, title, out_path,
                         top_n=25):
    """
    Top-N features by mean |SHAP value| computed on a random subsample of the
    training set using XGBoost's native TreeExplainer (exact, no approximation).

    SHAP values are in log-odds space (model_output='raw_values' default for
    binary:logistic), so they are completely unit-agnostic — each value
    represents the additive contribution of that feature to the log-odds
    prediction for a given patient, averaged over a random ordering of
    coalition members (Shapley axiom).

    Bar colour = orange (#e05c2b) if Pearson r(feature_value, SHAP_value) >= 0
                   (higher feature values → higher SHAP → higher predicted risk)
                 blue   (#4472c4) otherwise.
    Using r rather than mean(SHAP) because the mean can be negative even when
    higher values consistently increase risk (e.g. if the sample skews young,
    age SHAP values are all slightly below-baseline but still positively
    correlated with age).
    """
    # Subsample training patients for SHAP computation
    n = X_train.shape[0]
    rng     = np.random.default_rng(SEED)
    idx_s   = rng.choice(X_train.shape[0], n, replace=False)
    X_samp  = X_train[idx_s]

    print(f'  Computing SHAP on {n} training patients …')
    # Use XGBoost's native C++ SHAP implementation (pred_contribs=True).
    # This avoids the shap-library / XGBoost 2.x base_score format mismatch
    # and is the same exact algorithm — TreeSHAP — just called directly.
    # Returns (n, n_features + 1): last column is the bias term; drop it.
    Dshap     = xgb.DMatrix(X_samp)
    shap_full = model.predict(Dshap, pred_contribs=True,
                              iteration_range=(0, model.best_iteration + 1))
    shap_vals = shap_full[:, :-1]   # (n, n_features)  log-odds units

    mean_abs = np.abs(shap_vals).mean(axis=0)  # global importance

    # Direction: Pearson r(feature_value, SHAP_value) per feature.
    # Using r rather than mean(SHAP) because the mean can be negative even when
    # higher feature values consistently push risk upward — e.g. age is positive
    # risk but mean SHAP can be < 0 if the sample is younger than the baseline.
    n_feat  = shap_vals.shape[1]
    r_dir   = np.zeros(n_feat)
    for j in range(n_feat):
        fv   = X_samp[:, j]
        sv   = shap_vals[:, j]
        mask = ~np.isnan(fv)
        if mask.sum() >= 2 and fv[mask].std() > 1e-9:
            r_dir[j] = float(np.corrcoef(fv[mask], sv[mask])[0, 1])

    # Top-N ascending (bottom of chart = lowest importance)
    idx       = np.argsort(mean_abs)[-top_n:]
    top_abs   = mean_abs[idx]
    top_names = [DISPLAY_NAMES.get(feature_names[i], feature_names[i]) for i in idx]
    colours   = ['#e05c2b' if r_dir[i] >= 0 else '#4472c4' for i in idx]

    fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.32)))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    ax.barh(range(len(top_abs)), top_abs, color=colours, edgecolor='none')
    ax.set_yticks(range(len(top_abs)))
    ax.set_yticklabels(top_names, fontsize=9)
    ax.set_xlabel('Mean |SHAP value| (log-odds)', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor='#e05c2b', label='Higher value → higher risk'),
        mpatches.Patch(facecolor='#4472c4', label='Higher value → lower risk'),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower right')

    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'  Saved: {out_path}')


# ── Data loading ───────────────────────────────────────────────────────────────
def load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    for c in CLINICAL_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'gender' in df.columns:
        df['gender'] = (df['gender'].astype(str).str.upper()
                        .str.startswith('M').astype(float))
    return df


print('Loading clinical CSVs...')
train_df = load_clin('training_set_clinical.csv')
val_df   = load_clin('validation_set_clinical.csv')
test_df  = load_clin('test_set_clinical.csv')

print('Loading image features parquet...')
img_nb = pd.read_parquet(os.path.join(DATA, 'image_features.parquet'))
img_nb['year']     = img_nb['year'].astype(str).str.strip()
img_nb['album_id'] = img_nb['album_id'].astype(str).str.strip()

mean_cols = [f'{c}_mean' for c in X_COLS if f'{c}_mean' in img_nb.columns]
max_cols  = [f'{c}_max'  for c in X_COLS if f'{c}_max'  in img_nb.columns]
# Include plasma cells; exclude only blast fractions explicitly
frac_cols = [c for c in img_nb.columns
             if c.startswith('frac_') and c != 'frac_blast']

print(f'  mean cols: {len(mean_cols)}, max cols: {len(max_cols)}, '
      f'frac cols: {len(frac_cols)}')
print(f'  frac cols: {frac_cols}')


# ── Merge splits ───────────────────────────────────────────────────────────────
def merge_split(clin_df):
    return clin_df.merge(img_nb, on=['year', 'album_id'], how='left')

print('Merging splits with image features...')
tr = merge_split(train_df)
va = merge_split(val_df)
te = merge_split(test_df)

print(f'  Train: {len(tr)}  Val: {len(va)}  Test: {len(te)}')


# ── Feature matrix builder ─────────────────────────────────────────────────────
def build_X(df, mode='all'):
    """
    mode : 'all' | 'clin' | 'morph'

    Raw values are passed without z-scoring — XGBoost is invariant to monotone
    feature transforms.  Missing clinical values and patients without morphological
    data remain as NaN; XGBoost learns the optimal missing-value direction at each
    split node natively.

    Returns
    -------
    X           : np.ndarray  (n_patients, n_features)  float32
    y           : np.ndarray  (n_patients,)              float32
    feat_names  : list of str
    """
    # Clinical — raw values; NaN preserved for missing entries
    clin_arr = df[CLINICAL_COLS].values.astype(np.float32)

    # Image embeddings — raw values from parquet; NaN for patients without images
    im = df[mean_cols].values.astype(np.float32)
    ix = df[max_cols].values.astype(np.float32)

    # Cell-type fractions — raw [0, 1] values; NaN for patients without images
    fr = df[frac_cols].values.astype(np.float32)

    # Labels
    y = (df['event'].values.astype(np.float32)
         if 'event' in df.columns
         else np.zeros(len(df), dtype=np.float32))

    if mode == 'all':
        X     = np.concatenate([clin_arr, im, ix, fr], axis=1)
        names = CLINICAL_COLS + mean_cols + max_cols + frac_cols
    elif mode == 'clin':
        X     = clin_arr
        names = list(CLINICAL_COLS)
    elif mode == 'morph':
        X     = np.concatenate([im, ix, fr], axis=1)
        names = mean_cols + max_cols + frac_cols
    else:
        raise ValueError(f'Unknown mode: {mode}')

    return X, y, names


# ── External-memory DataIter ───────────────────────────────────────────────────
class PatientBatchIter(xgb.DataIter):
    """
    Yields fixed-size patient batches from pre-built numpy arrays.
    Used to construct xgb.QuantileDMatrix without loading all data
    into a single DMatrix at once.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray,
                 batch_size: int = BATCH_SIZE):
        self._X          = X
        self._y          = y
        self._batch_size = batch_size
        self._it         = 0
        # Call parent AFTER setting attributes
        super().__init__()

    def next(self, input_data) -> int:
        if self._it >= len(self._y):
            return 0
        s = self._it
        e = min(s + self._batch_size, len(self._y))
        input_data(data=self._X[s:e], label=self._y[s:e])
        self._it = e
        return 1

    def reset(self) -> None:
        self._it = 0


# ── Train XGBoost ──────────────────────────────────────────────────────────────
def train_xgb(X_tr, y_tr, X_va, y_va, feat_names, label=''):
    pos_rate = float(y_tr.mean())
    spw      = max(1.0, (1.0 - pos_rate) / max(pos_rate, 1e-9))
    print(f'  Positive rate (train)={pos_rate:.4f}  scale_pos_weight={spw:.1f}')

    params = dict(
        objective        = 'binary:logistic',
        eval_metric      = 'auc',
        max_depth        = 6,
        learning_rate    = 0.05,
        subsample        = 0.80,
        colsample_bytree = 0.80,
        min_child_weight = 5,
        scale_pos_weight = spw,
        tree_method      = 'hist',
        seed             = SEED,
        verbosity        = 0,
    )

    print(f'  Building QuantileDMatrix via DataIter ({label}) …')
    it_tr = PatientBatchIter(X_tr, y_tr, BATCH_SIZE)
    # feature_names cannot be passed to QuantileDMatrix when using a DataIter;
    # XGBoost will assign internal names (f0, f1, …).  We remap via feat_names
    # after training when querying get_score().
    Dtr   = xgb.QuantileDMatrix(it_tr)

    # Do NOT pass feature_names here — must match Dtr which has none (DataIter)
    Dva   = xgb.DMatrix(X_va, label=y_va)

    evals_result = {}
    model = xgb.train(
        params,
        Dtr,
        num_boost_round     = N_TREES,
        evals               = [(Dtr, 'train'), (Dva, 'val')],
        early_stopping_rounds = ES_ROUNDS,
        evals_result        = evals_result,
        verbose_eval        = False,
    )
    best = model.best_iteration + 1
    print(f'  Best round: {best}  (val AUC={evals_result["val"]["auc"][model.best_iteration]:.4f})')
    return model


# ── Main: three ablations ──────────────────────────────────────────────────────
MODES = [
    ('all',  'XGBoost — All Features',
     'cm_xgb_all.png',        'feat_importance_xgb_all.png'),
    ('clin', 'XGBoost — Clinical Only',
     'cm_xgb_clin_only.png',  'feat_importance_xgb_clin_only.png'),
    ('morph','XGBoost — Morphology Only',
     'cm_xgb_morph_only.png', 'feat_importance_xgb_morph_only.png'),
]

csv_rows = []

for mode, title, cm_file, imp_file in MODES:
    print(f'\n{"=" * 65}')
    print(f'  MODE: {mode.upper()}  —  {title}')
    print(f'{"=" * 65}')

    X_tr, y_tr, feat_names = build_X(tr, mode)
    X_va, y_va, _          = build_X(va, mode)
    X_te, y_te, _          = build_X(te, mode)

    print(f'  Feature matrix: train={X_tr.shape}  val={X_va.shape}  test={X_te.shape}')

    model = train_xgb(X_tr, y_tr, X_va, y_va, feat_names, label=mode)

    # ── Inference ──
    best_n = model.best_iteration + 1
    Dva = xgb.DMatrix(X_va)
    Dte = xgb.DMatrix(X_te)
    va_probs = model.predict(Dva, iteration_range=(0, best_n))
    te_probs = model.predict(Dte, iteration_range=(0, best_n))

    # ── Threshold ──
    thr    = find_f10_threshold(y_va, va_probs)
    m_val  = compute_metrics(y_va, va_probs, thr)
    m_test = compute_metrics(y_te, te_probs, thr)

    print(f'  F10 threshold (val): {thr:.4f}')
    print(f'  Val   AUROC={m_val["auroc"]:.4f}  F10={m_val["f10"]:.4f}  '
          f'Recall={m_val["recall"]:.4f}  Prec={m_val["prec"]:.4f}')
    print(f'  Test  AUROC={m_test["auroc"]:.4f}  F10={m_test["f10"]:.4f}  '
          f'Recall={m_test["recall"]:.4f}  Prec={m_test["prec"]:.4f}')

    # ── Confusion matrix (test set) ──
    draw_cm(title,
            m_test['tp'], m_test['fp'], m_test['fn'], m_test['tn'],
            os.path.join(RESULTS, cm_file))

    # ── SHAP feature importance ──
    plot_shap_importance(model, feat_names, X_tr,
                         title, os.path.join(RESULTS, imp_file), top_n=25)

    # ── Save model (JSON) ──
    model_path = os.path.join(RESULTS, f'xgb_{mode}.json')
    model.save_model(model_path)
    print(f'  Model saved: xgb_{mode}.json')

    # ── Save probabilities (npy + CSV) ──
    np.save(os.path.join(RESULTS, f'xgb_{mode}_val_probs.npy'),  va_probs)
    np.save(os.path.join(RESULTS, f'xgb_{mode}_test_probs.npy'), te_probs)

    val_meta  = va[['year', 'album_id']].copy()
    test_meta = te[['year', 'album_id']].copy()
    val_meta['split']       = 'validation'
    test_meta['split']      = 'test'
    val_meta['true_label']  = y_va.astype(int)
    test_meta['true_label'] = y_te.astype(int)
    val_meta['prob']        = va_probs.round(6)
    test_meta['prob']       = te_probs.round(6)
    val_meta['pred']        = (va_probs >= thr).astype(int)
    test_meta['pred']       = (te_probs >= thr).astype(int)
    pred_df = pd.concat([val_meta, test_meta], ignore_index=True)
    pred_path = os.path.join(RESULTS, f'xgb_{mode}_predictions.csv')
    pred_df.to_csv(pred_path, index=False)
    print(f'  Predictions saved: xgb_{mode}_predictions.csv  ({len(pred_df)} rows)')

    for split, m in [('validation', m_val), ('test', m_test)]:
        csv_rows.append({'model': title, 'mode': mode, 'split': split, **m})

    # Free memory before next mode
    del X_tr, X_va, X_te
    gc.collect()


# ── Performance CSV ────────────────────────────────────────────────────────────
COL_ORDER = [
    'model', 'mode', 'split',
    'tp', 'fp', 'tn', 'fn',
    'auroc', 'prauc', 'f1', 'f10',
    'prec', 'recall', 'npv', 'ppv',
]
df_out = pd.DataFrame(csv_rows)[COL_ORDER]
float_cols = ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']
df_out[float_cols] = df_out[float_cols].round(4)

csv_out = os.path.join(RESULTS, 'xgboost_performance.csv')
df_out.to_csv(csv_out, index=False)
print(f'\nPerformance CSV: {csv_out}')
print(df_out.to_string(index=False))
