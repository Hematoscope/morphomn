"""
018_bootstrap_ci.py
==================
Compute 95% bootstrap confidence intervals for AUROC and PRAUC for each
model, and paired DeLong's test for AUROC differences between the combined
(All) XGBoost model and each comparator.

Addresses reviewer comment 7.

Inputs (from results/final/):
    xgb_celltype_{all,clinical,morphology}_predictions.csv
    v2_all_models_results.csv  (point estimates for MIL models)
    lgbm_noblast_v2_test_probs.npy
    maxpool_v2_test_probs.npy
    abmil_v2_test_probs.npy
    transformer_mil_test_probs.npy
    data/original/test_set.xlsx  (true labels + group)

Outputs:
    results/bootstrap_ci.csv
    results/delong_test.csv
"""

import os, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc as sk_auc

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results', 'final')
OUTDIR  = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

N_BOOT  = 2000
SEED    = 42
rng     = np.random.default_rng(SEED)

# ── Load true labels + TTE from clinical CSVs ────────────────────────────────
test_meta = pd.read_csv(os.path.join(DATA, 'test_set_clinical.csv'),
                        dtype={'year': str, 'album_id': str})
test_meta['year']          = test_meta['year'].str.strip()
test_meta['album_id']      = test_meta['album_id'].astype(str).str.strip()
test_meta['label']         = test_meta['event'].fillna(0).astype(int)
test_meta['time_to_event'] = pd.to_numeric(test_meta['time_to_event'], errors='coerce')

def get_labels_for_probs(prob_array):
    """Assumes prob_array corresponds row-for-row with test_meta."""
    y = test_meta['label'].values
    assert len(y) == len(prob_array), f"Length mismatch: {len(y)} vs {len(prob_array)}"
    return y

# ── Helper functions ──────────────────────────────────────────────────────────

def prauc(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return sk_auc(rec, prec)

BETA2 = 10  # F-beta squared for F10 (still computed as a metric)

def _fbeta(tp, fp, fn, b2=BETA2):
    d = (1 + b2)*tp + b2*fn + fp
    return (1 + b2)*tp / d if d > 0 else 0.0

# ── F10-maximising threshold (consistent with 012 / 008) ─────────────────────
HORIZONS = [('1y', 1*365), ('2y', 2*365), ('3y', 3*365), ('5y', 5*365)]
DAYS_5Y  = 5 * 365
MAX_FPR  = 0.12   # FPR ceiling matching 008_xgboost_cox_celltype.py

def find_f10_threshold(scores, event, tte, days_5y=DAYS_5Y, n=600, max_fpr=MAX_FPR):
    """F10-maximising threshold using lenient labels (positive = event within 5 years),
    subject to a 12 % FPR ceiling.  Mirrors 008_xgboost_cox_celltype.py and 012."""
    has_5y = (event == 1) & (tte <= days_5y)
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
        v = _fbeta(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, float(t)
    return best_t

def bootstrap_all_metrics(has5y, p, threshold, n=N_BOOT):
    """Bootstrap all classification and ranking metrics at a fixed threshold.

    has5y : bool array — lenient positive class (event==1 AND tte<=5y).
            Used for TP/FP/FN/TN and derived metrics.
    p     : predicted probability array (same length as has5y).
    """
    n_samples = len(has5y)
    keys = ['auroc', 'prauc', 'prec', 'recall', 'specificity', 'npv', 'f1', 'f10']
    out  = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        hb  = has5y[idx]; pb = p[idx]
        if hb.sum() == 0 or hb.sum() == len(hb):
            continue
        yp = (pb >= threshold)
        tp = int(( yp &  hb).sum()); fp = int(( yp & ~hb).sum())
        fn = int((~yp &  hb).sum()); tn = int((~yp & ~hb).sum())
        prec = tp/(tp+fp) if tp+fp>0 else 0.0
        rec  = tp/(tp+fn) if tp+fn>0 else 0.0
        spec = tn/(tn+fp) if tn+fp>0 else 0.0
        npv  = tn/(tn+fn) if tn+fn>0 else 0.0
        f1   = 2*prec*rec/(prec+rec+1e-9)
        f10  = _fbeta(tp, fp, fn)
        try:
            au = roc_auc_score(hb.astype(int), pb)
        except Exception:
            au = np.nan
        try:
            pc, rc, _ = precision_recall_curve(hb.astype(int), pb)
            pau = sk_auc(rc, pc)
        except Exception:
            pau = np.nan
        out['auroc'].append(au);        out['prauc'].append(pau)
        out['prec'].append(prec);       out['recall'].append(rec)
        out['specificity'].append(spec); out['npv'].append(npv)
        out['f1'].append(f1);           out['f10'].append(f10)
    return {k: np.array(v) for k, v in out.items()}

def ci95(arr):
    return np.percentile(arr, 2.5), np.percentile(arr, 97.5)

# ── Harrell's C-index ─────────────────────────────────────────────────────────
def harrell_c_index(event, tte, scores):
    """Harrell's C-statistic for right-censored survival data.

    Permissible pair (i, j): event[i]==1 AND tte[j] > tte[i].
    Concordant if scores[i] > scores[j] (higher score = higher risk).
    Loops only over events — O(n_events × n).
    """
    event  = np.asarray(event,  dtype=bool)
    tte    = np.asarray(tte,    dtype=float)
    scores = np.asarray(scores, dtype=float)
    valid  = ~np.isnan(tte)
    event, tte, scores = event[valid], tte[valid], scores[valid]
    ev_idx = np.where(event)[0]
    if len(ev_idx) == 0:
        return np.nan
    concordant = permissible = 0.0
    for i in ev_idx:
        longer = tte > tte[i]
        n_j    = int(longer.sum())
        if n_j == 0:
            continue
        s_j        = scores[longer]
        concordant  += float((s_j < scores[i]).sum()) + 0.5 * float((s_j == scores[i]).sum())
        permissible += n_j
    return float(concordant / permissible) if permissible > 0 else np.nan

def cindex_ci_bootstrap(event, tte, scores, n=N_BOOT):
    """Bootstrap 95% CI for Harrell's C-index."""
    ns   = len(scores)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, ns, ns)
        c   = harrell_c_index(event[idx], tte[idx], scores[idx])
        if not np.isnan(c):
            vals.append(c)
    return np.array(vals)

def cindex_diff_pvalue(event_a, tte_a, s_ref, event_b, tte_b, s_comp, n=N_BOOT):
    """Bootstrap permutation p-value for C-index difference (ref − comp).

    When both models share the same patients (len matches), a single bootstrap
    resample is applied to both so the test is paired.
    """
    paired = (len(s_ref) == len(s_comp) == len(event_a) == len(tte_a)
              and len(event_b) == len(tte_b) == len(s_ref))
    ns = len(s_ref); diffs = []
    for _ in range(n):
        idx = rng.integers(0, ns, ns)
        c_r = harrell_c_index(event_a[idx], tte_a[idx], s_ref[idx])
        if paired:
            c_c = harrell_c_index(event_b[idx], tte_b[idx], s_comp[idx])
        else:
            idx2 = rng.integers(0, len(s_comp), len(s_comp))
            c_c  = harrell_c_index(event_b[idx2], tte_b[idx2], s_comp[idx2])
        if not (np.isnan(c_r) or np.isnan(c_c)):
            diffs.append(c_r - c_c)
    if not diffs:
        return np.nan
    diffs = np.array(diffs)
    p = 2.0 * min(float(np.mean(diffs > 0)), float(np.mean(diffs < 0)))
    return max(p, 1.0 / n)

# ── Paired bootstrap permutation p-value ─────────────────────────────────────
def _thresh_metric(has5y, scores, thr, metric):
    """Compute a threshold-dependent binary metric."""
    yp = scores >= thr
    tp = int(( yp &  has5y).sum()); fp = int(( yp & ~has5y).sum())
    fn = int((~yp &  has5y).sum()); tn = int((~yp & ~has5y).sum())
    if metric == 'sens':  return tp/(tp+fn)   if tp+fn>0 else 0.0
    if metric == 'spec':  return tn/(tn+fp)   if tn+fp>0 else 0.0
    if metric == 'ppv':   return tp/(tp+fp)   if tp+fp>0 else 0.0
    if metric == 'npv':   return tn/(tn+fn)   if tn+fn>0 else 0.0
    if metric == 'f1':
        pr = tp/(tp+fp) if tp+fp>0 else 0.0
        rc = tp/(tp+fn) if tp+fn>0 else 0.0
        return 2*pr*rc/(pr+rc+1e-9)
    if metric == 'f10':   return _fbeta(tp, fp, fn)
    if metric == 'prauc':
        try:
            pc, rc, _ = precision_recall_curve(has5y.astype(int), scores)
            return float(sk_auc(rc, pc))
        except Exception: return np.nan
    return np.nan

def bootstrap_diff_pvalue(has5y, s_ref, s_comp, thr_ref, thr_comp, metric, n=N_BOOT):
    """Two-sided bootstrap permutation p-value for binary/ranking metrics.
    Uses each model's own threshold for threshold-dependent metrics."""
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(has5y), len(has5y))
        hb  = has5y[idx]; sr = s_ref[idx]; sc = s_comp[idx]
        if hb.sum() == 0 or hb.sum() == len(hb): continue
        v_r = _thresh_metric(hb, sr, thr_ref,  metric)
        v_c = _thresh_metric(hb, sc, thr_comp, metric)
        if not (np.isnan(v_r) or np.isnan(v_c)):
            diffs.append(v_r - v_c)
    if not diffs: return np.nan
    diffs = np.array(diffs)
    p = 2.0 * min(float(np.mean(diffs > 0)), float(np.mean(diffs < 0)))
    return max(p, 1.0 / n)

# ── DeLong's test (fast covariance approach) ──────────────────────────────────

def delong_roc_variance(ground_truth, predictions):
    """
    Computes ROC AUC variance via the DeLong method.
    Based on Sun & Xu 2014 (fast DeLong).
    """
    order = (-predictions).argsort()
    label_1_count = int(ground_truth.sum())
    if label_1_count == 0 or label_1_count == len(ground_truth):
        return np.nan, np.nan

    # Placement values
    predictions_sorted = predictions[order]
    ground_truth_sorted = ground_truth[order]

    label_1_inds = np.where(ground_truth_sorted == 1)[0]
    label_0_inds = np.where(ground_truth_sorted == 0)[0]

    m = len(label_1_inds)
    n = len(label_0_inds)

    # Pairwise comparison
    v10 = np.zeros(m)
    v01 = np.zeros(n)
    for i, pos_idx in enumerate(label_1_inds):
        ties  = np.sum(predictions_sorted[label_0_inds] == predictions_sorted[pos_idx])
        lower = np.sum(predictions_sorted[label_0_inds]  < predictions_sorted[pos_idx])
        v10[i] = (lower + 0.5 * ties) / n

    for j, neg_idx in enumerate(label_0_inds):
        ties  = np.sum(predictions_sorted[label_1_inds] == predictions_sorted[neg_idx])
        higher = np.sum(predictions_sorted[label_1_inds] > predictions_sorted[neg_idx])
        v01[j] = (higher + 0.5 * ties) / m

    sx = np.var(v10, ddof=1) / m
    sy = np.var(v01, ddof=1) / n
    return sx + sy  # variance of AUC

def delong_test(y, p1, p2):
    """
    Two-sided DeLong test comparing AUC(p1) vs AUC(p2).
    Returns z, p_value, delta_AUC.
    """
    from scipy.stats import norm
    auc1 = roc_auc_score(y, p1)
    auc2 = roc_auc_score(y, p2)
    delta = auc1 - auc2

    var1 = delong_roc_variance(y, p1)
    var2 = delong_roc_variance(y, p2)

    # Covariance (shared patients — use simplified version)
    # For paired comparison, compute covariance
    order1 = (-p1).argsort(); order2 = (-p2).argsort()
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n = len(pos_idx), len(neg_idx)

    v10_1 = np.zeros(m); v10_2 = np.zeros(m)
    v01_1 = np.zeros(n); v01_2 = np.zeros(n)

    p1_pos = p1[pos_idx]; p1_neg = p1[neg_idx]
    p2_pos = p2[pos_idx]; p2_neg = p2[neg_idx]

    for i in range(m):
        ties1  = np.sum(p1_neg == p1_pos[i]); low1 = np.sum(p1_neg < p1_pos[i])
        v10_1[i] = (low1 + 0.5*ties1) / n
        ties2  = np.sum(p2_neg == p2_pos[i]); low2 = np.sum(p2_neg < p2_pos[i])
        v10_2[i] = (low2 + 0.5*ties2) / n
    for j in range(n):
        ties1  = np.sum(p1_pos == p1_neg[j]); high1 = np.sum(p1_pos > p1_neg[j])
        v01_1[j] = (high1 + 0.5*ties1) / m
        ties2  = np.sum(p2_pos == p2_neg[j]); high2 = np.sum(p2_pos > p2_neg[j])
        v01_2[j] = (high2 + 0.5*ties2) / m

    sx = np.cov(v10_1, v10_2, ddof=1)[0,1] / m
    sy = np.cov(v01_1, v01_2, ddof=1)[0,1] / n
    cov12 = sx + sy

    var_delta = var1 + var2 - 2*cov12
    if var_delta <= 0:
        return np.nan, np.nan, delta
    z = delta / np.sqrt(var_delta)
    p_val = 2 * norm.sf(abs(z))
    return z, p_val, delta

# ── Load validation labels + TTE (for threshold calibration) ─────────────────
val_meta = pd.read_csv(os.path.join(DATA, 'validation_set_clinical.csv'),
                       dtype={'year': str, 'album_id': str})
val_meta['year']          = val_meta['year'].str.strip()
val_meta['album_id']      = val_meta['album_id'].astype(str).str.strip()
val_meta['time_to_event'] = pd.to_numeric(val_meta['time_to_event'], errors='coerce')
y_va    = val_meta['event'].fillna(0).astype(int).values
tte_va  = val_meta['time_to_event'].values

y_te    = test_meta['label'].values
tte_te  = test_meta['time_to_event'].values

# ── Source registry ───────────────────────────────────────────────────────────
# Each entry: (display_name, te_p, te_lbl, te_tte, va_p, va_lbl, va_tte)
# te_tte / va_tte are time_to_event arrays needed for F10-maximising threshold.
sources = []

def _load_npy(path):
    if not os.path.exists(path): return None
    p = np.load(path)
    if p.ndim > 1: p = p[:, 1] if p.shape[1] > 1 else p.flatten()
    return p

# ── MIL-Cox models (npy) ─────────────────────────────────────────────────────
# Labels loaded from npy label files so array lengths match probs exactly.
_npy_entries = [
    ('ABMIL-Cox',             'abmil_cox',      'abmil_cox'),
    ('Transformer-Cox',       'transformer_cox','transformer_cox'),
    ('MaxPool-Cox',           'maxpool_cox',    'maxpool_cox'),
]
for name, subdir, prefix in _npy_entries:
    _rdir    = os.path.join(BASE, 'results', subdir)
    te_p     = _load_npy(os.path.join(_rdir, f'{prefix}_test_probs.npy'))
    va_p     = _load_npy(os.path.join(_rdir, f'{prefix}_val_probs.npy'))
    te_lbl_n = _load_npy(os.path.join(_rdir, f'{prefix}_test_labels.npy'))
    va_lbl_n = _load_npy(os.path.join(_rdir, f'{prefix}_val_labels.npy'))
    if te_p is None:
        print(f'  [skip] {name}: test probs not found'); continue
    _te_lbl = te_lbl_n.astype(int) if (te_lbl_n is not None and len(te_lbl_n) == len(te_p)) else y_te[:len(te_p)]
    _va_lbl = va_lbl_n.astype(int) if (va_lbl_n is not None and va_p is not None and len(va_lbl_n) == len(va_p)) else (y_va[:len(va_p)] if va_p is not None else y_va)
    _te_tte = tte_te[:len(te_p)] if len(tte_te) >= len(te_p) else tte_te
    _va_tte = tte_va[:len(va_p)] if (va_p is not None and len(tte_va) >= len(va_p)) else tte_va
    sources.append((name, te_p, _te_lbl, _te_tte, va_p, _va_lbl, _va_tte))
    print(f'  Loaded {name}: test={len(te_p)}' + (f', val={len(va_p)}' if va_p is not None else ''))

# ── XGBoost-Cox celltype from combined prediction CSV (014) ───────────────────
# Loaded from CSV (not npy) so that val and test rows are properly aligned by
# year+album_id — npy arrays can be shorter than val_meta when patients without
# cell features are excluded, causing a length mismatch.
_cox_pred_csv = os.path.join(BASE, 'results', 'xgboost_cox', 'xgb_cox_celltype_predictions.csv')
if os.path.exists(_cox_pred_csv):
    _cox_df = pd.read_csv(_cox_pred_csv, dtype={'year': str, 'album_id': str})
    _cox_df['year']     = _cox_df['year'].str.strip()
    _cox_df['album_id'] = _cox_df['album_id'].astype(str).str.strip()
    if 'event' not in _cox_df.columns and 'true_label' in _cox_df.columns:
        _cox_df['event'] = _cox_df['true_label']
    # Join clinical data if time_to_event or event is missing (mirrors 012's approach)
    if 'time_to_event' not in _cox_df.columns or 'event' not in _cox_df.columns:
        print('  [INFO] time_to_event/event missing from predictions CSV — joining clinical data')
        _clin_va = pd.read_csv(os.path.join(DATA, 'validation_set_clinical.csv'),
                               dtype={'year': str, 'album_id': str})
        _clin_te = pd.read_csv(os.path.join(DATA, 'test_set_clinical.csv'),
                               dtype={'year': str, 'album_id': str})
        for _c in (_clin_va, _clin_te):
            _c['year']          = _c['year'].str.strip()
            _c['album_id']      = _c['album_id'].astype(str).str.strip()
            _c['event']         = pd.to_numeric(_c['event'], errors='coerce').fillna(0)
            _c['time_to_event'] = pd.to_numeric(_c['time_to_event'], errors='coerce')
        _clin = pd.concat([
            _clin_va[['year', 'album_id', 'event', 'time_to_event']],
            _clin_te[['year', 'album_id', 'event', 'time_to_event']],
        ], ignore_index=True).drop_duplicates(subset=['year', 'album_id'])
        for _col in ['event', 'time_to_event']:
            if _col in _cox_df.columns:
                _cox_df = _cox_df.drop(columns=[_col])
        _cox_df = _cox_df.merge(_clin, on=['year', 'album_id'], how='left')
    _cox_df['time_to_event'] = pd.to_numeric(_cox_df['time_to_event'], errors='coerce')
    _cox_df['event']         = pd.to_numeric(_cox_df['event'], errors='coerce').fillna(0)
    for _cname, _pcol in [('XGBoost-Cox — All',        'prob_all'),
                           ('XGBoost-Cox — Clinical',   'prob_clin'),
                           ('XGBoost-Cox — Morphology', 'prob_morph')]:
        if _pcol not in _cox_df.columns:
            print(f'  [skip] {_cname}: {_pcol} not in prediction CSV'); continue
        _te = _cox_df[_cox_df['split'] == 'test']
        _va = _cox_df[_cox_df['split'] == 'validation']
        if len(_te) == 0:
            print(f'  [skip] {_cname}: no test rows in prediction CSV'); continue
        _te_p   = _te[_pcol].values
        _va_p   = _va[_pcol].values            if len(_va) > 0 else None
        _te_lbl = pd.to_numeric(_te['event'], errors='coerce').fillna(0).values.astype(int)
        _va_lbl = pd.to_numeric(_va['event'], errors='coerce').fillna(0).values.astype(int) \
                  if len(_va) > 0 else y_va
        _te_tte = pd.to_numeric(_te['time_to_event'], errors='coerce').values
        _va_tte = pd.to_numeric(_va['time_to_event'], errors='coerce').values \
                  if len(_va) > 0 else tte_va
        sources.append((_cname, _te_p, _te_lbl, _te_tte, _va_p, _va_lbl, _va_tte))
        print(f'  Loaded {_cname} (CSV): test={len(_te_p)}, val={len(_va_p) if _va_p is not None else 0}')
else:
    print(f'  [skip] XGBoost-Cox prediction CSV not found — run 014 first')

# ── XGBoost-Cox sensitivity (npy) ─────────────────────────────────────────────
# Labels are also loaded from npy so array lengths match the probs exactly.
_cox_sens_entries = [
    ('XGBoost-Cox Sens — All',        'xgb_cox_sens_all'),
    ('XGBoost-Cox Sens — Clinical',   'xgb_cox_sens_clinical'),
    ('XGBoost-Cox Sens — Morphology', 'xgb_cox_sens_morphology'),
]
for name, prefix in _cox_sens_entries:
    te_p     = _load_npy(os.path.join(BASE, 'results', 'xgboost_cox', f'{prefix}_test_probs.npy'))
    va_p     = _load_npy(os.path.join(BASE, 'results', 'xgboost_cox', f'{prefix}_val_probs.npy'))
    te_lbl_n = _load_npy(os.path.join(BASE, 'results', 'xgboost_cox', f'{prefix}_test_labels.npy'))
    va_lbl_n = _load_npy(os.path.join(BASE, 'results', 'xgboost_cox', f'{prefix}_val_labels.npy'))
    if te_p is None:
        print(f'  [skip] {name}: test probs not found'); continue
    # Use npy labels when lengths are consistent; fall back truncated to prob length
    _te_lbl = te_lbl_n.astype(int) if (te_lbl_n is not None and len(te_lbl_n) == len(te_p)) else y_te[:len(te_p)]
    _va_lbl = va_lbl_n.astype(int) if (va_lbl_n is not None and va_p is not None and len(va_lbl_n) == len(va_p)) else (y_va[:len(va_p)] if va_p is not None else y_va)
    # TTE must be row-aligned with the probs; use clinical arrays (same order assumed)
    _te_tte = tte_te[:len(te_p)] if len(tte_te) >= len(te_p) else tte_te
    _va_tte = tte_va[:len(va_p)] if (va_p is not None and len(tte_va) >= len(va_p)) else tte_va
    sources.append((name, te_p, _te_lbl, _te_tte, va_p, _va_lbl, _va_tte))
    print(f'  Loaded {name}: test={len(te_p)}' + (f', val={len(va_p)}' if va_p is not None else ''))

# ── XGBoost celltype + sensitivity (prediction CSVs) ─────────────────────────
_csv_entries = [
    ('XGBoost — Clinical',          os.path.join(BASE, 'results', 'xgboost',             'xgb_celltype_clinical_predictions.csv')),
    ('XGBoost — Morphology',        os.path.join(BASE, 'results', 'xgboost',             'xgb_celltype_morphology_predictions.csv')),
    ('XGBoost — All',               os.path.join(BASE, 'results', 'xgboost',             'xgb_celltype_all_predictions.csv')),
    ('XGBoost Sens — Clinical',     os.path.join(BASE, 'results', 'xgboost_sensitivity', 'xgb_sens_clinical_predictions.csv')),
    ('XGBoost Sens — Morphology',   os.path.join(BASE, 'results', 'xgboost_sensitivity', 'xgb_sens_morphology_predictions.csv')),
    ('XGBoost Sens — All',          os.path.join(BASE, 'results', 'xgboost_sensitivity', 'xgb_sens_all_predictions.csv')),
]
for name, path in _csv_entries:
    if not os.path.exists(path):
        print(f'  [skip] {name}: {path} not found'); continue
    preds = pd.read_csv(path)
    prob_col = 'prob' if 'prob' in preds.columns else \
               next((c for c in preds.columns if 'prob' in c.lower()), None)
    if prob_col is None:
        print(f'  [skip] {name}: no prob column'); continue
    te_rows = preds[preds['split'] == 'test']
    va_rows = preds[preds['split'] == 'validation']
    te_p   = te_rows[prob_col].values
    va_p   = va_rows[prob_col].values if len(va_rows) > 0 else None
    te_lbl = te_rows['true_label'].values if 'true_label' in te_rows.columns else y_te[:len(te_p)]
    va_lbl = va_rows['true_label'].values if ('true_label' in va_rows.columns and va_p is not None) else y_va[:len(va_p)] if va_p is not None else y_va
    # TTE: prefer column in CSV, fall back to clinical arrays (assumes same row order)
    _te_tte = pd.to_numeric(te_rows['time_to_event'], errors='coerce').values \
              if 'time_to_event' in te_rows.columns else tte_te[:len(te_p)]
    _va_tte = pd.to_numeric(va_rows['time_to_event'], errors='coerce').values \
              if ('time_to_event' in va_rows.columns and va_p is not None) else \
              tte_va[:len(va_p)] if va_p is not None else tte_va
    sources.append((name, te_p, te_lbl, _te_tte, va_p, va_lbl, _va_tte))
    print(f'  Loaded {name}: test={len(te_p)}, val={len(va_p) if va_p is not None else 0}')

print(f'\nTotal models: {len(sources)}')

# ── Bootstrap all metrics ─────────────────────────────────────────────────────
print(f'\nComputing bootstrap CIs (n={N_BOOT}) for all metrics …')
rows = []

for name, te_p, te_lbl, te_tte, va_p, va_lbl, va_tte in sources:
    if len(te_p) != len(te_lbl):
        print(f'  [skip] {name}: test length mismatch ({len(te_p)} vs {len(te_lbl)})')
        continue

    # Determine threshold: F10-maximising on validation set (consistent with 012 / 008)
    _va_tte_ok = (va_p is not None and va_lbl is not None
                  and va_tte is not None
                  and len(va_p) == len(va_lbl) == len(va_tte)
                  and not np.all(np.isnan(va_tte)))
    if _va_tte_ok:
        thr = find_f10_threshold(va_p, va_lbl.astype(int), va_tte)
        thr_src = 'val (F10, 12% FPR cap)'
    else:
        thr = find_f10_threshold(te_p, te_lbl.astype(int), te_tte)
        thr_src = 'test (no val probs — F10, 12% FPR cap)'

    # Lenient positive class: event==1 AND tte<=5y (matches 012_confusion_matrices.py)
    has5y_te = (te_lbl == 1) & (te_tte <= DAYS_5Y)

    # Point estimates
    yp_te = te_p >= thr
    tp = int(( yp_te &  has5y_te).sum()); fp = int(( yp_te & ~has5y_te).sum())
    fn = int((~yp_te &  has5y_te).sum()); tn = int((~yp_te & ~has5y_te).sum())
    prec = tp/(tp+fp) if tp+fp>0 else 0.0
    rec  = tp/(tp+fn) if tp+fn>0 else 0.0
    spec = tn/(tn+fp) if tn+fp>0 else 0.0
    npv  = tn/(tn+fn) if tn+fn>0 else 0.0
    f1   = 2*prec*rec/(prec+rec+1e-9)
    f10  = _fbeta(tp, fp, fn)
    try:    auroc_pt = float(roc_auc_score(has5y_te.astype(int), te_p))
    except: auroc_pt = float('nan')
    try:
        pc, rc, _ = precision_recall_curve(has5y_te.astype(int), te_p)
        prauc_pt = float(sk_auc(rc, pc))
    except:
        prauc_pt = float('nan')

    # Bootstrap
    boot = bootstrap_all_metrics(has5y_te, te_p, thr)

    # C-index (uses full event + TTE, not the binary 5y label)
    cindex_pt = harrell_c_index(te_lbl.astype(int), te_tte, te_p)
    cindex_boot = cindex_ci_bootstrap(te_lbl.astype(int), te_tte, te_p)

    row = {'model': name, 'threshold': round(thr, 4), 'threshold_source': thr_src,
           'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}
    for metric, pt_val in [('auroc', auroc_pt), ('prauc', prauc_pt), ('prec', prec),
                            ('recall', rec), ('specificity', spec), ('npv', npv),
                            ('f1', f1), ('f10', f10)]:
        lo, hi = ci95(boot[metric])
        row[metric]           = round(pt_val, 4)
        row[f'{metric}_lo95'] = round(float(lo), 4)
        row[f'{metric}_hi95'] = round(float(hi), 4)
    # C-index CI
    row['cindex'] = round(float(cindex_pt), 4) if not np.isnan(cindex_pt) else np.nan
    if len(cindex_boot) > 0:
        lo, hi = ci95(cindex_boot)
        row['cindex_lo95'] = round(float(lo), 4)
        row['cindex_hi95'] = round(float(hi), 4)
    else:
        row['cindex_lo95'] = row['cindex_hi95'] = np.nan
    rows.append(row)

    print(f'  {name} (thr={thr:.3f} from {thr_src}):')
    print(f'    AUROC  {auroc_pt:.3f} [{ci95(boot["auroc"])[0]:.3f}–{ci95(boot["auroc"])[1]:.3f}]'
          f'  PRAUC  {prauc_pt:.3f} [{ci95(boot["prauc"])[0]:.3f}–{ci95(boot["prauc"])[1]:.3f}]')
    print(f'    Prec   {prec:.3f} [{ci95(boot["prec"])[0]:.3f}–{ci95(boot["prec"])[1]:.3f}]'
          f'  Recall {rec:.3f} [{ci95(boot["recall"])[0]:.3f}–{ci95(boot["recall"])[1]:.3f}]'
          f'  F10    {f10:.3f} [{ci95(boot["f10"])[0]:.3f}–{ci95(boot["f10"])[1]:.3f}]')

ci_df = pd.DataFrame(rows)
ci_df.to_csv(f'{OUTDIR}/bootstrap_ci.csv', index=False)
print(f'\nSaved: {OUTDIR}/bootstrap_ci.csv  ({len(ci_df)} models × {len(ci_df.columns)} columns)')

# ── Pairwise statistical comparisons ─────────────────────────────────────────
# Build a lookup: name → (te_p, has5y_te, thr)
_all_models = {}
for name, te_p, te_lbl, te_tte, va_p, va_lbl, va_tte in sources:
    _has5y = (te_lbl == 1) & (te_tte <= DAYS_5Y)
    # Recover threshold (same logic as bootstrap loop above)
    _va_ok = (va_p is not None and va_lbl is not None and va_tte is not None
              and len(va_p) == len(va_lbl) == len(va_tte)
              and not np.all(np.isnan(va_tte)))
    _thr = (find_f10_threshold(va_p, va_lbl.astype(int), va_tte) if _va_ok
            else find_f10_threshold(te_p, te_lbl.astype(int), te_tte))
    _all_models[name] = (te_p, _has5y, _thr, te_lbl.astype(int), te_tte)

COMPARE_METRICS = ['auroc', 'prauc', 'sens', 'spec', 'ppv', 'npv', 'f1', 'f10']

def _run_comparison(a_name, b_name, has5y, a_p, a_thr, b_p, b_thr, out_rows, label='',
                    a_event=None, a_tte=None, b_event=None, b_tte=None):
    """Run DeLong (AUROC) + bootstrap permutation for all metrics + C-index."""
    row = {'comparison': f'{a_name} vs {b_name}'}
    if label:
        row['comparison'] = f'[{label}] {row["comparison"]}'
    # AUROC — DeLong
    try:
        z, pval, delta = delong_test(has5y.astype(int), a_p, b_p)
        row['delta_auroc'] = round(delta, 4)
        row['z_auroc']     = round(float(z), 3) if not np.isnan(z) else np.nan
        row['p_auroc']     = round(float(pval), 4) if not np.isnan(pval) else np.nan
    except Exception as e:
        row['delta_auroc'] = row['z_auroc'] = row['p_auroc'] = np.nan
        print(f'    DeLong failed: {e}')
    # Other metrics — bootstrap permutation
    for metric in ['prauc', 'sens', 'spec', 'ppv', 'npv', 'f1', 'f10']:
        v_a = _thresh_metric(has5y, a_p, a_thr, metric)
        v_b = _thresh_metric(has5y, b_p, b_thr, metric)
        row[f'delta_{metric}'] = round(v_a - v_b, 4) if not (np.isnan(v_a) or np.isnan(v_b)) else np.nan
        row[f'p_{metric}']     = round(
            bootstrap_diff_pvalue(has5y, a_p, b_p, a_thr, b_thr, metric), 4)
    # C-index — bootstrap permutation (requires event + TTE)
    if a_event is not None and a_tte is not None and b_event is not None and b_tte is not None:
        c_a = harrell_c_index(a_event, a_tte, a_p)
        c_b = harrell_c_index(b_event, b_tte, b_p)
        row['delta_cindex'] = round(c_a - c_b, 4) if not (np.isnan(c_a) or np.isnan(c_b)) else np.nan
        row['p_cindex']     = round(
            cindex_diff_pvalue(a_event, a_tte, a_p, b_event, b_tte, b_p), 4)
    else:
        row['delta_cindex'] = row['p_cindex'] = np.nan
    out_rows.append(row)
    _fmt = lambda p: ('p<0.001' if p < 0.001 else f'p={p:.3f}') if not np.isnan(p) else 'n/a'
    print(f'  {a_name} vs {b_name}:  '
          f'AUROC {_fmt(row["p_auroc"])}  C-idx {_fmt(row["p_cindex"])}  '
          f'Sens {_fmt(row["p_sens"])}  Spec {_fmt(row["p_spec"])}  '
          f'PPV {_fmt(row["p_ppv"])}  NPV {_fmt(row["p_npv"])}  '
          f'F1 {_fmt(row["p_f1"])}  F10 {_fmt(row["p_f10"])}')

pairwise_rows = []

# 1) XGBoost-Cox All / Clinical / Morphology — pairwise (share same test patients)
print('\nPairwise comparisons — XGBoost-Cox pairwise …')
_cox_names = ['XGBoost-Cox — All', 'XGBoost-Cox — Clinical', 'XGBoost-Cox — Morphology']
_cox_avail = [n for n in _cox_names if n in _all_models]
for i, a_name in enumerate(_cox_avail):
    for b_name in _cox_avail[i+1:]:
        a_p, a_has5y, a_thr, a_ev, a_tte2 = _all_models[a_name]
        b_p, b_has5y, b_thr, b_ev, b_tte2 = _all_models[b_name]
        if len(a_p) != len(b_p):
            print(f'  [skip] {a_name} vs {b_name}: length mismatch'); continue
        _run_comparison(a_name, b_name, a_has5y, a_p, a_thr, b_p, b_thr, pairwise_rows,
                        a_event=a_ev, a_tte=a_tte2, b_event=b_ev, b_tte=b_tte2)

# 2) XGBoost-Cox All vs every other model
ref_name = 'XGBoost-Cox — All'
print(f'\nPairwise comparisons — {ref_name} vs all …')
if ref_name in _all_models:
    ref_p, ref_has5y, ref_thr, ref_ev, ref_tte2 = _all_models[ref_name]
    for name, te_p, te_lbl, te_tte, va_p, va_lbl, va_tte in sources:
        if name in _cox_names:
            continue
        if name not in _all_models: continue
        comp_p, comp_has5y, comp_thr, comp_ev, comp_tte2 = _all_models[name]
        if len(ref_p) != len(comp_p):
            print(f'  [skip] {name}: length mismatch with {ref_name}'); continue
        _run_comparison(ref_name, name, ref_has5y, ref_p, ref_thr, comp_p, comp_thr, pairwise_rows,
                        a_event=ref_ev, a_tte=ref_tte2, b_event=comp_ev, b_tte=comp_tte2)
else:
    print(f'  {ref_name} not loaded — skipping comparisons')

pairwise_df = pd.DataFrame(pairwise_rows)
pairwise_df.to_csv(f'{OUTDIR}/pairwise_stats.csv', index=False)
# Also keep legacy delong_test.csv (AUROC only subset)
delong_cols = ['comparison', 'delta_auroc', 'z_auroc', 'p_auroc']
pairwise_df[[c for c in delong_cols if c in pairwise_df.columns]].rename(
    columns={'z_auroc': 'z_stat', 'p_auroc': 'p_value'}
).to_csv(f'{OUTDIR}/delong_test.csv', index=False)
print(f'\nSaved: {OUTDIR}/pairwise_stats.csv  ({len(pairwise_df)} comparisons)')
print(f'Saved: {OUTDIR}/delong_test.csv  (AUROC only, legacy)')

# ══════════════════════════════════════════════════════════════════════════════
# PATIENT-LEVEL ANALYSIS — one randomly-selected sample per patient
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('Patient-level analysis — deduplicating to one sample per patient')
print('='*65)

# Load henkilotunnus for test and val sets from Theerin CSVs
_theerin_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(BASE))),
                            'data', 'Preleukemia_mgg', 'clinical_data', 'Theerin')
_hetu_dfs = []
for _split_fn in ['training_set.csv', 'validation_set.csv', 'test_set.csv']:
    _fp = os.path.join(_theerin_dir, _split_fn)
    if os.path.exists(_fp):
        _hetu_dfs.append(pd.read_csv(_fp, usecols=['year', 'album_id', 'henkilotunnus'],
                                     dtype={'year': str, 'album_id': str}))
if not _hetu_dfs:
    print('  [skip] No Theerin CSVs found — skipping patient-level analysis')
else:
    _hetu_df = pd.concat(_hetu_dfs, ignore_index=True).drop_duplicates(subset=['year', 'album_id'])
    _hetu_df['year']     = _hetu_df['year'].str.strip()
    _hetu_df['album_id'] = _hetu_df['album_id'].astype(str).str.strip()

    # Attach henkilotunnus to test_meta
    _test_meta_h = test_meta.copy()
    _test_meta_h = _test_meta_h.merge(_hetu_df[['year', 'album_id', 'henkilotunnus']],
                                       on=['year', 'album_id'], how='left')
    _test_meta_h['henkilotunnus'] = _test_meta_h['henkilotunnus'].fillna(
        _test_meta_h['album_id'].astype(str))
    n_missing_hetu = _test_meta_h['henkilotunnus'].isna().sum()
    if n_missing_hetu:
        print(f'  [WARN] {n_missing_hetu} test rows missing henkilotunnus — using album_id as fallback')

    def _patient_aggregated(meta_df, probs, lbl, tte):
        """Aggregate to one row per patient by mean score.

        Score  : mean across all samples for the patient.
        label  : max (1 if any sample had event==1).
        tte    : min (earliest time-to-event / censoring across samples).

        Assumes the first min(len(probs), len(meta_df)) rows of meta_df
        correspond row-for-row with probs / lbl / tte.
        """
        n = min(len(probs), len(meta_df))
        df = meta_df.iloc[:n].copy().reset_index(drop=True)
        df['_score'] = probs[:n]
        df['_lbl']   = lbl[:n]
        df['_tte']   = tte[:n]
        agg = (df.groupby('henkilotunnus', sort=False)
                 .agg(_score=('_score', 'mean'),
                      _lbl  =('_lbl',   'max'),
                      _tte  =('_tte',   'min'))
                 .reset_index())
        return (agg['_score'].values,
                agg['_lbl'].values.astype(int),
                agg['_tte'].values)

    patient_rows = []
    _all_models_pat = {}

    for name, te_p, te_lbl, te_tte, va_p, va_lbl, va_tte in sources:
        if len(te_p) != len(te_lbl): continue

        # Aggregate to patient level: mean score, max event, min TTE
        p_te_p, p_te_lbl, p_te_tte = _patient_aggregated(
            _test_meta_h, te_p, te_lbl.astype(int), te_tte)
        p_has5y = (p_te_lbl == 1) & (p_te_tte <= DAYS_5Y)

        # Threshold: recompute on the same validation set (unchanged)
        _va_ok = (va_p is not None and va_lbl is not None and va_tte is not None
                  and len(va_p) == len(va_lbl) == len(va_tte)
                  and not np.all(np.isnan(va_tte)))
        _thr = (find_f10_threshold(va_p, va_lbl.astype(int), va_tte) if _va_ok
                else find_f10_threshold(p_te_p, p_te_lbl.astype(int), p_te_tte))

        _all_models_pat[name] = (p_te_p, p_has5y, _thr, p_te_lbl.astype(int), p_te_tte)

        # Point estimates
        yp = p_te_p >= _thr
        tp = int(( yp &  p_has5y).sum()); fp = int(( yp & ~p_has5y).sum())
        fn = int((~yp &  p_has5y).sum()); tn = int((~yp & ~p_has5y).sum())
        prec_pt = tp/(tp+fp) if tp+fp>0 else 0.0
        rec_pt  = tp/(tp+fn) if tp+fn>0 else 0.0
        spec_pt = tn/(tn+fp) if tn+fp>0 else 0.0
        npv_pt  = tn/(tn+fn) if tn+fn>0 else 0.0
        f1_pt   = 2*prec_pt*rec_pt/(prec_pt+rec_pt+1e-9)
        f10_pt  = _fbeta(tp, fp, fn)
        try:    auroc_pt = float(roc_auc_score(p_has5y.astype(int), p_te_p))
        except: auroc_pt = float('nan')
        try:
            pc, rc, _ = precision_recall_curve(p_has5y.astype(int), p_te_p)
            prauc_pt  = float(sk_auc(rc, pc))
        except: prauc_pt = float('nan')

        # C-index (patient level)
        cindex_pt_p   = harrell_c_index(p_te_lbl.astype(int), p_te_tte, p_te_p)
        cindex_boot_p = cindex_ci_bootstrap(p_te_lbl.astype(int), p_te_tte, p_te_p)

        # Bootstrap CI at patient level (resample patients)
        boot_p = bootstrap_all_metrics(p_has5y, p_te_p, _thr)
        prow = {'model': name, 'n_patients': len(p_te_p),
                'threshold': round(_thr, 4), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}
        for metric, pt_val in [('auroc', auroc_pt), ('prauc', prauc_pt), ('prec', prec_pt),
                                ('recall', rec_pt), ('specificity', spec_pt), ('npv', npv_pt),
                                ('f1', f1_pt), ('f10', f10_pt)]:
            lo, hi = ci95(boot_p[metric])
            prow[metric]           = round(pt_val, 4)
            prow[f'{metric}_lo95'] = round(float(lo), 4)
            prow[f'{metric}_hi95'] = round(float(hi), 4)
        prow['cindex'] = round(float(cindex_pt_p), 4) if not np.isnan(cindex_pt_p) else np.nan
        if len(cindex_boot_p) > 0:
            lo, hi = ci95(cindex_boot_p)
            prow['cindex_lo95'] = round(float(lo), 4)
            prow['cindex_hi95'] = round(float(hi), 4)
        else:
            prow['cindex_lo95'] = prow['cindex_hi95'] = np.nan
        patient_rows.append(prow)
        print(f'  {name}: n_patients={len(p_te_p)}  '
              f'AUROC={auroc_pt:.3f} [{ci95(boot_p["auroc"])[0]:.3f}–{ci95(boot_p["auroc"])[1]:.3f}]  '
              f'Sens={rec_pt:.3f}  Spec={spec_pt:.3f}')

    # Save patient-level CIs
    pat_ci_df = pd.DataFrame(patient_rows)
    pat_ci_df.to_csv(f'{OUTDIR}/bootstrap_ci_patient.csv', index=False)
    print(f'\nSaved: {OUTDIR}/bootstrap_ci_patient.csv  ({len(pat_ci_df)} models)')

    # Patient-level pairwise comparisons vs XGBoost-Cox All
    print(f'\nPatient-level pairwise comparisons …')
    pairwise_pat_rows = []

    _cox_avail_pat = [n for n in _cox_names if n in _all_models_pat]
    for i, a_name in enumerate(_cox_avail_pat):
        for b_name in _cox_avail_pat[i+1:]:
            a_p_p, a_h5_p, a_t_p, a_ev_p, a_tte_p = _all_models_pat[a_name]
            b_p_p, b_h5_p, b_t_p, b_ev_p, b_tte_p = _all_models_pat[b_name]
            if len(a_p_p) != len(b_p_p):
                print(f'  [skip] {a_name} vs {b_name}: patient subset size mismatch'); continue
            _run_comparison(a_name, b_name, a_h5_p, a_p_p, a_t_p, b_p_p, b_t_p,
                            pairwise_pat_rows, label='patient',
                            a_event=a_ev_p, a_tte=a_tte_p, b_event=b_ev_p, b_tte=b_tte_p)

    if ref_name in _all_models_pat:
        ref_p_p, ref_h5_p, ref_t_p, ref_ev_p, ref_tte_p = _all_models_pat[ref_name]
        for name in _all_models_pat:
            if name in _cox_names: continue
            comp_p_p, comp_h5_p, comp_t_p, comp_ev_p, comp_tte_p = _all_models_pat[name]
            if len(ref_p_p) != len(comp_p_p):
                print(f'  [skip] {name}: patient subset size mismatch'); continue
            _run_comparison(ref_name, name, ref_h5_p, ref_p_p, ref_t_p,
                            comp_p_p, comp_t_p, pairwise_pat_rows, label='patient',
                            a_event=ref_ev_p, a_tte=ref_tte_p,
                            b_event=comp_ev_p, b_tte=comp_tte_p)

    if pairwise_pat_rows:
        pat_pw_df = pd.DataFrame(pairwise_pat_rows)
        pat_pw_df.to_csv(f'{OUTDIR}/pairwise_stats_patient.csv', index=False)
        print(f'Saved: {OUTDIR}/pairwise_stats_patient.csv  ({len(pat_pw_df)} comparisons)')

print('\nDone.')
