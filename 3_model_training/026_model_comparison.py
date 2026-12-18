"""
026_model_comparison.py
========================
Compare XGBoost-Cox (All) as reference against ablations (Clinical, Morphology)
and other MIL-Cox frameworks (ABMIL-Cox, Transformer-Cox, MaxPool-Cox).

Metrics
-------
  C-index      : full follow-up | point estimate + 95% bootstrap CI
                 paired bootstrap difference p-value vs reference
  AUROC        : 1-year horizon (lenient labels) | bootstrap CI + DeLong p-value
  PRAUC        : 1-year horizon | bootstrap CI + bootstrap difference p-value
  F10 score    : 1-year horizon | bootstrap CI + bootstrap difference p-value

Lenient 1-year label definition (consistent with 012/021):
  positive  = event within 5 years (regardless of horizon)
  negative  = no 5y event AND followed past 1 year
  excluded  = censored before 1 year OR 5y event not observed

Threshold: Youden-sum from validation set (consistent with 012/018/021).

Outputs
-------
  results/figures/comparison_roc_1y.png
  results/figures/comparison_pr_1y.png
  results/figures/comparison_cindex_forest.png
  results/figures/comparison_f10_bar.png
  results/model_comparison_stats.csv

Usage:
    python scripts/remote/027_model_comparison.py
"""

import os, warnings, functools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
from lifelines.utils import concordance_index

warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
FIGURES = os.path.join(BASE, 'results', 'figures')
os.makedirs(FIGURES, exist_ok=True)

N_BOOT    = 1000
SEED      = 42
BETA2     = 10
DAYS_5Y   = 5 * 365
DAYS_1Y   = 365
HORIZONS  = [('1y', 365), ('2y', 730), ('3y', 1095), ('5y', 1825)]
REFERENCE = 'XGBoost-Cox — All'

rng = np.random.default_rng(SEED)

# ── Colour palette ─────────────────────────────────────────────────────────────
REF_COLOR   = '#e05c2b'
OTHER_COLOR = '#4472c4'
PALETTE = [
    '#4472c4', '#70ad47', '#ffc000', '#e05c2b', '#7030a0', '#00b0f0',
]

# ── Lenient 1-year labels ──────────────────────────────────────────────────────
def make_1y_labels(times, events):
    """Return (labels[eligible], eligible_mask).

    positive  = event within 5y (lenient TP)
    negative  = no 5y event AND TTE > 1y
    excluded  = everything else
    """
    times  = np.asarray(times,  dtype=float)
    events = np.asarray(events, dtype=int)
    has_5y   = (events == 1) & (times <= DAYS_5Y)
    neg_1y   = ~has_5y & (times > DAYS_1Y)
    eligible = has_5y | neg_1y
    return has_5y[eligible].astype(int), eligible


# ── F10-maximising threshold (12 % FPR ceiling) ───────────────────────────────
MAX_FPR = 0.12   # FPR ceiling matching 008_xgboost_cox_celltype.py

def _f_beta_027(tp, fp, fn, b2=BETA2):
    d = (1 + b2)*tp + b2*fn + fp
    return (1 + b2)*tp / d if d > 0 else 0.0

def find_f10_threshold(scores, events, times, days_5y=DAYS_5Y,
                       n=600, max_fpr=MAX_FPR):
    """F10-maximising threshold using lenient labels (positive = event within 5 years),
    subject to a 12 % FPR ceiling.  Mirrors 008_xgboost_cox_celltype.py."""
    scores = np.asarray(scores, dtype=float)
    events = np.asarray(events, dtype=int)
    times  = np.asarray(times,  dtype=float)
    has_5y = (events == 1) & (times <= days_5y)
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
        v = _f_beta_027(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, float(t)
    return best_t


# ── Metric helpers ─────────────────────────────────────────────────────────────
def auroc_fn(y, s):
    return float(roc_auc_score(y, s))

def prauc_fn(y, s):
    pc, rc, _ = precision_recall_curve(y, s)
    return float(auc(rc, pc))

def f10_fn(y, s, thr):
    yp = (s >= thr).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    d  = (1 + BETA2) * tp + BETA2 * fn + fp
    return (1 + BETA2) * tp / d if d > 0 else 0.0


# ── Bootstrap CI ──────────────────────────────────────────────────────────────
def bootstrap_metric_ci(y, scores, metric_fn, n=N_BOOT):
    pt = metric_fn(y, scores)
    boot = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb, sb = y[idx], scores[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        try:
            boot.append(metric_fn(yb, sb))
        except Exception:
            pass
    if not boot:
        return pt, np.nan, np.nan
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return pt, float(lo), float(hi)


def bootstrap_diff_pvalue(y, s_ref, s_comp, metric_fn, n=N_BOOT):
    """Two-sided bootstrap p-value for H0: metric(ref) == metric(comp)."""
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb, sr, sc = y[idx], s_ref[idx], s_comp[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        try:
            diffs.append(metric_fn(yb, sr) - metric_fn(yb, sc))
        except Exception:
            pass
    if not diffs:
        return np.nan
    diffs = np.array(diffs)
    p = 2.0 * min(float(np.mean(diffs > 0)), float(np.mean(diffs < 0)))
    return max(p, 1.0 / n)


# ── C-index bootstrap ──────────────────────────────────────────────────────────
def cindex_bootstrap_ci(scores, times, events, n=N_BOOT):
    valid = np.isfinite(times) & np.isfinite(scores)
    s, t, e = scores[valid], times[valid], events[valid]
    if e.sum() == 0:
        return np.nan, np.nan, np.nan
    try:
        ci = concordance_index(t, -s, e)
    except Exception:
        return np.nan, np.nan, np.nan
    boot = []
    for _ in range(n):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() == 0:
            continue
        try:
            boot.append(concordance_index(t[idx], -s[idx], e[idx]))
        except Exception:
            pass
    if not boot:
        return ci, np.nan, np.nan
    return ci, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def cindex_diff_pvalue(s_ref, s_comp, times, events, n=N_BOOT):
    valid = np.isfinite(times)
    sr, sc, t, e = s_ref[valid], s_comp[valid], times[valid], events[valid]
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() == 0:
            continue
        try:
            diffs.append(
                concordance_index(t[idx], -sr[idx], e[idx]) -
                concordance_index(t[idx], -sc[idx], e[idx])
            )
        except Exception:
            pass
    if not diffs:
        return np.nan
    diffs = np.array(diffs)
    p = 2.0 * min(float(np.mean(diffs > 0)), float(np.mean(diffs < 0)))
    return max(p, 1.0 / n)


# ── DeLong's test (Sun & Xu 2014 fast approach) ───────────────────────────────
def delong_roc_variance(ground_truth, predictions):
    order = (-predictions).argsort()
    label_1_count = int(ground_truth.sum())
    if label_1_count == 0 or label_1_count == len(ground_truth):
        return np.nan
    predictions_sorted   = predictions[order]
    ground_truth_sorted  = ground_truth[order]
    label_1_inds = np.where(ground_truth_sorted == 1)[0]
    label_0_inds = np.where(ground_truth_sorted == 0)[0]
    m = len(label_1_inds)
    n = len(label_0_inds)
    v10 = np.zeros(m)
    v01 = np.zeros(n)
    for i, pos_idx in enumerate(label_1_inds):
        ties  = np.sum(predictions_sorted[label_0_inds] == predictions_sorted[pos_idx])
        lower = np.sum(predictions_sorted[label_0_inds]  < predictions_sorted[pos_idx])
        v10[i] = (lower + 0.5 * ties) / n
    for j, neg_idx in enumerate(label_0_inds):
        ties   = np.sum(predictions_sorted[label_1_inds] == predictions_sorted[neg_idx])
        higher = np.sum(predictions_sorted[label_1_inds]  > predictions_sorted[neg_idx])
        v01[j] = (higher + 0.5 * ties) / m
    sx = np.var(v10, ddof=1) / m
    sy = np.var(v01, ddof=1) / n
    return sx + sy


def delong_test(y, p1, p2):
    """Two-sided DeLong test. Returns (z, p_value, delta_AUC)."""
    auc1  = roc_auc_score(y, p1)
    auc2  = roc_auc_score(y, p2)
    delta = auc1 - auc2
    var1  = delong_roc_variance(y, p1)
    var2  = delong_roc_variance(y, p2)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n    = len(pos_idx), len(neg_idx)
    p1_pos, p1_neg = p1[pos_idx], p1[neg_idx]
    p2_pos, p2_neg = p2[pos_idx], p2[neg_idx]
    v10_1 = np.zeros(m); v10_2 = np.zeros(m)
    v01_1 = np.zeros(n); v01_2 = np.zeros(n)
    for i in range(m):
        t1, l1  = np.sum(p1_neg == p1_pos[i]), np.sum(p1_neg < p1_pos[i])
        v10_1[i] = (l1 + 0.5 * t1) / n
        t2, l2  = np.sum(p2_neg == p2_pos[i]), np.sum(p2_neg < p2_pos[i])
        v10_2[i] = (l2 + 0.5 * t2) / n
    for j in range(n):
        t1, h1  = np.sum(p1_pos == p1_neg[j]), np.sum(p1_pos > p1_neg[j])
        v01_1[j] = (h1 + 0.5 * t1) / m
        t2, h2  = np.sum(p2_pos == p2_neg[j]), np.sum(p2_pos > p2_neg[j])
        v01_2[j] = (h2 + 0.5 * t2) / m
    sx       = np.cov(v10_1, v10_2, ddof=1)[0, 1] / m
    sy       = np.cov(v01_1, v01_2, ddof=1)[0, 1] / n
    cov12    = sx + sy
    var_delta = var1 + var2 - 2 * cov12
    if var_delta <= 0:
        return np.nan, np.nan, delta
    z     = delta / np.sqrt(var_delta)
    p_val = 2.0 * norm.sf(abs(z))
    return z, p_val, delta


# ── Load clinical survival metadata ───────────────────────────────────────────
def _load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']          = df['year'].str.strip()
    df['album_id']      = df['album_id'].astype(str).str.strip()
    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce')
    df['event']         = df['event'].fillna(0).astype(int)
    return df

test_meta = _load_clin('test_set_clinical.csv')
val_meta  = _load_clin('validation_set_clinical.csv')

y_te    = test_meta['event'].values.astype(int)
tte_te  = test_meta['time_to_event'].values.astype(float)
y_va    = val_meta['event'].values.astype(int)
tte_va  = val_meta['time_to_event'].values.astype(float)

# ── Load model scores ──────────────────────────────────────────────────────────
# sources: list of (name, te_p, te_lbl, te_tte, va_p, va_lbl, va_tte)
sources = []

def _load_npy(path):
    if not os.path.exists(path):
        return None
    p = np.load(path)
    if p.ndim > 1:
        p = p[:, 1] if p.shape[1] > 1 else p.flatten()
    return p.astype(float)

print('Loading model scores …')

# MIL-Cox (npy)
for name, subdir, prefix in [
    ('ABMIL-Cox',       'abmil_cox',       'abmil_cox'),
    ('Transformer-Cox', 'transformer_cox', 'transformer_cox'),
    ('MaxPool-Cox',     'maxpool_cox',      'maxpool_cox'),
]:
    rdir     = os.path.join(BASE, 'results', subdir)
    te_p     = _load_npy(os.path.join(rdir, f'{prefix}_test_probs.npy'))
    va_p     = _load_npy(os.path.join(rdir, f'{prefix}_val_probs.npy'))
    te_lbl_n = _load_npy(os.path.join(rdir, f'{prefix}_test_labels.npy'))
    va_lbl_n = _load_npy(os.path.join(rdir, f'{prefix}_val_labels.npy'))
    if te_p is None:
        print(f'  [skip] {name}: test probs not found in {rdir}'); continue
    n = len(te_p)
    _te_lbl = te_lbl_n.astype(int) if (te_lbl_n is not None and len(te_lbl_n) == n) else y_te[:n] if len(y_te) >= n else y_te
    _va_lbl = va_lbl_n.astype(int) if (va_lbl_n is not None and va_p is not None and len(va_lbl_n) == len(va_p)) else y_va
    _te_tte = tte_te[:n] if len(tte_te) >= n else tte_te
    _va_tte = tte_va[:len(va_p)] if (va_p is not None and len(tte_va) >= len(va_p)) else tte_va
    sources.append((name, te_p, _te_lbl, _te_tte, va_p, _va_lbl, _va_tte))
    print(f'  Loaded {name}: test={n}')

# XGBoost-Cox (All / Clinical / Morphology) from combined prediction CSV.
# event and time_to_event are always taken from the clinical CSVs (ground truth)
# rather than from the embedded columns in the predictions CSV, so that the
# eligible patient subset here is identical to that used in script 012.
_cox_csv = os.path.join(BASE, 'results', 'xgboost_cox', 'xgb_cox_celltype_predictions.csv')
if os.path.exists(_cox_csv):
    _cox_df = pd.read_csv(_cox_csv, dtype={'year': str, 'album_id': str})
    _cox_df['year']     = _cox_df['year'].str.strip()
    _cox_df['album_id'] = _cox_df['album_id'].astype(str).str.strip()
    # Drop embedded clinical columns and re-join from ground-truth CSVs
    for _c in ['event', 'time_to_event', 'true_label']:
        if _c in _cox_df.columns:
            _cox_df = _cox_df.drop(columns=[_c])
    _clin_all = pd.concat([val_meta, test_meta], ignore_index=True) \
                  .drop_duplicates(subset=['year','album_id']) \
                  [['year','album_id','event','time_to_event']]
    _cox_df = _cox_df.merge(_clin_all, on=['year','album_id'], how='left')
    _n_miss = _cox_df['time_to_event'].isna().sum()
    if _n_miss:
        print(f'  [WARN] XGBoost-Cox: {_n_miss} rows have no matching clinical record')
    _te_cox = _cox_df[_cox_df['split'] == 'test']
    _va_cox = _cox_df[_cox_df['split'] == 'validation']
    for display, pcol in [
        (REFERENCE,                  'prob_all'),
        ('XGBoost-Cox — Clinical',   'prob_clin'),
        ('XGBoost-Cox — Morphology', 'prob_morph'),
    ]:
        if pcol not in _te_cox.columns or len(_te_cox) == 0:
            print(f'  [skip] {display}: {pcol} not found'); continue
        sources.append((
            display,
            _te_cox[pcol].values.astype(float),
            _te_cox['event'].values.astype(int),
            _te_cox['time_to_event'].values.astype(float),
            _va_cox[pcol].values.astype(float) if len(_va_cox) > 0 else None,
            _va_cox['event'].values.astype(int) if len(_va_cox) > 0 else y_va,
            _va_cox['time_to_event'].values.astype(float) if len(_va_cox) > 0 else tte_va,
        ))
        print(f'  Loaded {display}: test={len(_te_cox)}')
else:
    print(f'  [skip] XGBoost-Cox CSV not found — run 014 first')

print(f'\nTotal models: {len(sources)}')

# ── Main computation ───────────────────────────────────────────────────────────
print(f'\nComputing metrics (bootstrap n={N_BOOT}) …')

rows       = []
plot_data  = {}

ref_s1y = ref_l1y = ref_thr = None
ref_ste = ref_tte_full = ref_ete_full = None

for name, te_s, te_lbl, te_tte, va_s, va_lbl, va_tte in sources:
    te_s   = np.asarray(te_s,   dtype=float)
    te_lbl = np.asarray(te_lbl, dtype=int)
    te_tte = np.asarray(te_tte, dtype=float)

    # C-index (full follow-up)
    ci, ci_lo, ci_hi = cindex_bootstrap_ci(te_s, te_tte, te_lbl)

    # Youden-sum threshold from validation set
    _va_ok = (va_s is not None and va_lbl is not None and va_tte is not None
              and len(va_s) == len(va_lbl) == len(va_tte))
    if _va_ok:
        thr = find_f10_threshold(
            np.asarray(va_s, dtype=float),
            np.asarray(va_lbl, dtype=int),
            np.asarray(va_tte, dtype=float))
    else:
        thr = find_f10_threshold(te_s, te_lbl, te_tte)

    # 1-year eligible subset (lenient labels)
    lbl_1y, elig = make_1y_labels(te_tte, te_lbl)
    s_1y = te_s[elig]

    if lbl_1y.sum() == 0 or lbl_1y.sum() == len(lbl_1y):
        print(f'  [skip] {name}: no label variation at 1y horizon')
        continue

    # Metric point estimates + CI
    au_pt, au_lo, au_hi   = bootstrap_metric_ci(lbl_1y, s_1y, auroc_fn)
    pr_pt, pr_lo, pr_hi   = bootstrap_metric_ci(lbl_1y, s_1y, prauc_fn)
    _f10fn = functools.partial(f10_fn, thr=thr)
    f10_pt, f10_lo, f10_hi = bootstrap_metric_ci(lbl_1y, s_1y, _f10fn)

    plot_data[name] = dict(s_1y=s_1y, lbl_1y=lbl_1y,
                           te_s=te_s, te_tte=te_tte, te_lbl=te_lbl,
                           auroc=au_pt, prauc=pr_pt, ci=ci)

    if name == REFERENCE:
        ref_s1y = s_1y; ref_l1y = lbl_1y; ref_thr = thr
        ref_ste = te_s; ref_tte_full = te_tte; ref_ete_full = te_lbl

    rows.append(dict(
        model=name,
        c_index=ci, c_index_lo95=ci_lo, c_index_hi95=ci_hi, p_cindex=np.nan,
        auroc_1y=au_pt, auroc_1y_lo95=au_lo, auroc_1y_hi95=au_hi, p_auroc=np.nan,
        prauc_1y=pr_pt, prauc_1y_lo95=pr_lo, prauc_1y_hi95=pr_hi, p_prauc=np.nan,
        f10_1y=f10_pt,  f10_1y_lo95=f10_lo,  f10_1y_hi95=f10_hi,  p_f10=np.nan,
    ))
    print(f'  {name}: C={ci:.3f} [{ci_lo:.3f}–{ci_hi:.3f}]  '
          f'AUROC={au_pt:.3f}  PRAUC={pr_pt:.3f}  F10={f10_pt:.3f}')

# ── Pairwise statistical tests vs reference ────────────────────────────────────
if ref_s1y is not None:
    print(f'\nPairwise tests vs {REFERENCE} …')
    for row in rows:
        nm = row['model']
        if nm == REFERENCE or nm not in plot_data:
            continue
        d = plot_data[nm]

        # 1-year paired tests (only if same eligible subset size)
        if len(d['s_1y']) == len(ref_s1y):
            try:
                _, pval_auroc, _ = delong_test(ref_l1y, ref_s1y, d['s_1y'])
                row['p_auroc'] = round(float(pval_auroc), 4) if not np.isnan(pval_auroc) else np.nan
            except Exception as exc:
                print(f'    DeLong failed for {nm}: {exc}')
            row['p_prauc'] = round(bootstrap_diff_pvalue(ref_l1y, ref_s1y, d['s_1y'], prauc_fn), 4)
            _f10fn_ref  = functools.partial(f10_fn, thr=ref_thr)
            row['p_f10'] = round(bootstrap_diff_pvalue(ref_l1y, ref_s1y, d['s_1y'], _f10fn_ref), 4)
        else:
            print(f'    {nm}: 1y subset size mismatch ({len(d["s_1y"])} vs {len(ref_s1y)}) — skipping paired 1y tests')

        # C-index paired test (only if same full test set size)
        if len(d['te_s']) == len(ref_ste):
            row['p_cindex'] = round(cindex_diff_pvalue(ref_ste, d['te_s'],
                                                       ref_tte_full, ref_ete_full), 4)
        else:
            print(f'    {nm}: full test size mismatch — skipping C-index paired test')

        def _fmt_p(p):
            if np.isnan(p): return 'n/a'
            return 'p<0.001' if p < 0.001 else f'p={p:.3f}'
        print(f'  {nm}: AUROC {_fmt_p(row["p_auroc"])}  '
              f'PRAUC {_fmt_p(row["p_prauc"])}  '
              f'F10 {_fmt_p(row["p_f10"])}  '
              f'C-index {_fmt_p(row["p_cindex"])}')

# ── Save CSV ───────────────────────────────────────────────────────────────────
COL_ORDER = ['model',
             'c_index', 'c_index_lo95', 'c_index_hi95', 'p_cindex',
             'auroc_1y', 'auroc_1y_lo95', 'auroc_1y_hi95', 'p_auroc',
             'prauc_1y', 'prauc_1y_lo95', 'prauc_1y_hi95', 'p_prauc',
             'f10_1y',   'f10_1y_lo95',   'f10_1y_hi95',   'p_f10']
out_df = pd.DataFrame(rows)[[c for c in COL_ORDER if c in pd.DataFrame(rows).columns]]
for col in [c for c in COL_ORDER if c not in ['model', 'p_cindex', 'p_auroc', 'p_prauc', 'p_f10']]:
    if col in out_df.columns:
        out_df[col] = out_df[col].round(4)
csv_path = os.path.join(RESULTS, 'model_comparison_stats.csv')
out_df.to_csv(csv_path, index=False)
print(f'\nSaved: {csv_path}')
print('\n' + '=' * 80)
print('MODEL COMPARISON SUMMARY')
print('=' * 80)
print(out_df.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
# Colour assignment: reference gets REF_COLOR, others cycle through PALETTE
_all_names  = [r['model'] for r in rows]
_color_map  = {}
_pal_idx    = 0
for nm in _all_names:
    if nm == REFERENCE:
        _color_map[nm] = REF_COLOR
    else:
        _color_map[nm] = PALETTE[_pal_idx % len(PALETTE)]
        _pal_idx += 1

# ── ROC curves ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Chance')
for nm in _all_names:
    if nm not in plot_data:
        continue
    d = plot_data[nm]
    fpr, tpr, _ = roc_curve(d['lbl_1y'], d['s_1y'])
    lw = 2.5 if nm == REFERENCE else 1.5
    ax.plot(fpr, tpr, lw=lw, color=_color_map[nm],
            label=f'{nm} (AUC={d["auroc"]:.3f})')
ax.set_xlabel('1 − Specificity', fontsize=12)
ax.set_ylabel('Sensitivity', fontsize=12)
ax.set_title('ROC curves — 1-year horizon (lenient labels)', fontsize=13)
ax.legend(fontsize=8, loc='lower right')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'comparison_roc_1y.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(FIGURES, 'comparison_roc_1y.svg'), bbox_inches='tight')

plt.close()
print('\nSaved: comparison_roc_1y.png')

# ── PR curves ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
# Prevalence line uses reference model's label distribution (should be same for all)
_ref_prev = None
for nm in _all_names:
    if nm not in plot_data:
        continue
    d = plot_data[nm]
    pc, rc, _ = precision_recall_curve(d['lbl_1y'], d['s_1y'])
    lw = 2.5 if nm == REFERENCE else 1.5
    ax.plot(rc, pc, lw=lw, color=_color_map[nm],
            label=f'{nm} (PRAUC={d["prauc"]:.3f})')
    if nm == REFERENCE:
        _ref_prev = float(d['lbl_1y'].mean())
if _ref_prev is not None:
    ax.axhline(_ref_prev, color='grey', lw=1, ls='--',
               label=f'Prevalence ({_ref_prev:.2f})')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall curves — 1-year horizon', fontsize=13)
ax.legend(fontsize=8, loc='upper right')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'comparison_pr_1y.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(FIGURES, 'comparison_pr_1y.svg'), bbox_inches='tight')

plt.close()
print('Saved: comparison_pr_1y.png')

# ── C-index forest plot ────────────────────────────────────────────────────────
_ci_rows = [r for r in rows if not np.isnan(r['c_index'])]
_ci_rows_sorted = sorted(_ci_rows, key=lambda r: r['c_index'])   # ascending for bottom→top

fig, ax = plt.subplots(figsize=(8, max(4, len(_ci_rows_sorted) * 0.65 + 1)))
yticks, ylabels = [], []

for yi, row in enumerate(_ci_rows_sorted):
    nm     = row['model']
    ci     = row['c_index']
    lo     = row['c_index_lo95']
    hi     = row['c_index_hi95']
    color  = _color_map.get(nm, OTHER_COLOR)
    xerr_lo = ci - lo if not np.isnan(lo) else 0
    xerr_hi = hi - ci if not np.isnan(hi) else 0
    ax.errorbar(ci, yi, xerr=[[xerr_lo], [xerr_hi]],
                fmt='o', color=color, markersize=8, capsize=4, lw=1.5)
    yticks.append(yi); ylabels.append(nm)
    # p-value annotation
    p_val = row.get('p_cindex', np.nan)
    if not np.isnan(p_val) and nm != REFERENCE:
        pstr = 'p<0.001' if p_val < 0.001 else f'p={p_val:.3f}'
        ax.text(hi + 0.005 if not np.isnan(hi) else ci + 0.02,
                yi, pstr, va='center', fontsize=8, color='#444444')

ax.axvline(0.5, color='grey', lw=1, ls='--', alpha=0.6)
ax.set_yticks(yticks)
ax.set_yticklabels(ylabels, fontsize=9)
ax.set_xlabel('C-index', fontsize=12)
ax.set_title('C-index (full follow-up)', fontsize=13)
ax.set_xlim(0.45, min(1.05, ax.get_xlim()[1] + 0.12))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'comparison_cindex_forest.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(FIGURES, 'comparison_cindex_forest.svg'), bbox_inches='tight')

plt.close()
print('Saved: comparison_cindex_forest.png')

# ── F10 bar chart ──────────────────────────────────────────────────────────────
_f10_rows = [r for r in rows if not np.isnan(r['f10_1y'])]
_f10_rows_sorted = sorted(_f10_rows, key=lambda r: r['f10_1y'])   # ascending

fig, ax = plt.subplots(figsize=(8, max(4, len(_f10_rows_sorted) * 0.65 + 1)))

for yi, row in enumerate(_f10_rows_sorted):
    nm    = row['model']
    f10   = row['f10_1y']
    lo    = row['f10_1y_lo95']
    hi    = row['f10_1y_hi95']
    color = _color_map.get(nm, OTHER_COLOR)
    xerr_lo = f10 - lo if not np.isnan(lo) else 0
    xerr_hi = hi - f10 if not np.isnan(hi) else 0
    ax.barh(yi, f10, color=color, alpha=0.85, edgecolor='white', height=0.6)
    ax.errorbar(f10, yi, xerr=[[xerr_lo], [xerr_hi]],
                fmt='none', color='black', capsize=3, lw=1.5)
    # p-value at end of bar
    p_val = row.get('p_f10', np.nan)
    if not np.isnan(p_val) and nm != REFERENCE:
        pstr = 'p<0.001' if p_val < 0.001 else f'p={p_val:.3f}'
        ax.text(hi + 0.005 if not np.isnan(hi) else f10 + 0.01,
                yi, pstr, va='center', fontsize=8, color='#444444')

ax.set_yticks(range(len(_f10_rows_sorted)))
ax.set_yticklabels([r['model'] for r in _f10_rows_sorted], fontsize=9)
ax.set_xlabel('F10 score', fontsize=12)
ax.set_title('F10 score — 1-year horizon', fontsize=13)
ax.set_xlim(0, min(1.0, max(r['f10_1y'] for r in _f10_rows_sorted) + 0.15))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'comparison_f10_bar.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(FIGURES, 'comparison_f10_bar.svg'), bbox_inches='tight')

plt.close()
print('Saved: comparison_f10_bar.png')

print('\nDone.')

# ══════════════════════════════════════════════════════════════════════════════
# SENSITIVITY ANALYSIS COMPARISON
# XGBoost-Cox (All/Clinical/Morphology) standard vs. sensitivity re-split.
#
# The sensitivity model's test set is a ~20% re-split of all preleukemia.
# Some of those patients may come from the standard model's VAL set (not just
# the standard TEST set), since the original split pools all event=1 cases.
#
# Comparison strategy ("reducing the standard model test set"):
#   - Load sensitivity test patients (album_id+year).
#   - Look up their standard model scores from the full val+test predictions
#     CSV (which covers both standard val and test splits).
#   - Inner-join → both models evaluated on the identical patient subset.
#   - Statistical tests are PAIRED on this shared subset.
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 80)
print('SENSITIVITY ANALYSIS COMPARISON')
print('=' * 80)

# ── Clinical lookup for TTE (val+test only — sensitivity patients live here) ──
val_test_clin = pd.concat([val_meta, test_meta], ignore_index=True
                          ).drop_duplicates(subset=['year', 'album_id'])

# ── Re-load standard XGBoost-Cox CSV (val+test rows used for alignment) ───────
_std_df_sens = None
if os.path.exists(_cox_csv):
    _std_df_sens = pd.read_csv(_cox_csv, dtype={'year': str, 'album_id': str})
    _std_df_sens['year']     = _std_df_sens['year'].str.strip()
    _std_df_sens['album_id'] = _std_df_sens['album_id'].astype(str).str.strip()
    if 'event' not in _std_df_sens.columns and 'true_label' in _std_df_sens.columns:
        _std_df_sens['event'] = _std_df_sens['true_label']
    # Keep val AND test rows so we can match sensitivity test patients
    # who may have come from the standard val set after the re-split.
    _std_vt = _std_df_sens[_std_df_sens['split'].isin(['validation', 'test'])].copy()
else:
    _std_vt = None
    print('  [skip] standard XGBoost-Cox CSV not found — skipping sensitivity comparison')

# (std_pcol, sens_fname, std_display, sens_display)
_SENS_PAIRS = [
    ('prob_all',   'xgb_cox_sens_all_predictions.csv',
     'XGBoost-Cox — All',        'XGBoost-Cox Sensitivity — All'),
    ('prob_clin',  'xgb_cox_sens_clinical_predictions.csv',
     'XGBoost-Cox — Clinical',   'XGBoost-Cox Sensitivity — Clinical'),
    ('prob_morph', 'xgb_cox_sens_morphology_predictions.csv',
     'XGBoost-Cox — Morphology', 'XGBoost-Cox Sensitivity — Morphology'),
]

sens_rows      = []
sens_plot_data = {}
all_sens_sources = []  # (name, te_s, te_tte, te_e, va_s, va_tte, va_e)

print('\nLoading sensitivity model scores (reducing standard test set to match) …')
for std_pcol, sens_fname, std_display, sens_display in _SENS_PAIRS:
    path = os.path.join(BASE, 'results', 'xgboost_cox', sens_fname)
    if _std_vt is None:
        continue
    if not os.path.exists(path):
        print(f'  [skip] {sens_display}: {sens_fname} not found — run 021 first')
        continue
    if std_pcol not in _std_vt.columns:
        print(f'  [skip] {std_display}: column {std_pcol} not in standard CSV'); continue

    _sens_df = pd.read_csv(path, dtype={'year': str, 'album_id': str})
    _sens_df['year']     = _sens_df['year'].str.strip()
    _sens_df['album_id'] = _sens_df['album_id'].astype(str).str.strip()

    _scol = 'prob' if 'prob' in _sens_df.columns else \
            next((c for c in _sens_df.columns if c.startswith('prob')), None)
    if _scol is None:
        print(f'  [skip] {sens_display}: no prob column in sensitivity CSV'); continue

    # TEST: sensitivity test patients → look up standard scores (val OR test split)
    _sens_te = _sens_df[_sens_df['split'] == 'test'][['year', 'album_id', _scol]].copy()
    _merged_te = _sens_te.merge(
        _std_vt[['year', 'album_id', std_pcol]], on=['year', 'album_id'], how='inner')
    _merged_te = _merged_te.merge(
        val_test_clin[['year', 'album_id', 'time_to_event', 'event']],
        on=['year', 'album_id'], how='left')

    # VALIDATION: same approach (sensitivity val → standard val+test scores)
    _sens_va = _sens_df[_sens_df['split'] == 'validation'][
        ['year', 'album_id', _scol]].copy()
    _merged_va = _sens_va.merge(
        _std_vt[['year', 'album_id', std_pcol]], on=['year', 'album_id'], how='inner')
    _merged_va = _merged_va.merge(
        val_test_clin[['year', 'album_id', 'time_to_event', 'event']],
        on=['year', 'album_id'], how='left')

    n_te = len(_merged_te); n_va = len(_merged_va)
    n_miss = _merged_te['time_to_event'].isna().sum()
    if n_miss:
        print(f'  [warn] {sens_display}: {n_miss} test rows missing TTE')
    print(f'  Loaded {sens_display}: test={n_te} patients, val={n_va}')
    if n_te == 0:
        print(f'  [skip] {sens_display}: no matching test rows after merge'); continue

    std_te_s   = _merged_te[std_pcol].values.astype(float)
    std_te_tte = pd.to_numeric(_merged_te['time_to_event'], errors='coerce').values.astype(float)
    std_te_e   = _merged_te['event'].fillna(0).values.astype(int)
    sens_te_s  = _merged_te[_scol].values.astype(float)

    std_va_s   = _merged_va[std_pcol].values.astype(float) if n_va > 0 else None
    std_va_tte = pd.to_numeric(_merged_va['time_to_event'], errors='coerce').values.astype(float) if n_va > 0 else None
    std_va_e   = _merged_va['event'].fillna(0).values.astype(int) if n_va > 0 else None
    sens_va_s  = _merged_va[_scol].values.astype(float) if n_va > 0 else None

    # Standard and sensitivity entries share TTE/event (from same merged rows)
    all_sens_sources.append((std_display,  std_te_s,  std_te_tte, std_te_e,
                             std_va_s,  std_va_tte, std_va_e))
    all_sens_sources.append((sens_display, sens_te_s, std_te_tte, std_te_e,
                             sens_va_s, std_va_tte, std_va_e))

print(f'  Sensitivity pairs loaded: {len(all_sens_sources) // 2}')

# ── Compute metrics ───────────────────────────────────────────────────────────
print(f'\nComputing sensitivity metrics (bootstrap n={N_BOOT}) …')

for name, te_s, te_tte, te_e, va_s, va_tte, va_e in all_sens_sources:
    te_s   = np.asarray(te_s,   dtype=float)
    te_tte = np.asarray(te_tte, dtype=float)
    te_e   = np.asarray(te_e,   dtype=int)

    ci, ci_lo, ci_hi = cindex_bootstrap_ci(te_s, te_tte, te_e)

    _va_ok = (va_s is not None and va_tte is not None and va_e is not None)
    if _va_ok:
        thr = find_f10_threshold(
            np.asarray(va_s, dtype=float),
            np.asarray(va_e, dtype=int),
            np.asarray(va_tte, dtype=float))
    else:
        thr = find_f10_threshold(te_s, te_e, te_tte)

    lbl_1y, elig = make_1y_labels(te_tte, te_e)
    s_1y = te_s[elig]

    if lbl_1y.sum() == 0 or lbl_1y.sum() == len(lbl_1y):
        print(f'  [skip] {name}: no label variation at 1y horizon'); continue

    _f10fn_local = functools.partial(f10_fn, thr=thr)
    au_pt, au_lo, au_hi   = bootstrap_metric_ci(lbl_1y, s_1y, auroc_fn)
    pr_pt, pr_lo, pr_hi   = bootstrap_metric_ci(lbl_1y, s_1y, prauc_fn)
    f10_pt, f10_lo, f10_hi = bootstrap_metric_ci(lbl_1y, s_1y, _f10fn_local)

    sens_plot_data[name] = dict(s_1y=s_1y, lbl_1y=lbl_1y,
                                te_s=te_s, te_tte=te_tte, te_e=te_e,
                                auroc=au_pt, prauc=pr_pt, ci=ci, thr=thr)

    sens_rows.append(dict(
        model=name,
        c_index=ci,    c_index_lo95=ci_lo,  c_index_hi95=ci_hi,  p_cindex=np.nan,
        auroc_1y=au_pt, auroc_1y_lo95=au_lo, auroc_1y_hi95=au_hi, p_auroc=np.nan,
        prauc_1y=pr_pt, prauc_1y_lo95=pr_lo, prauc_1y_hi95=pr_hi, p_prauc=np.nan,
        f10_1y=f10_pt,  f10_1y_lo95=f10_lo,  f10_1y_hi95=f10_hi,  p_f10=np.nan,
    ))
    print(f'  {name}: C={ci:.3f} [{ci_lo:.3f}–{ci_hi:.3f}]  '
          f'AUROC={au_pt:.3f}  PRAUC={pr_pt:.3f}  F10={f10_pt:.3f}')

# ── Paired statistical tests (identical test set) ─────────────────────────────
_variant_map = {
    'XGBoost-Cox Sensitivity — All':        'XGBoost-Cox — All',
    'XGBoost-Cox Sensitivity — Clinical':   'XGBoost-Cox — Clinical',
    'XGBoost-Cox Sensitivity — Morphology': 'XGBoost-Cox — Morphology',
}

print('\nPaired tests (sensitivity vs standard, identical test set) …')
for row in sens_rows:
    nm     = row['model']
    ref_nm = _variant_map.get(nm)
    if ref_nm is None or nm not in sens_plot_data or ref_nm not in sens_plot_data:
        continue
    d_sens = sens_plot_data[nm]
    d_std  = sens_plot_data[ref_nm]

    # Scores are row-aligned (from same inner-merged DataFrame)
    if len(d_std['s_1y']) == len(d_sens['s_1y']):
        try:
            _, pval_auroc, _ = delong_test(d_std['lbl_1y'], d_std['s_1y'], d_sens['s_1y'])
            row['p_auroc'] = round(float(pval_auroc), 4) if not np.isnan(pval_auroc) else np.nan
        except Exception as exc:
            print(f'    DeLong failed for {nm}: {exc}')
        _std_thr = d_std.get('thr', 0.5)
        row['p_prauc'] = round(bootstrap_diff_pvalue(
            d_std['lbl_1y'], d_std['s_1y'], d_sens['s_1y'], prauc_fn), 4)
        row['p_f10']   = round(bootstrap_diff_pvalue(
            d_std['lbl_1y'], d_std['s_1y'], d_sens['s_1y'],
            functools.partial(f10_fn, thr=_std_thr)), 4)
    else:
        print(f'    {nm}: 1y subset size mismatch — skipping 1y paired tests')

    if len(d_std['te_s']) == len(d_sens['te_s']):
        row['p_cindex'] = round(cindex_diff_pvalue(
            d_std['te_s'], d_sens['te_s'], d_std['te_tte'], d_std['te_e']), 4)
    else:
        print(f'    {nm}: full test size mismatch — skipping C-index paired test')

    def _fmt_p(p):
        if np.isnan(p): return 'n/a'
        return 'p<0.001' if p < 0.001 else f'p={p:.3f}'
    print(f'  {nm} vs {ref_nm}:  '
          f'AUROC {_fmt_p(row["p_auroc"])}  PRAUC {_fmt_p(row["p_prauc"])}  '
          f'F10 {_fmt_p(row["p_f10"])}  C-index {_fmt_p(row["p_cindex"])}')

# ── Save sensitivity CSV ───────────────────────────────────────────────────────
if sens_rows:
    sens_df = pd.DataFrame(sens_rows)[[c for c in COL_ORDER if c in pd.DataFrame(sens_rows).columns]]
    for col in [c for c in COL_ORDER if c not in ['model', 'p_cindex', 'p_auroc', 'p_prauc', 'p_f10']]:
        if col in sens_df.columns:
            sens_df[col] = sens_df[col].round(4)
    sens_csv = os.path.join(RESULTS, 'sensitivity_comparison_stats.csv')
    sens_df.to_csv(sens_csv, index=False)
    print(f'\nSaved: {sens_csv}')
    print(sens_df.to_string(index=False))
else:
    print('\nNo sensitivity results to save (run 021 first).')
    print('\nSensitivity comparison done.')

# ── Sensitivity forest plot (C-index) ─────────────────────────────────────────
if sens_rows:
    _sci_rows = [r for r in sens_rows if not np.isnan(r['c_index'])]
    _sci_sorted = sorted(_sci_rows, key=lambda r: r['c_index'])

    SENS_PALETTE = {
        'standard':    '#4472c4',
        'sensitivity': '#e05c2b',
    }
    def _sens_color(nm):
        return SENS_PALETTE['sensitivity'] if 'Sensitivity' in nm else SENS_PALETTE['standard']

    fig, ax = plt.subplots(figsize=(9, max(4, len(_sci_sorted) * 0.65 + 1)))
    for yi, row in enumerate(_sci_sorted):
        nm   = row['model']
        ci   = row['c_index']
        lo   = row['c_index_lo95']
        hi   = row['c_index_hi95']
        xerr_lo = ci - lo if not np.isnan(lo) else 0
        xerr_hi = hi - ci if not np.isnan(hi) else 0
        ax.errorbar(ci, yi, xerr=[[xerr_lo], [xerr_hi]],
                    fmt='o', color=_sens_color(nm), markersize=8, capsize=4, lw=1.5)
        p_val = row.get('p_cindex', np.nan)
        if not np.isnan(p_val) and 'Sensitivity' in nm:
            pstr = 'p<0.001' if p_val < 0.001 else f'p={p_val:.3f}'
            ax.text(hi + 0.005 if not np.isnan(hi) else ci + 0.02,
                    yi, pstr, va='center', fontsize=8, color='#444444')
    ax.axvline(0.5, color='grey', lw=1, ls='--', alpha=0.6)
    ax.set_yticks(range(len(_sci_sorted)))
    ax.set_yticklabels([r['model'] for r in _sci_sorted], fontsize=9)
    ax.set_xlabel('C-index', fontsize=12)
    ax.set_title('C-index — standard vs. sensitivity re-train (full follow-up)\n'
                 '(identical test set, paired bootstrap p-values)', fontsize=11)
    ax.set_xlim(0.45, min(1.05, ax.get_xlim()[1] + 0.14))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SENS_PALETTE['standard'],     label='Standard'),
                       Patch(color=SENS_PALETTE['sensitivity'], label='Sensitivity')],
              fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, 'sensitivity_cindex_forest.png'), dpi=600, bbox_inches='tight')
    fig.savefig(os.path.join(FIGURES, 'sensitivity_cindex_forest.svg'), bbox_inches='tight')

    plt.close()
    print('Saved: sensitivity_cindex_forest.png')

    # ── Sensitivity grouped bar chart (AUROC / PRAUC / F10 at 1y) ─────────────
    _metrics  = [('auroc_1y', 'AUROC'), ('prauc_1y', 'PRAUC'), ('f10_1y', 'F10')]
    _variants = ['All', 'Clinical', 'Morphology']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, (col, label) in zip(axes, _metrics):
        xs, ys_std, ys_sens, errs_std, errs_sens = [], [], [], [], []
        for i, variant in enumerate(_variants):
            std_nm  = f'XGBoost-Cox — {variant}'
            sens_nm = f'XGBoost-Cox Sensitivity — {variant}'
            r_std  = next((r for r in sens_rows if r['model'] == std_nm),  None)
            r_sens = next((r for r in sens_rows if r['model'] == sens_nm), None)
            xs.append(i)
            ys_std.append( r_std[col]   if r_std  else np.nan)
            ys_sens.append(r_sens[col]  if r_sens else np.nan)
            lo_s = r_std[f'{col}_lo95']  if r_std  else np.nan
            hi_s = r_std[f'{col}_hi95']  if r_std  else np.nan
            lo_n = r_sens[f'{col}_lo95'] if r_sens else np.nan
            hi_n = r_sens[f'{col}_hi95'] if r_sens else np.nan
            errs_std.append([ys_std[-1] - lo_s, hi_s - ys_std[-1]]
                            if not np.isnan(lo_s) else [0, 0])
            errs_sens.append([ys_sens[-1] - lo_n, hi_n - ys_sens[-1]]
                             if not np.isnan(lo_n) else [0, 0])

        xs = np.array(xs, dtype=float)
        w  = 0.35
        ax.bar(xs - w/2, ys_std,  width=w, color=SENS_PALETTE['standard'],
               alpha=0.85, label='Standard',    edgecolor='white')
        ax.bar(xs + w/2, ys_sens, width=w, color=SENS_PALETTE['sensitivity'],
               alpha=0.85, label='Sensitivity', edgecolor='white')
        for xi, (e_s, e_n, y_s, y_n) in enumerate(
                zip(errs_std, errs_sens, ys_std, ys_sens)):
            if not np.isnan(y_s):
                ax.errorbar(xs[xi] - w/2, y_s, yerr=[[e_s[0]], [e_s[1]]],
                            fmt='none', color='black', capsize=3, lw=1.2)
            if not np.isnan(y_n):
                ax.errorbar(xs[xi] + w/2, y_n, yerr=[[e_n[0]], [e_n[1]]],
                            fmt='none', color='black', capsize=3, lw=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(_variants, fontsize=10)
        ax.set_title(label, fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        if ax is axes[0]:
            ax.set_ylabel('Score (1-year horizon)', fontsize=10)
        ax.legend(fontsize=8)

    fig.suptitle(
        'XGBoost-Cox: standard vs. sensitivity re-train — 1-year horizon\n'
        '(identical test set, paired p-values)',
        fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, 'sensitivity_metrics_bar.png'), dpi=600, bbox_inches='tight')
    fig.savefig(os.path.join(FIGURES, 'sensitivity_metrics_bar.svg'), bbox_inches='tight')

    plt.close()
    print('Saved: sensitivity_metrics_bar.png')

print('\nSensitivity comparison done.')

