"""
012_confusion_matrices.py
============================
Horizon-specific confusion matrices and performance metrics for all models.

Evaluation is done at 1 / 2 / 3 / 5 year horizons only.

Label rule — LENIENT (clinically motivated):
  label_Hy = 1   event == 1 AND time_to_event <= 5 * 365
               (any event within 5 years = TRUE POSITIVE for all horizons;
                a prediction flagging a patient who develops MN at 2y is
                clinically meaningful even at the 1y horizon)
  label_Hy = 0   time_to_event > H * 365, no event within 5y
               (followed past H with no event in the 5y window)
  label_Hy = NaN event == 0 AND time_to_event <= H * 365  → excluded
               (censored before H — outcome unknown)

Threshold rule:
  One shared threshold is derived per model by maximising F10 (F-beta with
  beta=10) on the validation set using lenient labels, subject to a 12 % FPR
  ceiling.  Mirrors 008_xgboost_cox_celltype.py.

Outputs per model folder:
  cm_{model}_{horizon}.png
results/
  model_performance_horizons.csv   (all models × all horizons)
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')

RESULTS_COX_CT  = os.path.join(RESULTS, 'xgboost_cox')

HORIZONS = [
    ('1y', 1 * 365),
    ('2y', 2 * 365),
    ('3y', 3 * 365),
    ('5y', 5 * 365),
]
DAYS_5Y = 5 * 365
BETA2   = 10
N_BOOT  = 2000
_RNG_BOOT = np.random.default_rng(42)

def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0

def bootstrap_ci(has_5y, neg_elig, scores, thr, n_boot=N_BOOT, alpha=0.05):
    """95% bootstrap CI for all metrics on the horizon-eligible subset."""
    elig    = has_5y | neg_elig
    idx_e   = np.where(elig)[0]
    lbl_e   = has_5y[idx_e].astype(int)
    sc_e    = scores[idx_e]
    n       = len(idx_e)
    nan_ci  = {f'{k}_{s}': float('nan')
               for k in ['auroc','prauc','f1','f10','prec','recall','npv','ppv']
               for s in ('lo', 'hi')}
    if n < 10 or lbl_e.sum() == 0 or (lbl_e == 0).sum() == 0:
        return nan_ci
    boot = {k: [] for k in ['auroc','prauc','f1','f10','prec','recall','npv','ppv']}
    for _ in range(n_boot):
        idx_b = _RNG_BOOT.integers(0, n, size=n)
        lb = lbl_e[idx_b]; sb = sc_e[idx_b]
        if lb.sum() == 0 or (lb == 0).sum() == 0:
            continue
        try:    boot['auroc'].append(float(roc_auc_score(lb, sb)))
        except: pass
        try:
            pc, rc, _ = precision_recall_curve(lb, sb)
            boot['prauc'].append(float(auc(rc, pc)))
        except: pass
        yp = sb >= thr
        tp_b = int(( yp & (lb==1)).sum()); fp_b = int(( yp & (lb==0)).sum())
        fn_b = int((~yp & (lb==1)).sum()); tn_b = int((~yp & (lb==0)).sum())
        pr = tp_b/(tp_b+fp_b) if tp_b+fp_b > 0 else 0.0
        rc_v = tp_b/(tp_b+fn_b) if tp_b+fn_b > 0 else 0.0
        npv_b = tn_b/(tn_b+fn_b) if tn_b+fn_b > 0 else 0.0
        boot['prec'].append(pr); boot['ppv'].append(pr)
        boot['recall'].append(rc_v); boot['npv'].append(npv_b)
        boot['f1'].append(2*pr*rc_v/(pr+rc_v+1e-9))
        boot['f10'].append(_f_beta(tp_b, fp_b, fn_b))
    ci = {}
    lo_q, hi_q = alpha/2*100, (1-alpha/2)*100
    for k, vals in boot.items():
        if vals:
            arr = np.array(vals)
            ci[f'{k}_lo'] = float(np.percentile(arr, lo_q))
            ci[f'{k}_hi'] = float(np.percentile(arr, hi_q))
        else:
            ci[f'{k}_lo'] = float('nan')
            ci[f'{k}_hi'] = float('nan')
    return ci

# ── Label helpers ──────────────────────────────────────────────────────────────
def horizon_labels_lenient(meta, days_h, days_5y=DAYS_5Y):
    """Lenient label rule:
      1   = event within 5 years (clinically meaningful regardless of horizon)
      0   = followed past horizon H with no event within 5 years
      NaN = censored before H (unknown outcome, excluded)
    """
    e   = meta['event'].values
    tte = meta['time_to_event'].values
    return np.where(
        (e == 1) & (tte <= days_5y), 1.0,
        np.where(tte > days_h,       0.0,
                 np.nan))

# ── Threshold helpers ──────────────────────────────────────────────────────────
MAX_FPR = 0.12   # FPR ceiling matching 008_xgboost_cox_celltype.py

def find_f10_threshold(scores, meta, days_5y=DAYS_5Y, n=600, max_fpr=MAX_FPR):
    """F10-maximising threshold using lenient labels (positive = event within 5 years),
    subject to a 12 % FPR ceiling.  Mirrors 008_xgboost_cox_celltype.py."""
    e      = meta['event'].values.astype(float)
    tte    = meta['time_to_event'].values.astype(float)
    has_5y = (e == 1) & (tte <= days_5y)
    neg    = ~has_5y
    n_neg  = int(neg.sum())
    best_t, best_f = float(scores.min()), -1.0
    for t in np.linspace(scores.min(), scores.max(), n):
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
    prec_c, rec_c, _ = precision_recall_curve(y_true, y_score)
    prauc = float(auc(rec_c, prec_c))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                auroc=auroc, prauc=prauc,
                f1=f1, f10=f10,
                prec=prec, recall=rec,
                npv=npv, ppv=prec)

# ── Confusion-matrix figure ────────────────────────────────────────────────────
def draw_cm(name, tp, fp, fn, tn, out_path):
    n_pos = tp + fn
    n_neg = fp + tn
    vals   = np.array([
        [fn / max(n_pos, 1),  tp / max(n_pos, 1)],
        [tn / max(n_neg, 1),  fp / max(n_neg, 1)],
    ])
    counts = np.array([[fn, tp], [tn, fp]])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.imshow(vals, cmap='Blues', vmin=0.0, vmax=1.0, aspect='equal')
    for r in range(2):
        for c in range(2):
            v   = vals[r, c]
            cnt = counts[r, c]
            tc  = 'white' if v > 0.5 else 'black'
            ax.text(c, r - 0.10, f'{v * 100:.1f}%',
                    ha='center', va='center', fontsize=18, fontweight='bold', color=tc)
            ax.text(c, r + 0.20, f'N={cnt}',
                    ha='center', va='center', fontsize=12, color=tc, alpha=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Negative', 'Positive'], fontsize=12)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['Positive', 'Negative'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=13, labelpad=10)
    ax.set_ylabel('Class',     fontsize=13, labelpad=10)
    ax.set_title(name, fontsize=13, pad=14)
    ax.grid(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    fig.savefig(out_path.replace('.png', '.svg'), bbox_inches='tight')

    plt.close()

# ── Load time_to_event for val and test ───────────────────────────────────────
def _load_meta(fname):
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']          = df['year'].str.strip()
    df['album_id']      = df['album_id'].astype(str).str.strip()
    df['event']         = pd.to_numeric(df['event'],         errors='coerce').fillna(0).astype(int)
    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce')
    return df

val_meta  = _load_meta('validation_set_clinical.csv')
test_meta = _load_meta('test_set_clinical.csv')

print(f'Val  meta: {len(val_meta)}  Test meta: {len(test_meta)}')

COX_VARIANTS = [
    ('XGBoost-Cox — All',        'prob_all'),
    ('XGBoost-Cox — Clinical',   'prob_clin'),
    ('XGBoost-Cox — Morphology', 'prob_morph'),
]

_base_metrics = ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']
float_cols  = _base_metrics + [f'{m}_{s}' for m in _base_metrics for s in ('lo', 'hi')]
hz_col_order = (['model', 'horizon', 'split', 'n',
                 'tp', 'fp', 'tn', 'fn'] +
                [col for m in _base_metrics for col in (m, f'{m}_lo', f'{m}_hi')])
all_rows = []

# ══════════════════════════════════════════════════════════════════════════════
# XGBoost-Cox Celltype (013b) — loaded from combined predictions CSV (020)
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('XGBoost-Cox Celltype — horizon-specific evaluation')
print('='*60)

PRED_CSV = os.path.join(RESULTS_COX_CT, 'xgb_cox_celltype_predictions.csv')

if not os.path.exists(PRED_CSV):
    print(f'[skip] {PRED_CSV} not found — run 020 first.')
else:
    preds = pd.read_csv(PRED_CSV, dtype={'year': str, 'album_id': str})
    preds['year']     = preds['year'].str.strip()
    preds['album_id'] = preds['album_id'].astype(str).str.strip()

    # 'event' column was added by 014; fall back to 'true_label' if absent (older CSV)
    if 'event' not in preds.columns and 'true_label' in preds.columns:
        preds['event'] = preds['true_label']

    # Ensure time_to_event and event are present — join clinical CSVs if either is missing
    if 'time_to_event' not in preds.columns or 'event' not in preds.columns:
        print('  [INFO] time_to_event/event missing from predictions CSV — joining clinical data')
        _clin = pd.concat([
            _load_meta('validation_set_clinical.csv')[['year','album_id','event','time_to_event']],
            _load_meta('test_set_clinical.csv')[['year','album_id','event','time_to_event']],
        ], ignore_index=True).drop_duplicates(subset=['year','album_id'])
        # Drop any existing partial columns to avoid suffix collisions
        for _c in ['event', 'time_to_event']:
            if _c in preds.columns:
                preds = preds.drop(columns=[_c])
        preds = preds.merge(_clin, on=['year','album_id'], how='left')

    for model_name, prob_col in COX_VARIANTS:
        if prob_col not in preds.columns:
            print(f'  [skip] {prob_col} not in predictions CSV'); continue

        val_df  = preds[preds['split'] == 'validation'].copy().reset_index(drop=True)
        test_df = preds[preds['split'] == 'test'].copy().reset_index(drop=True)

        # Shared threshold: maximise F10 with lenient labels + 12 % FPR ceiling
        thr = find_f10_threshold(val_df[prob_col].values, val_df)
        print(f'\n  [{model_name}]  shared threshold (F10, 12% FPR cap): {thr:.4f}')

        # ── Pre-compute fixed positive class and predictions ───────────────────
        # The 5-year positive class is HORIZON-INDEPENDENT.  Compute TP / FN
        # once so they are identical for every horizon (1y – 5y).
        e_va   = val_df['event'].values.astype(float)
        tte_va = val_df['time_to_event'].values.astype(float)
        e_te   = test_df['event'].values.astype(float)
        tte_te = test_df['time_to_event'].values.astype(float)

        sc_va  = val_df[prob_col].values.astype(float)
        sc_te  = test_df[prob_col].values.astype(float)

        has_5y_va = (e_va == 1) & (tte_va <= DAYS_5Y)   # fixed positive class
        has_5y_te = (e_te == 1) & (tte_te <= DAYS_5Y)

        yp_va = sc_va >= thr    # fixed binary predictions
        yp_te = sc_te >= thr

        # TP / FN are invariant across all horizons
        tp_va = int(( yp_va & has_5y_va).sum())
        fn_va = int((~yp_va & has_5y_va).sum())
        tp_te = int(( yp_te & has_5y_te).sum())
        fn_te = int((~yp_te & has_5y_te).sum())

        print(f'     TP_val={tp_va}  FN_val={fn_va}  '
              f'TP_test={tp_te}  FN_test={fn_te}  (fixed across all horizons)')

        for hz_label, days_h in HORIZONS:
            # Horizon-eligible negatives: not 5y-positive, followed past days_h
            neg_va = ~has_5y_va & (tte_va > days_h)
            neg_te = ~has_5y_te & (tte_te > days_h)

            fp_va = int(( yp_va & neg_va).sum())
            tn_va = int((~yp_va & neg_va).sum())
            fp_te = int(( yp_te & neg_te).sum())
            tn_te = int((~yp_te & neg_te).sum())

            # AUROC / PRAUC on the horizon-eligible subset (positives + elig. negatives)
            def _rank_metrics(has_5y, neg_elig, scores):
                elig  = has_5y | neg_elig
                lbl_e = has_5y[elig].astype(int)
                sc_e  = scores[elig]
                if lbl_e.sum() == 0 or (lbl_e == 0).sum() == 0:
                    return float('nan'), float('nan')
                try:
                    au = float(roc_auc_score(lbl_e, sc_e))
                except Exception:
                    au = float('nan')
                try:
                    pc, rc, _ = precision_recall_curve(lbl_e, sc_e)
                    pau = float(auc(rc, pc))
                except Exception:
                    pau = float('nan')
                return au, pau

            auroc_va, prauc_va = _rank_metrics(has_5y_va, neg_va, sc_va)
            auroc_te, prauc_te = _rank_metrics(has_5y_te, neg_te, sc_te)

            # Classification metrics
            def _clf(tp, fp, fn, tn, auroc_v, prauc_v):
                prec = tp/(tp+fp) if tp+fp > 0 else 0.0
                rec  = tp/(tp+fn) if tp+fn > 0 else 0.0
                spec = tn/(tn+fp) if tn+fp > 0 else 0.0
                npv  = tn/(tn+fn) if tn+fn > 0 else 0.0
                f1   = 2*prec*rec/(prec+rec+1e-9)
                f10  = _f_beta(tp, fp, fn)
                return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                            auroc=auroc_v, prauc=prauc_v,
                            f1=f1, f10=f10,
                            prec=prec, recall=rec, npv=npv, ppv=prec)

            m_val  = _clf(tp_va, fp_va, fn_va, tn_va, auroc_va, prauc_va)
            m_test = _clf(tp_te, fp_te, fn_te, tn_te, auroc_te, prauc_te)

            # 95% bootstrap CIs
            ci_val  = bootstrap_ci(has_5y_va, neg_va, sc_va, thr)
            ci_test = bootstrap_ci(has_5y_te, neg_te, sc_te, thr)

            full_name = f'{model_name} @ {hz_label}'
            n_va = tp_va + fp_va + fn_va + tn_va
            n_te = tp_te + fp_te + fn_te + tn_te
            print(f'  {hz_label}  val n={n_va} (tp={tp_va} fn={fn_va} fp={fp_va} tn={tn_va})'
                  f'  test AUROC={auroc_te:.4f} [{ci_test.get("auroc_lo", float("nan")):.4f}–{ci_test.get("auroc_hi", float("nan")):.4f}]'
                  f'  Recall={m_test["recall"]:.4f}')

            slug = (full_name.lower()
                    .replace(' ', '_').replace('+', '').replace('__', '_')
                    .replace('@', 'at').replace('—', '').replace('-', '_'))
            slug = '_'.join(s for s in slug.split('_') if s)
            draw_cm(full_name, m_test['tp'], m_test['fp'],
                    m_test['fn'], m_test['tn'],
                    os.path.join(RESULTS_COX_CT, f'cm_{slug}.png'))

            for split_name, m, ci, n in [('validation', m_val, ci_val, n_va),
                                          ('test', m_test, ci_test, n_te)]:
                all_rows.append({'model': full_name, 'horizon': hz_label,
                                 'split': split_name, 'n': n, **m, **ci})

# ── Save combined performance CSV ─────────────────────────────────────────────
if all_rows:
    out_df = pd.DataFrame(all_rows)
    out_df[float_cols] = out_df[float_cols].round(4)
    csv_out = os.path.join(RESULTS, 'model_performance_horizons.csv')
    out_df[hz_col_order].to_csv(csv_out, index=False)
    print(f'\nPerformance CSV: {csv_out}')
    print(out_df[hz_col_order].to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# MIL models — regenerate CMs from saved .npy probs (no retraining needed)
# Loads raw log-hazard arrays, applies val-min/max normalisation, then
# finds the F10 threshold on the validation set.
# ══════════════════════════════════════════════════════════════════════════════
MIL_MODELS = [
    ('ABMIL-Cox',        os.path.join(RESULTS, 'abmil_cox'),       'abmil_cox'),
    ('Transformer-Cox',  os.path.join(RESULTS, 'transformer_cox'), 'transformer_cox'),
    ('MaxPool-Cox',      os.path.join(RESULTS, 'maxpool_cox'),     'maxpool_cox'),
]

for mil_name, mil_dir, mil_prefix in MIL_MODELS:
    print(f'\n{"="*60}')
    print(f'{mil_name} — regenerating CMs from saved probs')
    print('='*60)

    val_npy  = os.path.join(mil_dir, f'{mil_prefix}_val_probs.npy')
    test_npy = os.path.join(mil_dir, f'{mil_prefix}_test_probs.npy')
    if not os.path.exists(val_npy) or not os.path.exists(test_npy):
        print(f'  [skip] .npy files not found in {mil_dir}'); continue

    # Load raw log-hazard and normalise using val min/max (same as training scripts)
    val_lh  = np.load(val_npy).astype(float)
    test_lh = np.load(test_npy).astype(float)
    v_min, v_max = val_lh.min(), val_lh.max()
    val_probs_norm  = (val_lh  - v_min) / (v_max - v_min + 1e-9)
    test_probs_norm = (test_lh - v_min) / (v_max - v_min + 1e-9)

    # Align with clinical metadata (truncate to prob length if needed)
    _vm = val_meta.iloc[:len(val_probs_norm)].copy().reset_index(drop=True)
    _tm = test_meta.iloc[:len(test_probs_norm)].copy().reset_index(drop=True)
    if len(val_probs_norm) != len(val_meta):
        print(f'  [WARN] val probs length {len(val_probs_norm)} != meta {len(val_meta)} — truncating')
    if len(test_probs_norm) != len(test_meta):
        print(f'  [WARN] test probs length {len(test_probs_norm)} != meta {len(test_meta)} — truncating')

    # F10-maximising threshold on val set
    thr = find_f10_threshold(val_probs_norm, _vm)
    print(f'  Threshold (F10, 12% FPR cap, val): {thr:.4f}')

    # Fixed positive class and predictions
    e_te   = _tm['event'].values.astype(float)
    tte_te = _tm['time_to_event'].values.astype(float)
    has_5y_te = (e_te == 1) & (tte_te <= DAYS_5Y)
    yp_te     = test_probs_norm >= thr

    tp_te = int(( yp_te &  has_5y_te).sum())
    fn_te = int((~yp_te &  has_5y_te).sum())
    print(f'  TP={tp_te}  FN={fn_te}  (fixed across all horizons)')

    for hz_label, days_h in HORIZONS:
        neg_te = ~has_5y_te & (tte_te > days_h)
        fp_te  = int(( yp_te &  neg_te).sum())
        tn_te  = int((~yp_te &  neg_te).sum())

        # CM figure
        cm_title = (f'{mil_name} — ≤{hz_label}\n'
                    f'TP={tp_te} FN={fn_te} FP={fp_te} TN={tn_te}')
        cm_path = os.path.join(mil_dir, f'cm_{mil_prefix}_{hz_label}.png')
        draw_cm(cm_title, tp_te, fp_te, fn_te, tn_te, cm_path)
        print(f'  Saved: {cm_path}')

        # Metrics
        elig_te = has_5y_te | neg_te
        lbl_e   = has_5y_te[elig_te].astype(int)
        sc_e    = test_probs_norm[elig_te]
        if lbl_e.sum() > 0 and (lbl_e == 0).sum() > 0:
            try:
                _au = float(roc_auc_score(lbl_e, sc_e))
            except Exception:
                _au = float('nan')
        else:
            _au = float('nan')

        ci_dict = bootstrap_ci(has_5y_te, neg_te, test_probs_norm, thr)
        row = dict(model=mil_name, horizon=hz_label, split='test',
                   n=int(elig_te.sum()), tp=tp_te, fp=fp_te, tn=tn_te, fn=fn_te,
                   auroc=round(_au, 4))
        row.update({k: round(v, 4) for k, v in ci_dict.items()})
        all_rows.append(row)

# Re-save CSV now that MIL rows are included
if all_rows:
    out_df2 = pd.DataFrame(all_rows)
    for fc in float_cols:
        if fc in out_df2.columns:
            out_df2[fc] = out_df2[fc].round(4)
    cols2 = [c for c in hz_col_order if c in out_df2.columns]
    out_df2[cols2].to_csv(csv_out, index=False)
    print(f'\nUpdated performance CSV (including MIL models): {csv_out}')
