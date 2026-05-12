# ---------------------------------------------------------------------------
# 10. Assemble per-sample XGBoost predictions for mean/max ablation models.
#
# Inputs:  saved val/test probability .npy arrays, clinical CSVs (labels)
# Outputs: results/xgboost_mean_max/xgboost_predictions.csv
# ---------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results/xgboost_mean_max')
os.makedirs(RESULTS, exist_ok=True)

BETA2     = 10
MIN_TP_FP = 0.1


# ── Threshold helpers ──────────────────────────────────────────────────────────
def _f_beta(tp, fp, fn, b2=BETA2):
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d > 0 else 0.0


def find_f10_threshold(y_true, y_score, n=600):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.005, 0.995, n):
        yp = y_score >= t
        tp = int(( yp & (y_true == 1)).sum())
        fp = int(( yp & (y_true == 0)).sum())
        fn = int((~yp & (y_true == 1)).sum())
        if tp + fp == 0:
            continue
        if fp > 0 and tp < MIN_TP_FP * fp:
            continue
        v = _f_beta(tp, fp, fn)
        if v > best_f:
            best_f, best_t = v, t
    return best_t


# ── Load clinical metadata (IDs + labels) ─────────────────────────────────────
def load_meta(fname):
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    return df[['year', 'album_id', 'event']].rename(columns={'event': 'true_label'})


print('Loading metadata...')
val_meta  = load_meta('validation_set_clinical.csv')
test_meta = load_meta('test_set_clinical.csv')

val_labels  = val_meta['true_label'].values.astype(int)
test_labels = test_meta['true_label'].values.astype(int)

print(f'  Val:  {len(val_meta)} patients  (pos={val_labels.sum()})')
print(f'  Test: {len(test_meta)} patients  (pos={test_labels.sum()})')


# ── Models to process ─────────────────────────────────────────────────────────
MODELS = [
    ('all',  'All features'),
    ('clin', 'Clinical only'),
    ('morph','Morphology only'),
]

# Accumulate probability / prediction columns into the metadata frames
for mode, label in MODELS:
    val_probs  = np.load(os.path.join(RESULTS, f'xgb_{mode}_val_probs.npy'))
    test_probs = np.load(os.path.join(RESULTS, f'xgb_{mode}_test_probs.npy'))

    thr = find_f10_threshold(val_labels, val_probs)

    tp = int(((val_probs >= thr) & (val_labels == 1)).sum())
    fp = int(((val_probs >= thr) & (val_labels == 0)).sum())
    fn = int(((val_probs <  thr) & (val_labels == 1)).sum())
    print(f'\n[{label}]  threshold={thr:.4f}  '
          f'val F10={_f_beta(tp, fp, fn):.4f}  '
          f'val Recall={tp/(tp+fn):.4f}  val Prec={tp/(tp+fp):.4f}')

    val_meta[f'prob_{mode}']  = val_probs.round(6)
    val_meta[f'pred_{mode}']  = (val_probs >= thr).astype(int)

    test_meta[f'prob_{mode}'] = test_probs.round(6)
    test_meta[f'pred_{mode}'] = (test_probs >= thr).astype(int)


# ── Combine and export ─────────────────────────────────────────────────────────
val_meta['split']  = 'validation'
test_meta['split'] = 'test'

out = pd.concat([val_meta, test_meta], ignore_index=True)

col_order = (
    ['year', 'album_id', 'split', 'true_label']
    + [f'{p}_{m}' for p in ('prob', 'pred') for m, _ in MODELS]
)
out = out[col_order]

out_path = os.path.join(RESULTS, 'xgboost_predictions.csv')
out.to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
print(f'Rows: {len(out)}  (val={len(val_meta)}, test={len(test_meta)})')
print(out.head(3).to_string(index=False))
