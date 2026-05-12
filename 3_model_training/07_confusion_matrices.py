# ---------------------------------------------------------------------------
# 07. Confusion matrices and aggregate performance metrics for the trained
#     models (MaxPool MIL, ABMIL, Transformer MIL). F10 threshold is tuned on
#     validation probabilities and applied to the test set.
#
# Inputs:  results/{val,test}_labels.npy and per-model *_val_probs.npy,
#          *_test_probs.npy
# Outputs: results/cm_<model>.png for each model, results/model_performance.csv
# ---------------------------------------------------------------------------

import os, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
_here    = os.path.dirname(os.path.abspath(__file__))           # scripts/final
BASE     = os.path.dirname(os.path.dirname(_here))              # project root
BASE    = os.path.join(BASE, 'model_training')
RESULTS  = os.path.join(BASE, 'results')

# ── Colour map: black → red → white ───────────────────────────────────────────
CMAP = mcolors.LinearSegmentedColormap.from_list(
    'blk_red_wht',
    [
        (0.00, (0.00, 0.00, 0.00)),   # black
        (0.50, (0.80, 0.00, 0.00)),   # deep red
        (1.00, (1.00, 1.00, 1.00)),   # white
    ]
)

def _text_color(proportion):
    """Returns default text color (black)."""
    return 'black'

# ── Metric helpers ─────────────────────────────────────────────────────────────
BETA2     = 10
MIN_TP_FP = 0.1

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

def compute_metrics(y_true, y_score, thr):
    yp  = (y_score >= thr).astype(int)
    tp  = int(((yp == 1) & (y_true == 1)).sum())
    fp  = int(((yp == 1) & (y_true == 0)).sum())
    fn  = int(((yp == 0) & (y_true == 1)).sum())
    tn  = int(((yp == 0) & (y_true == 0)).sum())

    prec   = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec    = tp / (tp + fn) if tp + fn > 0 else 0.0
    npv    = tn / (tn + fn) if tn + fn > 0 else 0.0
    ppv    = prec                              # identical to precision
    f1     = 2 * prec * rec / (prec + rec + 1e-9)
    f10    = _f_beta(tp, fp, fn)
    auroc  = float(roc_auc_score(y_true, y_score))

    prec_c, rec_c, _ = precision_recall_curve(y_true, y_score)
    prauc  = float(auc(rec_c, prec_c))

    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                auroc=auroc, prauc=prauc,
                f1=f1, f10=f10,
                prec=prec, recall=rec,
                npv=npv, ppv=ppv)

# ── Confusion-matrix figure ────────────────────────────────────────────────────
#   Layout (rows = Class, cols = Predicted):
#
#               Predicted Neg    Predicted Pos
#   Class Pos       FN               TP
#   Class Neg       TN               FP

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

# ── Load labels ────────────────────────────────────────────────────────────────
val_labels  = np.load(os.path.join(RESULTS, 'val_labels.npy'))
test_labels = np.load(os.path.join(RESULTS, 'test_labels.npy'))

MODELS = [
    ('MaxPool MIL',
     'maxpool_val_probs.npy',       'maxpool_test_probs.npy'),
    ('ABMIL + CellType',
     'abmil_val_probs.npy',         'abmil_test_probs.npy'),
    ('Transformer MIL',
     'transformer_mil_val_probs.npy',  'transformer_mil_test_probs.npy'),
]

# ── Main loop ──────────────────────────────────────────────────────────────────
csv_rows = []

for name, vf, tf in MODELS:
    print(f'\n[{name}]')
    vp     = np.load(os.path.join(RESULTS, vf))
    tp_arr = np.load(os.path.join(RESULTS, tf))

    thr = find_f10_threshold(val_labels, vp)
    print(f'  F10 threshold (val): {thr:.4f}')

    m_val  = compute_metrics(val_labels,  vp,     thr)
    m_test = compute_metrics(test_labels, tp_arr, thr)

    print(f'  Val   AUROC={m_val["auroc"]:.4f}  F10={m_val["f10"]:.4f}  '
          f'Recall={m_val["recall"]:.4f}  Prec={m_val["prec"]:.4f}')
    print(f'  Test  AUROC={m_test["auroc"]:.4f}  F10={m_test["f10"]:.4f}  '
          f'Recall={m_test["recall"]:.4f}  Prec={m_test["prec"]:.4f}')

    # Confusion matrix PNG (test set)
    slug    = (name.lower()
               .replace(' ', '_')
               .replace('+', '')
               .replace('__', '_'))
    png_out = os.path.join(RESULTS, f'cm_{slug}.png')
    draw_cm(name,
            m_test['tp'], m_test['fp'], m_test['fn'], m_test['tn'],
            png_out)

    for split, m in [('validation', m_val), ('test', m_test)]:
        csv_rows.append({'model': name, 'split': split, **m})

# ── Performance CSV ────────────────────────────────────────────────────────────
COL_ORDER = [
    'model', 'split',
    'tp', 'fp', 'tn', 'fn',
    'auroc', 'prauc',
    'f1', 'f10',
    'prec', 'recall',
    'npv', 'ppv',
]
df = pd.DataFrame(csv_rows)[COL_ORDER]

float_cols = ['auroc', 'prauc', 'f1', 'f10', 'prec', 'recall', 'npv', 'ppv']
df[float_cols] = df[float_cols].round(4)

csv_out = os.path.join(RESULTS, 'model_performance.csv')
df.to_csv(csv_out, index=False)
print(f'\nPerformance CSV: {csv_out}')
print(df.to_string(index=False))
