"""
013_time_dependent_auroc.py
=============================
Time-dependent AUROC and horizon-specific PRAUC curves for all models,
on both validation and test sets.

Time-dependent AUROC
  Cumulative/dynamic estimator (Uno et al.) via scikit-survival.
  Uses IPCW weights estimated from the training set.
  Plotted as a continuous curve over time (days).

Horizon PRAUC
  Computed at 1 / 2 / 3 / 5 years using the same NaN-exclusion rule as 018:
  patients censored before the horizon are excluded.
  Plotted as points on a second set of axes.

Requires: scikit-survival  (pip install scikit-survival)

Outputs → results/
  time_dependent_auroc_val.png
  time_dependent_auroc_test.png
  horizon_prauc_val.png
  horizon_prauc_test.png
  time_dependent_auroc.csv      ← AUROC curve values per model × time
  horizon_prauc.csv             ← PRAUC per model × horizon × split
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

try:
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
except ImportError:
    raise ImportError('scikit-survival is required: pip install scikit-survival')

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')

RESULTS_COX_CT = os.path.join(RESULTS, 'xgboost_cox')

HORIZONS_DAYS = [1*365, 2*365, 3*365, 5*365]
HORIZONS_LABELS = ['1y', '2y', '3y', '5y']

# ── Load clinical metadata ─────────────────────────────────────────────────────
def _load_clin(fname):
    """Load a clinical CSV; returns a DataFrame keyed by (year, album_id)."""
    df = pd.read_csv(os.path.join(DATA, fname),
                     dtype={'year': str, 'album_id': str})
    df['year']          = df['year'].str.strip()
    df['album_id']      = df['album_id'].astype(str).str.strip()
    df['event']         = pd.to_numeric(df['event'],         errors='coerce').fillna(0).astype(int)
    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce')
    return df[['year', 'album_id', 'event', 'time_to_event']].drop_duplicates(
        subset=['year', 'album_id']).reset_index(drop=True)

clin_train = _load_clin('training_set_clinical.csv')
clin_val   = _load_clin('validation_set_clinical.csv')
clin_test  = _load_clin('test_set_clinical.csv')
print(f'Clinical rows — train={len(clin_train)} val={len(clin_val)} test={len(clin_test)}')

# ── Survival structured array from a meta DataFrame ───────────────────────────
def _surv_and_mask(meta):
    """Returns (Surv array, boolean mask) for rows with valid positive time_to_event."""
    mask  = (meta['time_to_event'].notna() & (meta['time_to_event'] > 0)).values
    valid = meta[mask].reset_index(drop=True)
    surv  = Surv.from_arrays(
        event=valid['event'].values.astype(bool),
        time =valid['time_to_event'].values.astype(float))
    return surv, mask

surv_train, _ = _surv_and_mask(clin_train)

# ── Build per-model meta by joining prediction CSV → clinical ──────────────────
# Each model's prediction CSV defines which patients (and in what order) the
# scores apply to.  We build meta_ref = pred_ids LEFT JOIN clinical(TTE).
# This avoids any row-alignment assumption between npy files and clinical CSVs.

def _model_meta(pred_csv_path, split_filter, clin_df):
    """Load prediction CSV, dedup, merge clinical TTE.  Returns DataFrame with
    columns: year, album_id, prob, event, time_to_event  (len = #unique preds)."""
    pred = pd.read_csv(pred_csv_path, dtype={'year': str, 'album_id': str})
    pred['year']     = pred['year'].str.strip()
    pred['album_id'] = pred['album_id'].astype(str).str.strip()
    if split_filter and 'split' in pred.columns:
        pred = pred[pred['split'] == split_filter]
    pred = pred.drop_duplicates(subset=['year', 'album_id'])
    merged = pred[['year', 'album_id', 'prob']].merge(
        clin_df, on=['year', 'album_id'], how='left')
    return merged.reset_index(drop=True)

AUROC_MAX_YEARS = 3          # plot AUROC only up to this many years
AUROC_MAX_DAYS  = AUROC_MAX_YEARS * 365

def _make_times(meta_ref, surv_ref, n=200):
    """Per-split time grid: 5th pct of event times → min(90th pct, AUROC_MAX_DAYS),
    clipped to strictly inside the observed [min, max] range."""
    ev_times = meta_ref.loc[
        (meta_ref['event'] == 1) & (meta_ref['time_to_event'] > 0),
        'time_to_event'].values
    if len(ev_times) == 0:
        return None
    lo = max(float(np.percentile(ev_times, 5)),
             float(surv_ref['time'].min()) + 0.1)
    hi = min(float(np.percentile(ev_times, 90)),
             float(surv_ref['time'].max()) - 0.1,
             float(AUROC_MAX_DAYS))
    if lo >= hi:
        return None
    return np.linspace(lo, hi, n)

# ── Horizon PRAUC helper ───────────────────────────────────────────────────────
DAYS_5Y = 5 * 365

def horizon_prauc(scores, meta, days_h, days_5y=DAYS_5Y):
    """PRAUC at a fixed horizon using lenient labels (consistent with 018):
      1   = event within 5 years (clinically meaningful regardless of horizon)
      0   = followed past H with no event within 5 years
      NaN = censored before H (excluded)
    NaN scores are also excluded.
    """
    e   = meta['event'].values
    tte = meta['time_to_event'].values
    lbl = np.where((e == 1) & (tte <= days_5y), 1,
          np.where(tte > days_h,                0, np.nan))
    mask = ~np.isnan(lbl) & ~np.isnan(scores)
    if mask.sum() == 0 or lbl[mask].sum() == 0:
        return np.nan
    p, r, _ = precision_recall_curve(lbl[mask].astype(int), scores[mask])
    return float(auc(r, p))

# ── Model registry ─────────────────────────────────────────────────────────────
# Each entry: (name, val_pred_csv, test_pred_csv, val_split_filter, test_split_filter)
# split_filter = None if the CSV already contains only that split;
#               'validation'/'test' if it contains all splits (use 'split' column).
# The 'prob' column in every prediction CSV holds the risk score.

def _p(d, f): return os.path.join(d, f)

PRED_MODELS = []

COX_PRED_CSV = os.path.join(RESULTS_COX_CT, 'xgb_cox_celltype_predictions.csv')
COX_VARIANTS = [
    ('XGBoost-Cox — All',        'prob_all'),
    ('XGBoost-Cox — Clinical',   'prob_clin'),
    ('XGBoost-Cox — Morphology', 'prob_morph'),
]

# ── Collect per-model meta DataFrames ─────────────────────────────────────────
# Dict: name → {'val': DataFrame(year,album_id,prob,event,tte), 'test': ...}
# scores = meta['prob'].values  (row-aligned with meta by construction)
all_model_meta = {}

for name, val_csv, val_sf, test_csv, test_sf in PRED_MODELS:
    if not os.path.exists(val_csv):
        print(f'[skip] {name}: {val_csv} not found'); continue
    if not os.path.exists(test_csv):
        print(f'[skip] {name}: {test_csv} not found'); continue
    vm = _model_meta(val_csv,  val_sf,  clin_val)
    tm = _model_meta(test_csv, test_sf, clin_test)
    all_model_meta[name] = {'val': vm, 'test': tm}
    print(f'  Loaded {name}  val={len(vm)}  test={len(tm)}')

# Cox variants from combined CSV (split column selects val/test)
if os.path.exists(COX_PRED_CSV):
    _cox_raw = pd.read_csv(COX_PRED_CSV, dtype={'year': str, 'album_id': str})
    _cox_raw['year']     = _cox_raw['year'].str.strip()
    _cox_raw['album_id'] = _cox_raw['album_id'].astype(str).str.strip()
    _cox_raw['time_to_event'] = pd.to_numeric(_cox_raw.get('time_to_event'), errors='coerce')
    # 'event' column was added by 014; fall back to 'true_label' if absent (older CSV)
    if 'event' not in _cox_raw.columns and 'true_label' in _cox_raw.columns:
        _cox_raw['event'] = _cox_raw['true_label']
    _cox_raw['event'] = pd.to_numeric(_cox_raw.get('event'), errors='coerce').fillna(0).astype(int)
    _has_tte = ('time_to_event' in _cox_raw.columns and 'event' in _cox_raw.columns)

    for name, prob_col in COX_VARIANTS:
        if prob_col not in _cox_raw.columns: continue
        # Build _sub with event + time_to_event from the prediction CSV directly —
        # avoids a secondary merge with clinical CSVs that can silently produce NaN.
        _sub_cols = ['year', 'album_id', 'split', prob_col]
        if _has_tte:
            _sub_cols += ['event', 'time_to_event']
        _sub = (_cox_raw[_sub_cols]
                .rename(columns={prob_col: 'prob'})
                .copy())

        def _cox_split_meta(split, _s=_sub, clin_df=None):
            sub = (_s[_s['split'] == split]
                   .drop_duplicates(subset=['year', 'album_id']))
            if 'event' in sub.columns and 'time_to_event' in sub.columns:
                return sub[['year', 'album_id', 'prob', 'event', 'time_to_event']
                           ].reset_index(drop=True)
            # Fallback: join from clinical CSV
            return sub[['year', 'album_id', 'prob']].merge(
                clin_df, on=['year', 'album_id'], how='left').reset_index(drop=True)

        vm = _cox_split_meta('validation', clin_df=clin_val)
        tm = _cox_split_meta('test',       clin_df=clin_test)
        all_model_meta[name] = {'val': vm, 'test': tm}
        n_ev_v = int(vm['event'].sum()) if 'event' in vm.columns else -1
        n_ev_t = int(tm['event'].sum()) if 'event' in tm.columns else -1
        print(f'  Loaded {name}  val={len(vm)} (events={n_ev_v})  test={len(tm)} (events={n_ev_t})')
else:
    print(f'[skip] Cox predictions CSV not found — run 014 first')

# ── Compute time-dependent AUROC and horizon PRAUC ────────────────────────────
auroc_rows  = []
prauc_rows  = []

colors = plt.cm.tab10(np.linspace(0, 1, max(len(all_model_meta), 1)))

for split_label in ['val', 'test']:

    fig_auroc, ax_auroc = plt.subplots(figsize=(7, 5))
    fig_prauc, ax_prauc = plt.subplots(figsize=(7, 5))
    ax_auroc.axhline(0.5, color='grey', lw=1.2, ls='--', label='Random (0.5)')
    # Year markers on AUROC (1–3 y)
    for _yr in [1, 2, 3]:
        ax_auroc.axvline(_yr, color='grey', lw=0.7, ls=':', alpha=0.55)
    # prevalence line drawn after first model so we have a meta_ref; deferred below

    prev_line_drawn = False

    for ci, (name, meta_dict) in enumerate(all_model_meta.items()):
        meta_ref = meta_dict[split_label]
        col      = colors[ci]
        scores   = meta_ref['prob'].values   # row-aligned by construction

        # Build surv_ref for this model's patient subset
        surv_ref, vmask = _surv_and_mask(meta_ref)
        if len(surv_ref) == 0:
            print(f'  [skip] {name} {split_label}: no valid TTE rows'); continue

        # Draw prevalence baseline once per plot (use first model's meta)
        if not prev_line_drawn:
            _prev = float(meta_ref.loc[vmask, 'event'].mean())
            ax_prauc.axhline(_prev, color='grey', lw=1.2, ls='--',
                             label=f'Prevalence ({_prev:.3f})')
            prev_line_drawn = True

        # Per-model time grid from this model's split's event times
        times = _make_times(meta_ref, surv_ref)
        if times is None:
            print(f'  [skip AUROC] {name} {split_label}: no valid time grid')
        else:
            # AUROC — apply mask and fill NaN scores
            sv = scores[vmask]
            nm = np.isnan(sv)
            if nm.any():
                sv = np.where(nm, float(np.nanmedian(sv[~nm])) if (~nm).any() else 0.0, sv)
            try:
                auc_vals, mean_auc = cumulative_dynamic_auc(surv_train, surv_ref, sv, times)
                ax_auroc.plot(times / 365, auc_vals,
                              label=f'{name} (mAUC={mean_auc:.2f})', color=col, lw=3)
                for t, a in zip(times, auc_vals):
                    auroc_rows.append({'model': name, 'split': split_label,
                                       'time_days': round(t, 1), 'auroc': round(a, 4)})
            except Exception as e:
                print(f'  [AUROC skip] {name} {split_label}: {e}')

        # Horizon PRAUC (uses full scores; NaN labels + NaN scores excluded inside)
        pa_vals = []
        for hz_days, hz_lbl in zip(HORIZONS_DAYS, HORIZONS_LABELS):
            pa = horizon_prauc(scores, meta_ref, hz_days, DAYS_5Y)
            pa_vals.append(pa)
            if not np.isnan(pa):
                ax_prauc.scatter(hz_days / 365, pa, color=col, s=90, zorder=3)
            if hz_lbl == HORIZONS_LABELS[0]:
                ax_prauc.plot([], [], color=col, marker='o', label=name, lw=3)
            prauc_rows.append({'model': name, 'split': split_label,
                               'horizon': hz_lbl,
                               'prauc': round(pa, 4) if not np.isnan(pa) else np.nan})
        valid_pa = [(d/365, p) for d, p in zip(HORIZONS_DAYS, pa_vals) if not np.isnan(p)]
        if len(valid_pa) > 1:
            ax_prauc.plot([x for x,_ in valid_pa], [y for _,y in valid_pa],
                          color=col, lw=3, alpha=0.8)

    # ── Style AUROC plot ───────────────────────────────────────────────────────
    ax_auroc.set_xlabel('Time (years)', fontsize=15)
    ax_auroc.set_ylabel('Cumulative/Dynamic AUROC', fontsize=15)
    ax_auroc.set_title(f'Time-dependent AUROC — {split_label} set', fontsize=16)
    ax_auroc.set_xlim(0, AUROC_MAX_YEARS)
    ax_auroc.set_xticks([1, 2, 3])
    ax_auroc.set_xticklabels(['1y', '2y', '3y'], fontsize=14)
    ax_auroc.tick_params(axis='y', labelsize=14)
    ax_auroc.set_ylim(0.4, 1.0)
    ax_auroc.legend(fontsize=11, loc='lower right', framealpha=0.8)
    ax_auroc.grid(alpha=0.3); ax_auroc.spines[['top','right']].set_visible(False)
    fig_auroc.tight_layout()
    fig_auroc.savefig(os.path.join(RESULTS, f'time_dependent_auroc_{split_label}.png'), dpi=600, bbox_inches='tight')
    fig_auroc.savefig(os.path.join(RESULTS, f'time_dependent_auroc_{split_label}.svg'), bbox_inches='tight')

    plt.close(fig_auroc)
    print(f'  Saved time_dependent_auroc_{split_label}.png')

    # ── Style PRAUC plot ───────────────────────────────────────────────────────
    ax_prauc.set_xlabel('Time horizon (years)', fontsize=14)
    ax_prauc.set_ylabel('PRAUC', fontsize=14)
    ax_prauc.set_title(f'Horizon PRAUC — {split_label} set', fontsize=15)
    ax_prauc.set_xticks([1, 2, 3, 4, 5])
    ax_prauc.set_xticklabels(['1y', '2y', '3y', '4y', '5y'], fontsize=13)
    ax_prauc.tick_params(axis='y', labelsize=13)
    ax_prauc.legend(fontsize=10, loc='upper left', framealpha=0.8)
    ax_prauc.grid(alpha=0.3); ax_prauc.spines[['top','right']].set_visible(False)
    fig_prauc.tight_layout()
    fig_prauc.savefig(os.path.join(RESULTS, f'horizon_prauc_{split_label}.png'), dpi=600, bbox_inches='tight')
    fig_prauc.savefig(os.path.join(RESULTS, f'horizon_prauc_{split_label}.svg'), bbox_inches='tight')

    plt.close(fig_prauc)
    print(f'  Saved horizon_prauc_{split_label}.png')

# ── Save CSVs ─────────────────────────────────────────────────────────────────
pd.DataFrame(auroc_rows).to_csv(
    os.path.join(RESULTS, 'time_dependent_auroc.csv'), index=False)
pd.DataFrame(prauc_rows).to_csv(
    os.path.join(RESULTS, 'horizon_prauc.csv'), index=False)
print('\nSaved time_dependent_auroc.csv and horizon_prauc.csv')
print('\n013 DONE')
