"""
027_decision_curve_analysis.py
==============================
Survival-Adjusted Decision Curve Analysis (DCA) for XGBoost-Cox models
(All / Clinical / Morphology) using Kaplan-Meier 5-year cumulative incidence
(Vickers et al. survival DCA formulation).

Net Benefit at threshold probability pt:
    NB(pt) = P(p_hat >= pt) * [ (1 - S_KM(5y | p_hat >= pt))
                                - (pt / (1 - pt)) * S_KM(5y | p_hat >= pt) ]

Treat-all Net Benefit:
    NB_all(pt) = (1 - S_KM_all(5y)) - (pt / (1 - pt)) * S_KM_all(5y)

Scores are Platt-calibrated on log-transformed validation hazard scores against
evaluable 5-year outcomes (excluding early-censored validation rows only during
logistic regression fitting), then evaluated across ALL test patients via
Kaplan-Meier survival at 5 years (DAYS_5Y = 5 * 365).

Outputs
-------
  results/decision_curve_analysis.png
  results/dca_data.csv
  results/decision_curve_analysis_age50plus.png
  results/dca_data_age50plus.csv
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')

DAYS_5Y  = 5 * 365
PT_MIN   = 0.01
PT_MAX   = 0.60
PT_STEPS = 1000

# ── Score transform & Platt calibration ────────────────────────────────────────
def to_log_hazard(scores):
    """
    Convert positive Cox hazard ratios to log-hazard scale for linear logit fit.
    If scores are already centered around 0 (contain <= 0), return as-is.
    """
    scores = np.asarray(scores, dtype=float)
    if np.nanmin(scores) > 0:
        return np.log(np.clip(scores, 1e-12, None))
    return scores

def platt_calibrate(va_scores, va_labels, te_scores):
    """
    Fit logistic regression on log-transformed va_scores vs va_labels (Platt scaling),
    apply to te_scores. Auto-flips scores if AUROC < 0.5 (inverted direction).
    """
    from sklearn.metrics import roc_auc_score as _auroc
    va_labels = va_labels.astype(int)
    va_x = to_log_hazard(va_scores)
    te_x = to_log_hazard(te_scores)

    au = _auroc(va_labels, va_x)
    if au < 0.5:
        print(f'    [INFO] score direction inverted (AUROC={au:.3f}) — negating scores')
        va_x = -va_x
        te_x = -te_x
    else:
        print(f'    [INFO] score direction OK (AUROC={au:.3f})')

    print(f'    [INFO] mean log-score pos={va_x[va_labels==1].mean():.3f}  '
          f'neg={va_x[va_labels==0].mean():.3f}')
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
    lr.fit(va_x.reshape(-1, 1), va_labels)
    print(f'    [INFO] LR coef={lr.coef_[0][0]:.4f}  intercept={lr.intercept_[0]:.4f}')
    return lr.predict_proba(te_x.reshape(-1, 1))[:, 1]

# ── Kaplan-Meier & Survival DCA core ───────────────────────────────────────────
def km_survival_at_horizon(time, event, horizon=DAYS_5Y):
    """
    Compute Kaplan-Meier survival probability S(horizon) for a 1D cohort.
    """
    time  = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    valid = np.isfinite(time) & (time >= 0)
    t = time[valid]
    e = event[valid]
    if len(t) == 0:
        return np.nan

    order = np.argsort(t)
    t = t[order]
    e = e[order]

    uniq_times = np.unique(t[t <= horizon])
    surv = 1.0
    for ut in uniq_times:
        at_risk = np.sum(t >= ut)
        deaths  = np.sum((t == ut) & (e == 1))
        if at_risk > 0 and deaths > 0:
            surv *= (1.0 - deaths / at_risk)
    return float(surv)

def survival_dca_net_benefit(time, event, probs, pt_grid, horizon=DAYS_5Y):
    """
    Vickers et al. survival-adjusted Net Benefit across threshold grid pt_grid.
    """
    nb = np.full(len(pt_grid), np.nan)
    for i, pt in enumerate(pt_grid):
        if pt <= 0 or pt >= 1:
            continue
        treated_mask = probs >= pt
        prop_treated = float(treated_mask.mean())
        if prop_treated == 0.0:
            nb[i] = 0.0
            continue
        s_km = km_survival_at_horizon(time[treated_mask], event[treated_mask], horizon)
        if np.isnan(s_km):
            continue
        inc_5y = 1.0 - s_km
        nb[i] = prop_treated * (inc_5y - (pt / (1.0 - pt)) * s_km)
    return nb

def survival_dca_treat_all(time, event, pt_grid, horizon=DAYS_5Y):
    """
    Treat-all Net Benefit using overall Kaplan-Meier 5-year cumulative incidence.
    """
    s_km_all = km_survival_at_horizon(time, event, horizon)
    inc_all  = 1.0 - s_km_all
    return np.array([
        inc_all - (pt / (1.0 - pt)) * s_km_all if 0 < pt < 1 else np.nan
        for pt in pt_grid
    ])

# ── Load XGBoost-Cox predictions ───────────────────────────────────────────────
print('\nLoading XGBoost-Cox prediction CSV …')
_cox_pred_csv = os.path.join(RESULTS, 'xgboost_cox', 'xgb_cox_celltype_predictions.csv')
if not os.path.exists(_cox_pred_csv):
    raise FileNotFoundError(f'Prediction CSV not found: {_cox_pred_csv}')

cox_df = pd.read_csv(_cox_pred_csv, dtype={'year': str, 'album_id': str})
cox_df['year']     = cox_df['year'].str.strip()
cox_df['album_id'] = cox_df['album_id'].astype(str).str.strip()

# Rename true_label → event if needed
if 'event' not in cox_df.columns and 'true_label' in cox_df.columns:
    cox_df['event'] = cox_df['true_label']

# Join clinical data if time_to_event / event missing
if 'time_to_event' not in cox_df.columns or 'event' not in cox_df.columns:
    print('  [INFO] joining clinical data for event/time_to_event')
    _clin_combined = pd.concat([
        pd.read_csv(os.path.join(DATA, f), dtype={'year': str, 'album_id': str})[
            ['year', 'album_id', 'event', 'time_to_event']]
        for f in ('validation_set_clinical.csv', 'test_set_clinical.csv')
    ]).drop_duplicates(subset=['year', 'album_id'])
    for col in ['event', 'time_to_event']:
        if col in cox_df.columns:
            cox_df = cox_df.drop(columns=[col])
    cox_df = cox_df.merge(_clin_combined, on=['year', 'album_id'], how='left')

cox_df['time_to_event'] = pd.to_numeric(cox_df['time_to_event'], errors='coerce')
cox_df['event']         = pd.to_numeric(cox_df['event'],         errors='coerce').fillna(0).astype(int)

# Join age from clinical CSVs (needed for age-stratified analysis)
_age_df = pd.concat([
    pd.read_csv(os.path.join(DATA, f), dtype={'year': str, 'album_id': str})[
        ['year', 'album_id', 'age']]
    for f in ('validation_set_clinical.csv', 'test_set_clinical.csv')
    if os.path.exists(os.path.join(DATA, f))
], ignore_index=True).drop_duplicates(subset=['year', 'album_id'])
_age_df['year']     = _age_df['year'].str.strip()
_age_df['album_id'] = _age_df['album_id'].astype(str).str.strip()
_age_df['age']      = pd.to_numeric(_age_df['age'], errors='coerce')
if 'age' in cox_df.columns:
    cox_df = cox_df.drop(columns=['age'])
cox_df = cox_df.merge(_age_df, on=['year', 'album_id'], how='left')
n_missing_age = cox_df['age'].isna().sum()
if n_missing_age:
    print(f'  [WARN] {n_missing_age} rows missing age after join')

val_cox = cox_df[cox_df['split'] == 'validation'].copy().reset_index(drop=True)
te_cox  = cox_df[cox_df['split'] == 'test'].copy().reset_index(drop=True)

# Filter out rows with missing/invalid time_to_event in test set
valid_te_mask = np.isfinite(te_cox['time_to_event'].values) & (te_cox['time_to_event'].values >= 0)
if not np.all(valid_te_mask):
    print(f'  [INFO] dropping {(~valid_te_mask).sum()} test rows with invalid time_to_event')
    te_cox = te_cox.loc[valid_te_mask].reset_index(drop=True)

km_s5_te  = km_survival_at_horizon(te_cox['time_to_event'].values, te_cox['event'].values, DAYS_5Y)
km_inc_te = 1.0 - km_s5_te
print(f'  Validation rows: {len(val_cox)}  |  Test rows (full survival cohort): {len(te_cox)}')
print(f'  Test KM 5-year cumulative incidence: {km_inc_te:.3f} (S(5y)={km_s5_te:.3f})')

# ── Platt-calibrate each variant on evaluable validation rows ──────────────────
# Exclude early-censored validation rows (event == 0 & tte <= 5y) when fitting
# logistic regression, while keeping late progressors (event == 1 & tte > 5y)
# as 5-year negatives so calibration prevalence matches the KM 5-year incidence.
va_ev  = val_cox['event'].values.astype(int)
va_tte = val_cox['time_to_event'].values
_calib_mask_va = np.isfinite(va_tte) & (va_tte >= 0) & ~((va_ev == 0) & (va_tte <= DAYS_5Y))
has5y_va_calib = ((va_ev[_calib_mask_va] == 1) & (va_tte[_calib_mask_va] <= DAYS_5Y))

print(f'\n  Platt calibration: fitted on {_calib_mask_va.sum()} / {len(val_cox)} evaluable validation rows '
      f'(5y positive rate={has5y_va_calib.mean():.3f})')

_COX_VARIANTS = [
    ('XGBoost-Cox — All',        'prob_all'),
    ('XGBoost-Cox — Clinical',   'prob_clin'),
    ('XGBoost-Cox — Morphology', 'prob_morph'),
]

calibrated = {}   # name → te_calib_probs (aligned with full te_cox)

for cname, pcol in _COX_VARIANTS:
    if pcol not in cox_df.columns:
        print(f'  [skip] {cname}: column {pcol} not found'); continue
    va_sc_calib = val_cox.loc[_calib_mask_va, pcol].values.astype(float)
    te_sc       = te_cox[pcol].values.astype(float)

    if has5y_va_calib.sum() == 0 or (~has5y_va_calib).sum() == 0:
        print(f'  [WARN] {cname}: calibration subset has no class variance — cannot Platt calibrate')
        continue
    try:
        te_calib = platt_calibrate(va_sc_calib, has5y_va_calib.astype(int), te_sc)
        calibrated[cname] = te_calib
        p5, p50, p95 = np.percentile(te_calib, [5, 50, 95])
        print(f'  {cname}: calibrated probabilities — '
              f'min={te_calib.min():.3f}  p5={p5:.3f}  median={p50:.3f}'
              f'  p95={p95:.3f}  max={te_calib.max():.3f}')
    except Exception as exc:
        print(f'  [WARN] {cname}: Platt calibration failed — {exc}')

if not calibrated:
    raise RuntimeError('No models successfully calibrated — check prediction CSV.')

# ── Reusable Survival DCA compute + plot + save ───────────────────────────────
STYLES = {
    'XGBoost-Cox — All':        dict(color='#1a6faf', lw=3.0, ls='-', zorder=5),
    'XGBoost-Cox — Clinical':   dict(color='#cc5500', lw=2.5, ls='-', zorder=4),
    'XGBoost-Cox — Morphology': dict(color='#2ca02c', lw=2.5, ls='-', zorder=4),
    'Treat all':                dict(color='black',   lw=1.8, ls='-', zorder=2),
    'Treat none':               dict(color='black',   lw=1.4, ls='--',zorder=1),
}
LABELS = {
    'XGBoost-Cox — All':        'XGBoost-Cox (All features)',
    'XGBoost-Cox — Clinical':   'XGBoost-Cox (Clinical)',
    'XGBoost-Cox — Morphology': 'XGBoost-Cox (Morphology)',
    'Treat all':                'Treat all',
    'Treat none':               'Treat none',
}

def _clip(nb):
    """Standard DCA convention: clip NB at 0."""
    return np.where(nb < 0, 0.0, nb)

def run_survival_dca(calibrated_subset, time_arr, event_arr, png_path, csv_path, title_suffix=''):
    """
    Compute Kaplan-Meier survival-adjusted DCA curves and save figure + CSV.
    """
    pt_grid = np.linspace(PT_MIN, PT_MAX, PT_STEPS)

    dca = {}
    dca['Treat all']  = survival_dca_treat_all(time_arr, event_arr, pt_grid, DAYS_5Y)
    dca['Treat none'] = np.zeros(PT_STEPS)

    for name, te_probs in calibrated_subset.items():
        nb = survival_dca_net_benefit(time_arr, event_arr, te_probs, pt_grid, DAYS_5Y)
        dca[name] = nb
        if np.any(~np.isnan(nb)):
            best_i  = np.nanargmax(nb)
            neg_idx = np.where(nb < 0)[0]
            cross_str = f'{pt_grid[neg_idx[0]]*100:.1f}%' if len(neg_idx) > 0 else f'>{PT_MAX*100:.0f}%'
            print(f'  {name}: max NB={np.nanmax(nb):.4f} at pt={pt_grid[best_i]*100:.1f}% '
                  f'| crosses y=0 at {cross_str}')
        else:
            print(f'  {name}: all NB values are NaN — check calibration')

    # Save CSV
    dca_df = pd.DataFrame({'threshold_prob': np.round(pt_grid, 5)})
    for name, nb in dca.items():
        dca_df[name] = np.round(nb, 6)
    dca_df.to_csv(csv_path, index=False)
    print(f'  Saved CSV: {csv_path}')

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    for ref_name in ('Treat none', 'Treat all'):
        nb = dca.get(ref_name)
        if nb is None: continue
        sty = dict(STYLES[ref_name])
        ax.plot(pt_grid, _clip(nb), label=LABELS[ref_name], **sty)

    for name in ('XGBoost-Cox — All',):
        nb = dca.get(name)
        if nb is None: continue
        sty = dict(STYLES[name])
        ax.plot(pt_grid, _clip(nb), label=LABELS[name], **sty)

    ax.set_xlabel('Threshold probability', fontsize=12, labelpad=6)
    ax.set_ylabel('Net benefit',           fontsize=12, labelpad=6)
    ax.set_xlim(PT_MIN, PT_MAX)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.axhline(0, color='black', lw=0.7, alpha=0.4)
    ax.grid(True, which='major', alpha=0.20, lw=0.7, color='#bbbbbb')
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=10, loc='upper right', framealpha=0.92,
              edgecolor='#cccccc', fancybox=False)
    if title_suffix:
        ax.set_title(f'Decision Curve Analysis{title_suffix}', fontsize=11, pad=8)
    plt.tight_layout()
    fig.savefig(png_path, dpi=600, bbox_inches='tight')
    fig.savefig(png_path.replace('.png', '.svg'), bbox_inches='tight')

    plt.close()
    print(f'  Saved plot: {png_path}')


# ── Full population Survival DCA ───────────────────────────────────────────────
print('\n── Survival DCA: full test set ──')
run_survival_dca(
    calibrated_subset=calibrated,
    time_arr=te_cox['time_to_event'].values,
    event_arr=te_cox['event'].values,
    png_path=os.path.join(RESULTS, 'decision_curve_analysis.png'),
    csv_path=os.path.join(RESULTS, 'dca_data.csv'),
)

# ── Age > 50 subgroup Survival DCA ─────────────────────────────────────────────
print('\n── Survival DCA: age > 50 subgroup ──')

age_mask = (te_cox['age'].values > 50)
n_age50  = int(age_mask.sum())
print(f'  Test rows with age > 50: {n_age50} / {len(te_cox)}')

if n_age50 == 0:
    print('  [WARN] No test rows with age > 50 — skipping age-stratified DCA.')
else:
    te_time_age50  = te_cox['time_to_event'].values[age_mask]
    te_event_age50 = te_cox['event'].values[age_mask]
    km_s5_age50    = km_survival_at_horizon(te_time_age50, te_event_age50, DAYS_5Y)
    km_inc_age50   = 1.0 - km_s5_age50

    if np.isnan(km_s5_age50) or km_inc_age50 <= 0:
        print('  [WARN] No 5-year events in age > 50 subset — skipping.')
    else:
        print(f'  Age > 50 KM 5-year cumulative incidence: {km_inc_age50:.3f} '
              f'(S(5y)={km_s5_age50:.3f})')

        calibrated_age50 = {
            cname: te_probs[age_mask]
            for cname, te_probs in calibrated.items()
        }

        run_survival_dca(
            calibrated_subset=calibrated_age50,
            time_arr=te_time_age50,
            event_arr=te_event_age50,
            png_path=os.path.join(RESULTS, 'decision_curve_analysis_age50plus.png'),
            csv_path=os.path.join(RESULTS, 'dca_data_age50plus.csv'),
            title_suffix=', age > 50',
        )

print('\nDone.')
