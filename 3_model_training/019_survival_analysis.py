"""
019_survival_analysis.py
=======================
Cox proportional hazards survival analysis using model risk scores as
time-to-MN predictor in the held-out test set.

Addresses reviewer comment 3.

Three follow-up windows:
  - Full: all available follow-up time
  - 1-year: censor all events/follow-up at 365 days
  - 2-year: censor all events/follow-up at 730 days

For each window: Cox PH model with risk score as continuous predictor.
Reports: HR per SD increase in risk score, 95% CI, p-value, concordance index.

Models evaluated:
  XGBoost — All (CT, K=1000)
  XGBoost — Clinical Only
  XGBoost — Morphology (p95/p05)
  XGBoost-Cox variants (All / Clinical / Morphology)

Inputs:
    data/test_set_clinical.csv
    results/xgboost/xgb_celltype_{tag}_predictions.csv
    results/xgboost_cox/xgb_cox_celltype_{tag}_predictions.csv

Outputs:
    results/survival_analysis.csv
    results/figures/survival_km_{window}.png   (KM curves for XGBoost All)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

_here       = os.path.dirname(os.path.abspath(__file__))
BASE        = os.path.dirname(os.path.dirname(_here))
BASE        = os.path.join(BASE, 'model_training')
DATA        = os.path.join(BASE, 'data')
XGB_DIR     = os.path.join(BASE, 'results', 'xgboost')
XGB_COX_DIR = os.path.join(BASE, 'results', 'xgboost_cox')
OUT_DIR     = os.path.join(BASE, 'results')
FIGURES_DIR = os.path.join(BASE, 'results', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

WINDOWS = {
    'full':   None,
    '1year':  1.0,
    '2year':  2.0,
}

# ── Load survival metadata from clinical CSV (no xlsx needed) ─────────────────
xl = pd.read_csv(os.path.join(DATA, 'test_set_clinical.csv'),
                 dtype={'year': str, 'album_id': str})
xl['year']     = xl['year'].str.strip()
xl['album_id'] = xl['album_id'].astype(str).str.strip()
xl['event']    = xl['event'].fillna(0).astype(int)
xl['time_to_event'] = pd.to_numeric(xl['time_to_event'], errors='coerce') / 365.25

# ── Load model probabilities ──────────────────────────────────────────────────
# Use XGBoost-all predictions as the base frame for row alignment
_xgb_all_path = os.path.join(XGB_DIR, 'xgb_celltype_all_predictions.csv')
pred_base = pd.read_csv(_xgb_all_path)
pred_base = pred_base[pred_base['split'] == 'test'].reset_index(drop=True)
pred_base['album_id'] = pred_base['album_id'].astype(str).str.strip()
pred_base['year']     = pred_base['year'].astype(str).str.strip()

# Merge survival metadata
df_base = pred_base.merge(xl[['album_id', 'year', 'time_to_event', 'event']],
                          on=['album_id', 'year'], how='left')
assert df_base['time_to_event'].isna().sum() == 0, "Missing time_to_event after merge"

model_probs = {}

# XGBoost models
for tag, name in [('all',        'XGBoost — All (CT, K=1000)'),
                  ('clinical',   'XGBoost — Clinical Only'),
                  ('morphology', 'XGBoost — Morphology (p95/p05)')]:
    path = os.path.join(XGB_DIR, f'xgb_celltype_{tag}_predictions.csv')
    if not os.path.exists(path):
        print(f"  Skipping {name}: {path} not found")
        continue
    pred = pd.read_csv(path)
    t = pred[pred['split'] == 'test'].reset_index(drop=True)
    prob_col = 'prob' if 'prob' in t.columns else t.filter(like='prob').columns[0]
    model_probs[name] = t[prob_col].values

# XGBoost-Cox celltype (013b) — log-hazard scores from prediction CSVs
for sfx, name in [('_celltype',            'XGBoost-Cox — All (celltype)'),
                  ('_celltype_clinical',   'XGBoost-Cox — Clinical Only'),
                  ('_celltype_morphology', 'XGBoost-Cox — Morphology (celltype)')]:
    path = os.path.join(XGB_COX_DIR, f'xgb_cox{sfx}_test_predictions.csv')
    if not os.path.exists(path):
        print(f"  Skipping {name}: {path} not found")
        continue
    pred = pd.read_csv(path, dtype={'year': str, 'album_id': str})
    pred['year']     = pred['year'].str.strip()
    pred['album_id'] = pred['album_id'].astype(str).str.strip()
    # Align to df_base row order by year+album_id
    merged_cox = df_base[['album_id', 'year']].merge(
        pred[['album_id', 'year', 'prob']], on=['album_id', 'year'], how='left')
    model_probs[name] = merged_cox['prob'].values



def apply_window(df, max_days):
    """Censor events and follow-up beyond max_days."""
    out = df.copy()
    if max_days is not None:
        # Events occurring after window → censored at window edge
        out.loc[out['time_to_event'] > max_days, 'event'] = 0
        out['time_to_event'] = out['time_to_event'].clip(upper=max_days)
        # Exclude subjects with zero follow-up after censoring
        out = out[out['time_to_event'] > 0].reset_index(drop=True)
    return out


def run_cox(df_win, risk_scores):
    """Fit Cox PH with standardized risk score. Returns HR, CI, p, concordance."""
    # Align risk scores to df_win indices (after window filtering)
    rs = risk_scores[df_win.index.values] if hasattr(df_win.index, 'values') else risk_scores
    rs_std = StandardScaler().fit_transform(rs.reshape(-1, 1)).flatten()
    cox_df = pd.DataFrame({
        'duration':   df_win['time_to_event'].values,
        'event':      df_win['event'].values,
        'risk_score': rs_std,
    })
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(cox_df, duration_col='duration', event_col='event')
    summary = cph.summary
    hr     = float(np.exp(summary.loc['risk_score', 'coef']))
    hr_lo  = float(np.exp(summary.loc['risk_score', 'coef lower 95%']))
    hr_hi  = float(np.exp(summary.loc['risk_score', 'coef upper 95%']))
    pval   = float(summary.loc['risk_score', 'p'])
    cindex = float(cph.concordance_index_)
    return hr, hr_lo, hr_hi, pval, cindex


rows = []

for win_name, max_days in WINDOWS.items():
    df_win = apply_window(df_base, max_days)
    n_events = int(df_win['event'].sum())
    n_total  = len(df_win)
    print(f"\n{'='*60}")
    print(f"Window: {win_name} | n={n_total}, events={n_events}")

    for name, probs in model_probs.items():
        try:
            rs = probs[df_win.index.values] if max_days is not None else probs
            hr, hr_lo, hr_hi, pval, cindex = run_cox(df_win, rs)
            rows.append({
                'model':    name,
                'window':   win_name,
                'n':        n_total,
                'n_events': n_events,
                'HR':       round(hr, 3),
                'HR_lo95':  round(hr_lo, 3),
                'HR_hi95':  round(hr_hi, 3),
                'p_value':  round(pval, 5),
                'c_index':  round(cindex, 4),
            })
            sig = '***' if pval<0.001 else '**' if pval<0.01 else '*' if pval<0.05 else 'ns'
            print(f"  {name}: HR={hr:.3f} [{hr_lo:.3f}–{hr_hi:.3f}], "
                  f"p={pval:.5f} {sig}, C={cindex:.4f}")
        except Exception as e:
            print(f"  {name}: FAILED — {e}")

# Save results
result_df = pd.DataFrame(rows)
result_df.to_csv(f'{OUT_DIR}/survival_analysis.csv', index=False)
print(f"\nSaved: {OUT_DIR}/survival_analysis.csv")

# ── KM curves: XGBoost All by risk tertile (full follow-up) ──────────────────
print("\nGenerating KM curves for XGBoost All model...")
df_full = apply_window(df_base, None)
rs_all  = model_probs['XGBoost — All (CT, K=1000)']

# Use only preleukemia and control (exclude if any other groups remain)
# Stratify by tertile of risk score among ALL test samples
tertiles = np.percentile(rs_all, [33.3, 66.7])
labels   = np.digitize(rs_all, tertiles)  # 0=low, 1=mid, 2=high

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = ['#2196F3', '#FF9800', '#F44336']
tier_names = ['Low risk', 'Mid risk', 'High risk']

for win_name, max_days in WINDOWS.items():
    df_w = apply_window(df_base, max_days)
    ax_idx = list(WINDOWS.keys()).index(win_name)
    ax = axes[ax_idx]

    for tier in [0, 1, 2]:
        mask = labels[df_w.index.values] == tier if max_days is not None else labels == tier
        sub  = df_w[mask].reset_index(drop=True)
        kmf  = KaplanMeierFitter()
        kmf.fit(sub['time_to_event'], event_observed=sub['event'],
                label=f"{tier_names[tier]} (n={len(sub)})")
        kmf.plot_survival_function(ax=ax, color=colors[tier], ci_show=True, ci_alpha=0.15)

    win_label = ('Full follow-up' if win_name=='full' else
                 '1-year window'  if win_name=='1year' else '2-year window')
    ax.set_title(f'KM — {win_label}', fontsize=11)
    ax.set_xlabel('Years from blood smear', fontsize=10)
    ax.set_ylabel('MN-free survival', fontsize=10)
    ax.set_ylim(0.88, 1.01)
    ax.legend(fontsize=8)

plt.suptitle('Kaplan-Meier curves by XGBoost All risk tertile', fontsize=13, y=1.02)
plt.tight_layout()
km_path = f'{FIGURES_DIR}/survival_km_all_windows.png'
plt.savefig(km_path, dpi=600, bbox_inches='tight')
plt.savefig(km_path.replace('.png', '.svg'), bbox_inches='tight')

plt.close()
print(f"Saved: {km_path}")

# Log-rank test for full follow-up
print("\nLog-rank test (full follow-up) — low vs high risk tertile:")
mask_lo = (labels == 0)
mask_hi = (labels == 2)
lr = logrank_test(
    df_base.loc[mask_lo, 'time_to_event'],
    df_base.loc[mask_hi, 'time_to_event'],
    event_observed_A=df_base.loc[mask_lo, 'event'],
    event_observed_B=df_base.loc[mask_hi, 'event'],
)
print(f"  p = {lr.p_value:.5f}, test statistic = {lr.test_statistic:.3f}")

print("\nDone.")
