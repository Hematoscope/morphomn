"""
028_cindex_by_horizon.py
========================
Harrell's C-index for the XGBoost-Cox (All) model at four prediction
horizons (1, 2, 3, 5 years), with 95% bootstrap CIs and pairwise
paired-bootstrap comparison of C-indices across horizons.

The same concordance_index / bootstrap approach used by 025_cindex_table.py
and 026_model_comparison.py is applied here for methodological consistency.

Pairwise comparison:
  For each of the 6 horizon pairs, C-indices are compared using a
  paired bootstrap (identical resample indices across all horizons so
  that ΔC-index distributions are correlated).  Two-sided p-value:
      p = 2 × min(P(ΔC > 0), P(ΔC < 0))  floored at 1/N_BOOT.

Inputs:
    data/test_set_clinical.csv
    results/xgboost_cox/xgb_cox_celltype_predictions.csv

Outputs:
    results/cindex_by_horizon.csv           — point estimate + 95% CI per horizon
    results/cindex_pairwise_comparison.csv  — 6 pairwise Δ, CI, p-value
    results/cindex_by_horizon_summary.txt   — human-readable digest

Usage:
    python scripts/remote/028_cindex_by_horizon.py
"""

import os
import warnings
import itertools
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
FIGURES = os.path.join(BASE, 'results', 'figures')
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

N_BOOT = 2000
SEED   = 42
rng    = np.random.default_rng(SEED)

HORIZONS = [
    ('1y',  365),
    ('2y',  730),
    ('3y', 1095),
    ('5y', 1825),
]

# ── Load test-set survival metadata ───────────────────────────────────────────
print("Loading data …")
meta = pd.read_csv(
    os.path.join(DATA, 'test_set_clinical.csv'),
    dtype={'year': str, 'album_id': str},
)
meta['year']          = meta['year'].str.strip()
meta['album_id']      = meta['album_id'].astype(str).str.strip()
meta['time_to_event'] = pd.to_numeric(meta['time_to_event'], errors='coerce')
meta['event']         = meta['event'].fillna(0).astype(int)

tte_te = meta['time_to_event'].values.astype(float)
evt_te = meta['event'].values.astype(int)

# ── Load XGBoost-Cox (All) scores ─────────────────────────────────────────────
_cox_csv = os.path.join(RESULTS, 'xgboost_cox', 'xgb_cox_celltype_predictions.csv')
if not os.path.exists(_cox_csv):
    raise FileNotFoundError(
        f"Prediction file not found: {_cox_csv}\n"
        "Run 014_xgboost_cox_celltype_predictions.py first."
    )

cox_df = pd.read_csv(_cox_csv, dtype={'year': str, 'album_id': str})
cox_df['year']     = cox_df['year'].str.strip()
cox_df['album_id'] = cox_df['album_id'].astype(str).str.strip()
test_df = cox_df[cox_df['split'] == 'test'].reset_index(drop=True)

# Identify the probability column (prob_all or prob)
_prob_col = 'prob_all' if 'prob_all' in test_df.columns else 'prob'
scores = test_df[_prob_col].values.astype(float)

# Align survival data: prefer TTE already in prediction CSV, else fall back
# to test_set_clinical.csv (assumed row-aligned when lengths match)
if 'time_to_event' in test_df.columns:
    tte = pd.to_numeric(test_df['time_to_event'], errors='coerce').values.astype(float)
    evt = test_df['event'].fillna(test_df.get('true_label', 0)).values.astype(int) \
        if 'event' in test_df.columns else \
        test_df.get('true_label', pd.Series(0, index=test_df.index)).values.astype(int)
else:
    assert len(scores) == len(tte_te), (
        f"Score length ({len(scores)}) ≠ test_set_clinical.csv length ({len(tte_te)}). "
        "Provide time_to_event in the prediction CSV or ensure row alignment."
    )
    tte = tte_te
    evt = evt_te

valid = np.isfinite(tte) & np.isfinite(scores)
scores, tte, evt = scores[valid], tte[valid], evt[valid]
print(f"Test set: {len(scores):,} samples, {evt.sum()} events")


# ── C-index with optional time censoring ──────────────────────────────────────
def apply_window(scores_in, tte_in, evt_in, max_days):
    """Return (scores, times, events) censored at max_days."""
    s = scores_in.copy()
    t = tte_in.copy()
    e = evt_in.copy()
    e = np.where(t > max_days, 0, e)
    t = np.clip(t, None, max_days)
    keep = t > 0
    return s[keep], t[keep], e[keep]


def cindex_ci(scores_w, tte_w, evt_w, n=N_BOOT):
    """Point estimate + 95% bootstrap CI for Harrell's C-index."""
    if evt_w.sum() == 0 or len(scores_w) < 10:
        return np.nan, np.nan, np.nan
    try:
        ci_pt = concordance_index(tte_w, -scores_w, evt_w)
    except Exception:
        return np.nan, np.nan, np.nan

    boot = []
    n_samp = len(tte_w)
    for _ in range(n):
        idx = rng.integers(0, n_samp, n_samp)
        if evt_w[idx].sum() == 0:
            continue
        try:
            boot.append(concordance_index(tte_w[idx], -scores_w[idx], evt_w[idx]))
        except Exception:
            pass

    if len(boot) < 20:
        return ci_pt, np.nan, np.nan
    return ci_pt, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fmt(ci, lo, hi):
    if np.isnan(ci):
        return 'n/a'
    if np.isnan(lo):
        return f'{ci:.3f}'
    return f'{ci:.3f} [{lo:.3f}–{hi:.3f}]'


# ── Point estimates and CIs ───────────────────────────────────────────────────
print(f"\nComputing C-index per horizon (bootstrap n={N_BOOT}) …")

rows_ci      = []
windowed     = {}   # label → (scores_w, tte_w, evt_w)

for label, max_days in HORIZONS:
    s_w, t_w, e_w = apply_window(scores, tte, evt, max_days)
    ci_pt, lo, hi  = cindex_ci(s_w, t_w, e_w)
    windowed[label] = (s_w, t_w, e_w)
    rows_ci.append({
        'horizon':  label,
        'max_days': max_days,
        'n':        len(s_w),
        'n_events': int(e_w.sum()),
        'c_index':  round(ci_pt, 4) if not np.isnan(ci_pt) else np.nan,
        'ci_lo95':  round(lo, 4)    if not np.isnan(lo)    else np.nan,
        'ci_hi95':  round(hi, 4)    if not np.isnan(hi)    else np.nan,
        'formatted': fmt(ci_pt, lo, hi),
    })
    print(f"  {label}: {fmt(ci_pt, lo, hi)}  (n={len(s_w):,}, events={int(e_w.sum())})")

df_ci = pd.DataFrame(rows_ci)
out_ci = os.path.join(RESULTS, 'cindex_by_horizon.csv')
df_ci.to_csv(out_ci, index=False)
print(f"\nSaved: {out_ci}")


# ── Pairwise paired-bootstrap comparison ──────────────────────────────────────
# Resample is drawn from the FULL test set (before censoring) so that the same
# subjects appear across all horizons — this preserves pairing across windows.
print(f"\nComputing pairwise paired-bootstrap comparisons (n={N_BOOT}) …")

rng2     = np.random.default_rng(SEED + 1)
n_full   = len(scores)
labels   = [h[0] for h in HORIZONS]
max_days_map = {h[0]: h[1] for h in HORIZONS}

# Collect paired bootstrap draws
paired = {lab: [] for lab in labels}
for b in range(N_BOOT):
    if (b + 1) % 500 == 0:
        print(f"  … {b + 1}/{N_BOOT}")
    boot_idx = rng2.integers(0, n_full, n_full)
    s_b_full = scores[boot_idx]
    t_b_full = tte[boot_idx]
    e_b_full = evt[boot_idx]
    row_ok   = True
    row_vals = {}
    for lab in labels:
        s_w, t_w, e_w = apply_window(s_b_full, t_b_full, e_b_full, max_days_map[lab])
        if e_w.sum() == 0 or len(s_w) < 10:
            row_ok = False
            break
        try:
            row_vals[lab] = concordance_index(t_w, -s_w, e_w)
        except Exception:
            row_ok = False
            break
    if row_ok:
        for lab in labels:
            paired[lab].append(row_vals[lab])

paired_arr = {lab: np.array(vals) for lab, vals in paired.items()}
n_paired   = len(next(iter(paired_arr.values())))
print(f"  Valid paired resamples: {n_paired}/{N_BOOT}")

# Point estimates for each horizon (re-use from rows_ci)
ci_pt_map = {r['horizon']: r['c_index'] for r in rows_ci}

rows_pw = []
for a, b_lab in itertools.combinations(labels, 2):
    delta_pt   = ci_pt_map[a] - ci_pt_map[b_lab]
    delta_boot = paired_arr[a] - paired_arr[b_lab]
    lo_d, hi_d = np.percentile(delta_boot, [2.5, 97.5])
    p_val = 2.0 * min(
        float(np.mean(delta_boot > 0)),
        float(np.mean(delta_boot < 0)),
    )
    p_val = max(p_val, 1.0 / n_paired)
    sig   = ('***' if p_val < 0.001 else
             '**'  if p_val < 0.01  else
             '*'   if p_val < 0.05  else 'ns')
    rows_pw.append({
        'horizon_A':    a,
        'horizon_B':    b_lab,
        'c_index_A':    round(ci_pt_map[a],     4),
        'c_index_B':    round(ci_pt_map[b_lab],  4),
        'delta':        round(delta_pt,  4),
        'delta_lo95':   round(lo_d,      4),
        'delta_hi95':   round(hi_d,      4),
        'p_value':      round(p_val,     5),
        'significance': sig,
    })
    print(f"  {a} vs {b_lab}: Δ={delta_pt:+.4f} [{lo_d:+.4f}–{hi_d:+.4f}]  "
          f"p={p_val:.4f} {sig}")

df_pw = pd.DataFrame(rows_pw)
out_pw = os.path.join(RESULTS, 'cindex_pairwise_comparison.csv')
df_pw.to_csv(out_pw, index=False)
print(f"\nSaved: {out_pw}")


# ── Human-readable summary ────────────────────────────────────────────────────
lines = []
lines.append("=" * 65)
lines.append("C-INDEX BY PREDICTION HORIZON  —  028_cindex_by_horizon.py")
lines.append("Model: XGBoost-Cox — All (clinical + morphology)")
lines.append("=" * 65)

lines.append(f"\nHarrell's C-index (95% bootstrap CI, n_boot={N_BOOT}):")
for _, r in df_ci.iterrows():
    lines.append(
        f"  {r['horizon']:4s}: {r['formatted']:25s} "
        f"| n={r['n']:,}, events={r['n_events']}"
    )

lines.append("\nPairwise paired-bootstrap comparison (Δ = A − B):")
lines.append(
    f"  {'Comparison':<13} {'Δ C-index':>10} "
    f"{'95% CI':>22} {'p-value':>9} {'Sig':>5}"
)
for _, r in df_pw.iterrows():
    comp   = f"{r['horizon_A']} vs {r['horizon_B']}"
    ci_str = f"[{r['delta_lo95']:+.4f}–{r['delta_hi95']:+.4f}]"
    lines.append(
        f"  {comp:<13} {r['delta']:>+10.4f} {ci_str:>22} "
        f"{r['p_value']:>9.4f} {r['significance']:>5}"
    )

lines.append(
    f"\nNote: paired bootstrap (n={n_paired} valid resamples); same resample"
    " indices\n  used across all horizons; each horizon applies its own"
    " censoring."
)
lines.append("=" * 65)

summary = "\n".join(lines)
print("\n" + summary)

out_sum = os.path.join(RESULTS, 'cindex_by_horizon_summary.txt')
with open(out_sum, 'w') as f:
    f.write(summary)
print(f"\nSaved: {out_sum}")
print("\nDone.")
