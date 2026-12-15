"""
025_cindex_table.py
===================
Harrell's C-index with 95% bootstrap CI for every Cox model, evaluated on
the test set over three follow-up windows:

  full  — all available follow-up time
  1y    — censor events/follow-up at 365 days
  2y    — censor events/follow-up at 730 days

Models:
  ABMIL-Cox
  Transformer-Cox
  MaxPool-Cox
  XGBoost-Cox — All  (clinical + morphology)
  XGBoost-Cox — Clinical only
  XGBoost-Cox — Morphology only
  XGBoost-Cox Sensitivity — All
  XGBoost-Cox Sensitivity — Clinical
  XGBoost-Cox Sensitivity — Morphology

Inputs: same npy / CSV files used by 018_bootstrap_ci.py
        plus xgb_cox_sens_*_predictions.csv from 021.

Output:
  results/cindex_table.csv    — long-form table
  results/cindex_table_wide.csv — wide-form (model × window)

Usage:
    python scripts/remote/025_cindex_table.py
"""

import os, warnings
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

warnings.filterwarnings('ignore')

_here   = os.path.dirname(os.path.abspath(__file__))
BASE    = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
OUTDIR  = os.path.join(BASE, 'results')
os.makedirs(OUTDIR, exist_ok=True)

N_BOOT = 1000
SEED   = 42
rng    = np.random.default_rng(SEED)

WINDOWS = {
    'full':  None,
    '1y':    365.0,
    '2y':    730.0,
}

# ── Load clinical survival data ───────────────────────────────────────────────
def _load_clin(fname):
    df = pd.read_csv(os.path.join(DATA, fname), dtype={'year': str, 'album_id': str})
    df['year']          = df['year'].str.strip()
    df['album_id']      = df['album_id'].astype(str).str.strip()
    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce')
    df['event']         = df['event'].fillna(0).astype(int)
    return df

test_meta = _load_clin('test_set_clinical.csv')
val_meta  = _load_clin('validation_set_clinical.csv')

# Combined clinical (all three splits) — used to look up TTE for re-split
# sensitivity patients who may come from any original split.
all_clin = pd.concat([
    _load_clin('training_set_clinical.csv'),
    val_meta,
    test_meta,
], ignore_index=True).drop_duplicates(subset=['year', 'album_id'])

tte_te = test_meta['time_to_event'].values.astype(float)
evt_te = test_meta['event'].values.astype(int)

# ── C-index bootstrap ─────────────────────────────────────────────────────────
def cindex_bootstrap(scores, times, events, max_days=None, n=N_BOOT):
    """Harrell's C-index point estimate + 95% bootstrap CI.

    max_days: if set, censor all events and follow-up beyond this limit.
    Returns (ci, lo95, hi95) or (nan, nan, nan) on failure.
    """
    s = np.asarray(scores, dtype=float)
    t = np.asarray(times,  dtype=float).copy()
    e = np.asarray(events, dtype=float).copy()

    # Remove rows with missing TTE
    valid = np.isfinite(t) & np.isfinite(s)
    s, t, e = s[valid], t[valid], e[valid]
    if len(s) < 10:
        return np.nan, np.nan, np.nan

    if max_days is not None:
        # Events beyond window → censored at window edge
        e = np.where(t > max_days, 0.0, e)
        t = np.clip(t, None, max_days)
        # Exclude zero follow-up after censoring
        keep = t > 0
        s, t, e = s[keep], t[keep], e[keep]

    if e.sum() == 0:
        return np.nan, np.nan, np.nan

    try:
        ci = concordance_index(t, -s, e)   # negate: higher score → more risk
    except Exception:
        return np.nan, np.nan, np.nan

    boot = []
    n_samp = len(t)
    for _ in range(n):
        idx = rng.integers(0, n_samp, n_samp)
        tb, eb, sb = t[idx], e[idx], s[idx]
        if eb.sum() == 0:
            continue
        try:
            boot.append(concordance_index(tb, -sb, eb))
        except Exception:
            pass

    if len(boot) < 20:
        return ci, np.nan, np.nan

    return ci, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fmt(ci, lo, hi):
    """Format as 'X.XXX [X.XXX–X.XXX]', or 'n/a' on missing data."""
    if np.isnan(ci):
        return 'n/a'
    if np.isnan(lo):
        return f'{ci:.3f}'
    return f'{ci:.3f} [{lo:.3f}–{hi:.3f}]'


# ── Helper: load npy safely ───────────────────────────────────────────────────
def _load_npy(path):
    if not os.path.exists(path):
        return None
    p = np.load(path)
    if p.ndim > 1:
        p = p[:, 1] if p.shape[1] > 1 else p.flatten()
    return p.astype(float)


# ── Build source list: (name, scores, times, events) for the test set ─────────
# Each entry is aligned row-for-row with its survival data.
sources = []   # (display_name, test_scores, test_times, test_events)


# ── MIL-Cox models from npy ───────────────────────────────────────────────────
_npy_entries = [
    ('ABMIL-Cox',       'abmil_cox',       'abmil_cox'),
    ('Transformer-Cox', 'transformer_cox',  'transformer_cox'),
    ('MaxPool-Cox',     'maxpool_cox',      'maxpool_cox'),
]
for name, subdir, prefix in _npy_entries:
    rdir  = os.path.join(BASE, 'results', subdir)
    te_p  = _load_npy(os.path.join(rdir, f'{prefix}_test_probs.npy'))
    te_lbl = _load_npy(os.path.join(rdir, f'{prefix}_test_labels.npy'))
    if te_p is None:
        print(f'  [skip] {name}: test probs not found in {rdir}')
        continue
    n = len(te_p)
    # Event labels: prefer aligned npy, fall back to clinical CSV (assumes same order)
    if te_lbl is not None and len(te_lbl) == n:
        _evt = te_lbl.astype(int)
    else:
        _evt = evt_te[:n] if len(evt_te) >= n else evt_te
    _tte = tte_te[:n] if len(tte_te) >= n else tte_te
    sources.append((name, te_p, _tte, _evt))
    print(f'  Loaded {name}: n={n}')


# ── XGBoost-Cox (All / Clinical / Morphology) from combined prediction CSV ────
_cox_csv = os.path.join(BASE, 'results', 'xgboost_cox', 'xgb_cox_celltype_predictions.csv')
if os.path.exists(_cox_csv):
    _cox_df = pd.read_csv(_cox_csv, dtype={'year': str, 'album_id': str})
    _cox_df['time_to_event'] = pd.to_numeric(_cox_df.get('time_to_event'), errors='coerce')
    if 'event' not in _cox_df.columns and 'true_label' in _cox_df.columns:
        _cox_df['event'] = _cox_df['true_label']
    _te = _cox_df[_cox_df['split'] == 'test']
    for display, pcol in [('XGBoost-Cox — All',        'prob_all'),
                           ('XGBoost-Cox — Clinical',   'prob_clin'),
                           ('XGBoost-Cox — Morphology', 'prob_morph')]:
        if pcol not in _te.columns or len(_te) == 0:
            print(f'  [skip] {display}: column {pcol} not found')
            continue
        sources.append((display,
                        _te[pcol].values.astype(float),
                        _te['time_to_event'].values.astype(float),
                        _te['event'].values.astype(int)))
        print(f'  Loaded {display}: n={len(_te)}')
else:
    print(f'  [skip] XGBoost-Cox: {_cox_csv} not found — run 014 first')


# ── XGBoost-Cox Sensitivity from prediction CSVs (021) ───────────────────────
_sens_entries = [
    ('XGBoost-Cox Sensitivity — All',        'xgb_cox_sens_all_predictions.csv'),
    ('XGBoost-Cox Sensitivity — Clinical',   'xgb_cox_sens_clinical_predictions.csv'),
    ('XGBoost-Cox Sensitivity — Morphology', 'xgb_cox_sens_morphology_predictions.csv'),
]
for display, fname in _sens_entries:
    path = os.path.join(BASE, 'results', 'xgboost_cox', fname)
    if not os.path.exists(path):
        print(f'  [skip] {display}: {fname} not found — run 021 first')
        continue
    _df = pd.read_csv(path, dtype={'year': str, 'album_id': str})
    _df['year']     = _df['year'].str.strip()
    _df['album_id'] = _df['album_id'].astype(str).str.strip()
    _te = _df[_df['split'] == 'test'].copy()
    if len(_te) == 0:
        print(f'  [skip] {display}: no test rows'); continue
    # Join TTE from all_clin (sensitivity test set may include patients from any original split)
    _te = _te.merge(all_clin[['year', 'album_id', 'time_to_event', 'event']],
                    on=['year', 'album_id'], how='left',
                    suffixes=('', '_clin'))
    # Prefer clin column if original CSV lacks TTE
    if 'time_to_event_clin' in _te.columns:
        _te['time_to_event'] = _te['time_to_event_clin'].combine_first(
            pd.to_numeric(_te.get('time_to_event', pd.Series(dtype=float)), errors='coerce'))
    if 'event_clin' in _te.columns:
        _te['event'] = _te['event_clin'].combine_first(
            _te.get('event', pd.Series(dtype=float)).fillna(_te.get('true_label', 0)))
    missing = _te['time_to_event'].isna().sum()
    if missing:
        print(f'  [warn] {display}: {missing} rows missing TTE after join')
    prob_col = 'prob' if 'prob' in _te.columns else \
               next((c for c in _te.columns if c.startswith('prob')), None)
    if prob_col is None:
        print(f'  [skip] {display}: no prob column'); continue
    sources.append((display,
                    _te[prob_col].values.astype(float),
                    pd.to_numeric(_te['time_to_event'], errors='coerce').values.astype(float),
                    _te['event'].fillna(0).values.astype(int)))
    print(f'  Loaded {display}: n={len(_te)}')


print(f'\nTotal models loaded: {len(sources)}')

# ── Compute C-index for every model × window combination ─────────────────────
print(f'\nComputing C-index with {N_BOOT}-iteration bootstrap …')

long_rows = []
wide_rows = []

for name, scores, times, events in sources:
    wide = {'model': name}
    print(f'  {name}')

    for win_name, max_days in WINDOWS.items():
        ci, lo, hi = cindex_bootstrap(scores, times, events, max_days=max_days)
        long_rows.append({
            'model':   name,
            'window':  win_name,
            'c_index': round(ci, 4) if not np.isnan(ci) else np.nan,
            'ci_lo95': round(lo, 4) if not np.isnan(lo) else np.nan,
            'ci_hi95': round(hi, 4) if not np.isnan(hi) else np.nan,
            'formatted': fmt(ci, lo, hi),
        })
        wide[f'cindex_{win_name}'] = fmt(ci, lo, hi)
        print(f'    {win_name:5s}: {fmt(ci, lo, hi)}')

    wide_rows.append(wide)

# ── Save outputs ──────────────────────────────────────────────────────────────
long_df = pd.DataFrame(long_rows)
wide_df = pd.DataFrame(wide_rows)

long_path = os.path.join(OUTDIR, 'cindex_table.csv')
wide_path = os.path.join(OUTDIR, 'cindex_table_wide.csv')

long_df.to_csv(long_path, index=False)
wide_df.to_csv(wide_path, index=False)

print(f'\nSaved: {long_path}')
print(f'Saved: {wide_path}')

print('\n' + '='*70)
print('C-INDEX SUMMARY TABLE')
print('='*70)
print(wide_df.to_string(index=False))
print('\nDone.')
