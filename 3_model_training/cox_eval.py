"""
cox_eval.py
===========
Shared Cox proportional-hazards evaluation utility.
Imported by 005_abmil_cox.py, 006_transformer_cox.py, 007_maxpool_cox.py,
008_xgboost_cox_celltype.py.

Call `cox_eval(scores, clin_df, base_dir, split)` after inference.

`clin_df` must be the clinical DataFrame already loaded by the calling script
(row-aligned with `scores`). It must contain 'album_id', 'year', and ideally
'time_to_event' and 'event'. No xlsx files are required.

Returns a dict with 'c_index', 'hr', 'hr_lo95', 'hr_hi95', 'p_value'.
"""

import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler


def cox_eval(scores, clin_df, base_dir, split):
    """
    Compute Cox PH metrics for a model on val or test split.

    Parameters
    ----------
    scores    : 1-D array of predicted log-hazard or probability scores
                (higher = more risk), row-aligned with clin_df
    clin_df   : clinical DataFrame with 'album_id', 'year', 'time_to_event',
                and 'event' columns (the same df used for data loading)
    base_dir  : project root — kept for API compatibility, no longer used
    split     : 'val' or 'test' — kept for API compatibility, no longer used

    Returns
    -------
    dict with c_index, hr, hr_lo95, hr_hi95, p_value
    """
    df = clin_df[['album_id', 'year']].copy()
    df['score'] = np.asarray(scores)

    # Attach survival columns from clin_df if present
    for col in ('time_to_event', 'event'):
        if col in clin_df.columns:
            df[col] = clin_df[col].values

    if 'time_to_event' not in df.columns or 'event' not in df.columns:
        print("  [cox_eval] WARNING: time_to_event or event missing — skipping Cox eval")
        return dict(c_index=np.nan, hr=np.nan, hr_lo95=np.nan,
                    hr_hi95=np.nan, p_value=np.nan)

    df['time_to_event'] = pd.to_numeric(df['time_to_event'], errors='coerce')
    ok = df['time_to_event'].notna() & (df['time_to_event'] > 0)
    df = df[ok].copy()

    if df['event'].sum() == 0:
        return dict(c_index=np.nan, hr=np.nan, hr_lo95=np.nan,
                    hr_hi95=np.nan, p_value=np.nan)

    # Standardise score (HR interpreted as per-SD increase)
    df['risk_score'] = StandardScaler().fit_transform(
        df['score'].values.reshape(-1, 1)
    ).flatten()

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df[['time_to_event', 'event', 'risk_score']],
            duration_col='time_to_event', event_col='event')
    s = cph.summary.loc['risk_score']
    return dict(
        c_index  = round(float(cph.concordance_index_), 4),
        hr       = round(float(np.exp(s['coef'])), 3),
        hr_lo95  = round(float(np.exp(s['coef lower 95%'])), 3),
        hr_hi95  = round(float(np.exp(s['coef upper 95%'])), 3),
        p_value  = float(s['p']),
    )


def print_cox(label, result):
    print(f"  Cox [{label}]: C-index={result['c_index']:.4f} | "
          f"HR={result['hr']:.3f} [{result['hr_lo95']:.3f}–{result['hr_hi95']:.3f}] "
          f"p={result['p_value']:.5f}")
