"""
003_celltype_build_celltype_features.py
==============================
Build a patient-level feature matrix where image embeddings are aggregated
**per cell type** rather than globally.

For each patient × cell type combination, compute:
    mean, p95 (95th percentile), and p05 (5th percentile) of each of the
    384 embedding dims (X0 … X383)

Memory strategy
---------------
Patients can appear in multiple parquet files, so a per-file groupby followed
by concat produces one row per (patient × file), and joining these on
(year, album_id) causes a cartesian-product explosion.

Correct approach (one global groupby per batch):
  For each (cell_type, batch-of-8-dims):
    1. Read each file, FILTER to cell type only — keep raw cell-level rows.
       Do NOT groupby per file.
    2. Concat all files' raw rows.
    3. ONE global groupby([year, album_id]) → true mean/p95/p05.
    4. Write tiny result (~n_patients rows) to a batch temp parquet.
  After all batches for a cell type: pandas-merge batch temp files,
  write cell-type temp parquet, delete batch files.
  After all cell types: pandas-merge cell-type temp parquets → final output.

Peak RAM ≈ all cells of one cell type × 8 embedding dims (one batch at a time).
  Typical: ~8M cells × 10 cols × 4 bytes ≈ 320 MB — well within limits.

Restart-safe: completed batch and cell-type temp files are skipped.

Output
------
data/image_features_celltype.parquet
    year, album_id,
    X0_SEGMENTED_NEUTROPHIL_mean, X0_SEGMENTED_NEUTROPHIL_p95,
    X0_SEGMENTED_NEUTROPHIL_p05, …
    (2 + 384 × 3 × 12 = 13,826 columns; one row per patient)

Usage (from project root):
    python scripts/remote/003_celltype_build_celltype_features.py
"""

import os, time, gc, ctypes, psutil
import polars as pl
import pandas as pd

_libc = ctypes.CDLL('libc.so.6')
def _trim(): _libc.malloc_trim(0)
def mem():
    m = psutil.virtual_memory()
    return f'avail={m.available//1024//1024}MB'

_here  = os.path.dirname(os.path.abspath(__file__))
BASE   = os.path.dirname(os.path.dirname(_here))
BASE   = os.path.join(BASE, 'model_training')
DATA   = os.path.join(BASE, 'data')
RAW    = os.path.join(DATA, 'parquet')
OUT    = os.path.join(DATA, 'image_features_celltype.parquet')
TMPDIR = os.path.join(DATA, '_ct_tmp')
os.makedirs(TMPDIR, exist_ok=True)

EMBED_COLS    = [f'X{i}' for i in range(384)]
EXCLUDE_TYPES = {'BLAST'}
BATCH_SIZE    = 8    # embedding dims per batch step

files = sorted(os.path.join(RAW, f) for f in os.listdir(RAW) if f.endswith('.parquet'))
print(f'Raw parquet files : {len(files)}')
print(f'Embedding columns : {len(EMBED_COLS)}')
n_batches = -(-len(EMBED_COLS) // BATCH_SIZE)
print(f'Embedding batches : {n_batches}  (size {BATCH_SIZE})')
print(f'Start: {mem()}')
t0 = time.time()

def batch_tmp(ct, b):
    return os.path.join(TMPDIR, f'{ct}_b{b:03d}.parquet')

def ct_tmp(ct):
    return os.path.join(TMPDIR, f'CT_{ct}.parquet')

# ── Step 1: Discover cell types ───────────────────────────────────────────────
print('\nDiscovering cell types …')
sample = pl.read_parquet(files[0], columns=['celltype'])
all_ct = sorted(sample['celltype'].unique().to_list())
cell_types = [ct for ct in all_ct if ct not in EXCLUDE_TYPES]
del sample; gc.collect(); _trim()
print(f'Cell types ({len(cell_types)}): {cell_types}')

# ── Step 2: Patient skeleton ──────────────────────────────────────────────────
print('\nBuilding patient skeleton …')
id_frames = []
for f in files:
    id_frames.append(pl.read_parquet(f, columns=['year', 'album_id']))
all_ids = pl.concat(id_frames).unique().sort(['year', 'album_id'])
del id_frames; gc.collect(); _trim()
all_ids_pd = all_ids.to_pandas().astype({'year': str, 'album_id': str})
all_ids_pd['year']     = all_ids_pd['year'].str.strip()
all_ids_pd['album_id'] = all_ids_pd['album_id'].str.strip()
del all_ids; gc.collect(); _trim()
n_patients = len(all_ids_pd)
print(f'Total patients: {n_patients}  {mem()}')

# ── Step 3: Per-cell-type, per-batch → temp parquets ─────────────────────────
for ct_idx, ct in enumerate(cell_types):
    ct_path = ct_tmp(ct)
    if os.path.exists(ct_path):
        print(f'\n[{ct_idx+1}/{len(cell_types)}] {ct} — skipping (CT temp exists)')
        continue

    t_ct = time.time()
    print(f'\n[{ct_idx+1}/{len(cell_types)}] {ct}  {mem()}')

    for b in range(n_batches):
        b_path = batch_tmp(ct, b)
        if os.path.exists(b_path):
            print(f'  Batch {b+1:2d}/{n_batches} — skipping (batch temp exists)')
            continue

        batch_cols = EMBED_COLS[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]

        # KEY FIX: collect raw cell-level rows from ALL files, then ONE groupby.
        # This avoids the cartesian-product explosion from joining per-file aggregates.
        raw_parts = []
        for f in files:
            fdf = (
                pl.read_parquet(f, columns=['year', 'album_id', 'celltype'] + batch_cols)
                .filter(pl.col('celltype') == ct)
                .drop('celltype')
            )
            if fdf.shape[0] > 0:
                raw_parts.append(fdf)
            del fdf

        gc.collect(); _trim()

        if not raw_parts:
            # No cells of this type at all — write empty marker
            pl.DataFrame({'year': pl.Series([], dtype=pl.Utf8),
                          'album_id': pl.Series([], dtype=pl.Utf8)}).write_parquet(b_path)
            print(f'  Batch {b+1:2d}/{n_batches}: no cells of type {ct}  {mem()}')
            del raw_parts
            gc.collect(); _trim()
            continue

        # Concat all raw cells, then ONE global groupby → correct quantiles, no duplicates
        all_cells = pl.concat(raw_parts)
        del raw_parts; gc.collect(); _trim()

        aggs = []
        for x in batch_cols:
            aggs.append(pl.col(x).mean().cast(pl.Float32).alias(f'{x}_mean'))
            aggs.append(pl.col(x).quantile(0.95, interpolation='linear')
                                  .cast(pl.Float32).alias(f'{x}_p95'))
            aggs.append(pl.col(x).quantile(0.05, interpolation='linear')
                                  .cast(pl.Float32).alias(f'{x}_p05'))

        result = all_cells.group_by(['year', 'album_id']).agg(aggs)
        del all_cells; gc.collect(); _trim()

        result.write_parquet(b_path, compression='snappy')
        n_pats = result.shape[0]
        del result; gc.collect(); _trim()

        print(f'  Batch {b+1:2d}/{n_batches}  patients={n_pats}  {mem()}', flush=True)

    # ── Merge batch temp files for this cell type (pandas, column concat) ──────
    print(f'  Merging {n_batches} batch files for {ct} …  {mem()}')
    ct_pd = all_ids_pd.copy()

    for b in range(n_batches):
        b_path = batch_tmp(ct, b)
        b_pd = pd.read_parquet(b_path)
        b_pd['year']     = b_pd['year'].astype(str).str.strip()
        b_pd['album_id'] = b_pd['album_id'].astype(str).str.strip()

        if b_pd.shape[0] == 0:
            del b_pd
            continue

        # Rename: X0_mean → X0_{CT}_mean
        batch_cols = EMBED_COLS[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
        rename = {}
        for x in batch_cols:
            rename[f'{x}_mean'] = f'{x}_{ct}_mean'
            rename[f'{x}_p95']  = f'{x}_{ct}_p95'
            rename[f'{x}_p05']  = f'{x}_{ct}_p05'
        b_pd = b_pd.rename(columns=rename)

        ct_pd = ct_pd.merge(b_pd, on=['year', 'album_id'], how='left')
        del b_pd; gc.collect(); _trim()

    ct_pd.to_parquet(ct_path, engine='pyarrow', compression='snappy', index=False)
    print(f'  → CT temp saved  cols={ct_pd.shape[1]}  {mem()}')
    del ct_pd; gc.collect(); _trim()

    # Remove batch temps for this cell type
    for b in range(n_batches):
        p = batch_tmp(ct, b)
        if os.path.exists(p):
            os.remove(p)
    gc.collect(); _trim()

    print(f'  Done {ct} ({time.time()-t_ct:.0f}s)  {mem()}')

# ── Step 4: Merge CT temp parquets → final output ────────────────────────────
print(f'\nStep 4: Merging {len(cell_types)} CT parquets …  {mem()}')
result_pd = all_ids_pd.copy()

for ct_idx, ct in enumerate(cell_types):
    ct_path = ct_tmp(ct)
    ct_pd = pd.read_parquet(ct_path)
    ct_pd['year']     = ct_pd['year'].astype(str).str.strip()
    ct_pd['album_id'] = ct_pd['album_id'].astype(str).str.strip()

    feature_cols = [c for c in ct_pd.columns if c not in ('year', 'album_id')]
    if not feature_cols:
        print(f'  [{ct_idx+1}/{len(cell_types)}] {ct}: no features, skipping')
        del ct_pd
        continue

    result_pd = result_pd.merge(ct_pd, on=['year', 'album_id'], how='left')
    del ct_pd; gc.collect(); _trim()
    print(f'  [{ct_idx+1}/{len(cell_types)}] {ct} joined  cols={result_pd.shape[1]}  {mem()}')

# ── Step 5: Save ──────────────────────────────────────────────────────────────
print(f'\nStep 5: Writing {OUT} …  {mem()}')
result_pd.to_parquet(OUT, engine='pyarrow', compression='snappy', index=False)
size_mb = os.path.getsize(OUT) / 1024**2
print(f'  Saved: {result_pd.shape[0]:,} rows × {result_pd.shape[1]:,} cols  ({size_mb:.1f} MB)')

# ── Step 6: Clean up ──────────────────────────────────────────────────────────
print('\nCleaning up CT temp files …')
for ct in cell_types:
    p = ct_tmp(ct)
    if os.path.exists(p):
        os.remove(p)
try:
    os.rmdir(TMPDIR)
except OSError:
    pass

print(f'\nTotal time: {time.time()-t0:.0f}s')

# ── Sanity check ──────────────────────────────────────────────────────────────
print('\n── Sanity check ────────────────────────────────────────────')
expected_cols = 2 + 384 * 3 * len(cell_types)
print(f'Expected columns: 2 + 384×3×{len(cell_types)} = {expected_cols}')
print(f'Actual   columns: {result_pd.shape[1]}')
print('\nNaN rate (% patients without this cell type):')
for ct in cell_types:
    col = f'X0_{ct}_mean'
    if col in result_pd.columns:
        n_nan = result_pd[col].isna().sum()
        print(f'  {ct:30s}: {100*n_nan/result_pd.shape[0]:.1f}%')
