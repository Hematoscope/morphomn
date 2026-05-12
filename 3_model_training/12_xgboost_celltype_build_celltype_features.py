# ---------------------------------------------------------------------------
# 12. Build per-cell-type embedding features (mean/p95/p05) for each patient.
#
# Inputs:  data/parquet/*.parquet (per-cell embeddings X0..X383 + celltype)
# Outputs: data/image_features_celltype.parquet
#          (2 ID cols + 384 dims x 3 aggs x 12 cell types = 13,826 cols)
# ---------------------------------------------------------------------------

import os, time, gc, ctypes, psutil
import polars as pl

_libc = ctypes.CDLL('libc.so.6')
def _trim(): _libc.malloc_trim(0)
def mem():
    m = psutil.virtual_memory()
    return f'avail={m.available//1024//1024}MB'

_here  = os.path.dirname(os.path.abspath(__file__))
BASE   = os.path.dirname(os.path.dirname(_here))
BASE    = os.path.join(BASE, 'model_training')
DATA   = os.path.join(BASE, 'data')
RAW    = os.path.join(DATA, 'parquet')
OUT    = os.path.join(DATA, 'image_features_celltype.parquet')

EMBED_COLS    = [f'X{i}' for i in range(384)]
EXCLUDE_TYPES = {'BLAST'}
BATCH_SIZE    = 32   # embedding dims processed per inner loop pass

files = sorted(os.path.join(RAW, f) for f in os.listdir(RAW))
print(f'Raw parquet files : {len(files)}')
print(f'Embedding columns : {len(EMBED_COLS)}')

n_batches = -(-len(EMBED_COLS) // BATCH_SIZE)   # ceiling division
print(f'Embedding batches : {n_batches}  (size {BATCH_SIZE})')
print(f'Start: {mem()}')

t0 = time.time()

# ── Step 1: Discover cell types from first file ───────────────────────────────
print('\nDiscovering cell types …')
sample = pl.read_parquet(files[0], columns=['celltype'])
all_ct = sorted(sample['celltype'].unique().to_list())
cell_types = [ct for ct in all_ct if ct not in EXCLUDE_TYPES]
print(f'Cell types ({len(cell_types)}): {cell_types}')

# ── Step 2: Build result skeleton (unique patients) ───────────────────────────
print('\nBuilding patient skeleton …')
id_frames = []
for f in files:
    id_frames.append(pl.read_parquet(f, columns=['year', 'album_id']))
all_ids = pl.concat(id_frames).unique().sort(['year', 'album_id'])
del id_frames; gc.collect(); _trim()
print(f'Total patients: {all_ids.shape[0]}  {mem()}')

result = all_ids   # grows as we join cell-type blocks

# ── Step 3: Outer loop over cell types, inner loop over 32-dim batches ────────
for ct_idx, ct in enumerate(cell_types):
    t_ct = time.time()
    print(f'\n[{ct_idx+1}/{len(cell_types)}] Cell type: {ct}')

    # Will accumulate all batch aggregates for this cell type
    ct_df = None   # keyed by [year, album_id]

    for b in range(n_batches):
        batch_cols = EMBED_COLS[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]

        # Build aggregation expressions for this 32-dim batch
        aggs = []
        for x in batch_cols:
            aggs.append(pl.col(x).mean().cast(pl.Float32).alias(f'{x}_mean'))
            aggs.append(
                pl.col(x).quantile(0.95, interpolation='linear')
                          .cast(pl.Float32).alias(f'{x}_p95')
            )
            aggs.append(
                pl.col(x).quantile(0.05, interpolation='linear')
                          .cast(pl.Float32).alias(f'{x}_p05')
            )

        # File-by-file aggregation
        batch_result = None
        for f in files:
            fdf = (
                pl.read_parquet(f, columns=['year', 'album_id', 'celltype'] + batch_cols)
                .filter(pl.col('celltype') == ct)
                .drop('celltype')
                .group_by(['year', 'album_id'])
                .agg(aggs)
            )
            if fdf.shape[0] == 0:
                del fdf
                continue
            batch_result = fdf if batch_result is None else pl.concat([batch_result, fdf])
            del fdf

        gc.collect(); _trim()

        if batch_result is None:
            # No cells of this type found — ct_df stays None or we skip
            print(f'  Batch {b+1:2d}/{n_batches}: no cells of type {ct} found')
            continue

        # Merge batch into ct_df
        if ct_df is None:
            ct_df = batch_result
        else:
            ct_df = ct_df.join(batch_result, on=['year', 'album_id'], how='inner')
            del batch_result
            gc.collect(); _trim()

        print(f'  Batch {b+1:2d}/{n_batches}  ct_df shape: {ct_df.shape}  {mem()}')

    # Rename columns: X0_mean → X0_CT_mean, etc.
    if ct_df is not None:
        rename_map = {}
        for x in EMBED_COLS:
            rename_map[f'{x}_mean'] = f'{x}_{ct}_mean'
            rename_map[f'{x}_p95']  = f'{x}_{ct}_p95'
            rename_map[f'{x}_p05']  = f'{x}_{ct}_p05'
        ct_df = ct_df.rename(rename_map)
        result = result.join(ct_df, on=['year', 'album_id'], how='left')
        del ct_df
        gc.collect(); _trim()

    print(f'  Done {ct} ({time.time()-t_ct:.0f}s)  result cols: {result.shape[1]}  {mem()}')

# ── Step 4: Save ──────────────────────────────────────────────────────────────
print(f'\nStep 4: Writing {OUT} …')
result.write_parquet(OUT, compression='snappy')
size_mb = os.path.getsize(OUT) / 1024**2
print(f'  Saved: {result.shape[0]:,} rows × {result.shape[1]:,} cols  ({size_mb:.1f} MB)')
print(f'\nTotal time: {time.time()-t0:.0f}s')

# ── Sanity check ──────────────────────────────────────────────────────────────
print('\n── Sanity check ────────────────────────────────────────────')
expected_cols = 2 + 384 * 3 * len(cell_types)
print(f'Expected columns: 2 + 384×3×{len(cell_types)} = {expected_cols}')
print(f'Actual   columns: {result.shape[1]}')
print('\nNaN rate (% patients without this cell type):')
for ct in cell_types:
    col   = f'X0_{ct}_mean'
    if col in result.columns:
        n_nan = result[col].is_null().sum()
        print(f'  {ct:30s}: {100*n_nan/result.shape[0]:.1f}%')
