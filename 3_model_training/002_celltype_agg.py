"""
002_celltype_agg.py
===================
Single-pass parquet streaming that produces TWO outputs:

1. data/celltype_agg.parquet
   Per-patient × per-celltype mean embeddings (384 dims each) + counts.
   Used as extra features in XGBoost.

2. data/reservoir_{train,val,test}.npz
   Reservoir-sampled cells (MAX_CELLS per patient) WITH cell-type IDs.
   Used by ABMIL and TransformerMIL so they don't need
   to re-read the 43 parquet files.

Each .npz contains:
    keys   – (N,) object  patient keys "year|album_id"
    cells  – (N, MAX_CELLS, 384) float16
    types  – (N, MAX_CELLS) uint8   (11 = PAD / unknown)
"""

import os, gc, json, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from collections import defaultdict

BASE    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE    = os.path.join(BASE, 'model_training')
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

PARQUET_INDEX = os.path.join(DATA, 'patient_parquet_index.json')
PARQUET_DIR   = os.path.join(DATA, 'parquet')

MAX_CELLS     = 32
CELL_DIM      = 384
SEED          = 42
X_COLS        = [f'X{i}' for i in range(CELL_DIM)]
READ_COLS     = ['year', 'album_id', 'celltype'] + X_COLS

CELL_TYPES = [
    'BAND_NEUTROPHIL', 'BASOPHIL', 'EOSINOPHIL', 'ERYTHROBLAST',
    'GIANT_PLATELET', 'LYMPHOCYTE', 'METAMYELOCYTE', 'MONOCYTE',
    'MYELOCYTE', 'PLATELET_AGGREGATION', 'SEGMENTED_NEUTROPHIL',
]
N_TYPES      = len(CELL_TYPES)   # 11
PAD_TYPE     = N_TYPES           # 11  (padding / unknown)
TYPE_ID      = {ct: i for i, ct in enumerate(CELL_TYPES)}
EXCLUDE_TYPES = {'BLAST'}

np.random.seed(SEED)
print("=" * 60)
print("01c: Cell-type aggregation + reservoir sampling")
print(f"MAX_CELLS={MAX_CELLS} | {N_TYPES} cell types (excluding BLAST)")
print("=" * 60)

# ── Load split membership ────────────────────────────────────────────────────
def load_clinical(fname):
    path = os.path.join(DATA, fname)
    df = pd.read_csv(path, dtype={'year': str, 'album_id': str})
    df['year']     = df['year'].str.strip()
    df['album_id'] = df['album_id'].astype(str).str.strip()
    return df

train_df = load_clinical('training_set_clinical.csv')
val_df   = load_clinical('validation_set_clinical.csv')
test_df  = load_clinical('test_set_clinical.csv')

key_split = {}
for df, sp in [(train_df,'train'), (val_df,'val'), (test_df,'test')]:
    for _, row in df.iterrows():
        key_split[f"{row['year']}|{row['album_id']}"] = sp
all_keys = set(key_split.keys())
print(f"Patients: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

# ── Parquet index ────────────────────────────────────────────────────────────
with open(PARQUET_INDEX) as f:
    pindex = json.load(f)

file_to_keys = defaultdict(set)
missing = 0
for k in all_keys:
    if k in pindex:
        fpath = os.path.join(BASE, pindex[k])
        file_to_keys[fpath].add(k)
    else:
        missing += 1
print(f"  {len(file_to_keys)} parquet files | {missing} patients not indexed")

# ── Data structures ──────────────────────────────────────────────────────────
# Reservoir: key → {'cells': float16(n,384), 'types': uint8(n,), 'seen': int}
reservoir = {}

# Per-type aggregation: key → type_id → [sum_float32(384), count_int]
# We'll use a flat numpy array per patient for efficiency:
#   agg_cells[key] = float32(N_TYPES, 384)  running sum
#   agg_counts[key] = int32(N_TYPES,)        running count
agg_sum    = {}   # key → float32(N_TYPES, 384)
agg_count  = {}   # key → int32(N_TYPES,)

# ── Single-pass streaming ────────────────────────────────────────────────────
n_files = len(file_to_keys)
t0 = time.time()

for fi, (fpath, fkeys) in enumerate(file_to_keys.items()):
    if not os.path.exists(fpath):
        continue
    pf = pq.ParquetFile(fpath)

    for batch in pf.iter_batches(batch_size=50_000, columns=READ_COLS):
        bdf = batch.to_pandas()
        bdf = bdf[~bdf['celltype'].isin(EXCLUDE_TYPES)]
        if bdf.empty:
            continue

        for (yr, aid), grp in bdf.groupby(['year', 'album_id'], sort=False):
            k = f"{yr}|{aid}"
            if k not in fkeys:
                continue

            x   = grp[X_COLS].values.astype(np.float32)  # (m, 384)
            raw_types = grp['celltype'].values            # (m,) str
            tids = np.array([TYPE_ID.get(ct, PAD_TYPE) for ct in raw_types], dtype=np.uint8)
            m   = len(x)

            # ── Reservoir update (Algorithm R) ──────────────────────────────
            if k not in reservoir:
                if m >= MAX_CELLS:
                    idx = np.random.choice(m, MAX_CELLS, replace=False)
                    r_c = x[idx].astype(np.float16)
                    r_t = tids[idx]
                else:
                    r_c = x.astype(np.float16)
                    r_t = tids.copy()
                reservoir[k] = {'cells': r_c, 'types': r_t, 'seen': m}
            else:
                rdict = reservoir[k]
                r_c   = rdict['cells'].astype(np.float32)
                r_t   = rdict['types'].copy()
                seen  = rdict['seen']
                curr  = len(r_c)

                if curr < MAX_CELLS:
                    need = MAX_CELLS - curr
                    take = min(need, m)
                    r_c  = np.vstack([r_c, x[:take]])
                    r_t  = np.concatenate([r_t, tids[:take]])
                    start = take
                else:
                    start = 0

                for i in range(start, m):
                    j = np.random.randint(0, seen + 1)
                    if j < MAX_CELLS:
                        r_c[j] = x[i]
                        r_t[j] = tids[i]
                    seen += 1

                reservoir[k] = {'cells': r_c.astype(np.float16), 'types': r_t,
                                 'seen': rdict['seen'] + m}

            # ── Per-type aggregation ─────────────────────────────────────────
            if k not in agg_sum:
                agg_sum[k]   = np.zeros((N_TYPES, CELL_DIM), dtype=np.float32)
                agg_count[k] = np.zeros(N_TYPES, dtype=np.int32)

            for tid in range(N_TYPES):
                mask = (tids == tid)
                if mask.any():
                    agg_sum[k][tid]   += x[mask].sum(axis=0)
                    agg_count[k][tid] += mask.sum()

        del bdf
        gc.collect()

    if (fi + 1) % 10 == 0 or (fi + 1) == n_files:
        print(f"  [{fi+1}/{n_files}] {len(reservoir)} patients | "
              f"{time.time()-t0:.0f}s")

print(f"\nStreaming done in {time.time()-t0:.1f}s")
print(f"Reservoir: {len(reservoir)} patients")

# ── Pad reservoirs to exactly MAX_CELLS ─────────────────────────────────────
print("\nPadding reservoirs to MAX_CELLS...")
for k, rdict in reservoir.items():
    c = rdict['cells']    # float16 (n, 384), n ≤ MAX_CELLS
    t = rdict['types']    # uint8 (n,)
    n = len(c)
    if n < MAX_CELLS:
        need   = MAX_CELLS - n
        rep    = np.random.choice(n, need, replace=True)
        c = np.vstack([c, c[rep]])
        t = np.concatenate([t, t[rep]])
    reservoir[k] = {'cells': c[:MAX_CELLS].astype(np.float16),
                    'types': t[:MAX_CELLS].astype(np.uint8)}

# ── Build per-split arrays and save .npz ────────────────────────────────────
print("Building split arrays...")
for sp, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
    keys_list = [f"{r['year']}|{r['album_id']}" for _, r in df.iterrows()]
    N = len(keys_list)
    cells_arr = np.zeros((N, MAX_CELLS, CELL_DIM), dtype=np.float16)
    types_arr = np.full((N, MAX_CELLS), PAD_TYPE, dtype=np.uint8)

    found = 0
    for i, k in enumerate(keys_list):
        if k in reservoir:
            cells_arr[i] = reservoir[k]['cells']
            types_arr[i] = reservoir[k]['types']
            found += 1

    out_path = os.path.join(DATA, f'reservoir_{sp}.npz')
    np.savez_compressed(out_path,
                        keys   = np.array(keys_list),
                        cells  = cells_arr,
                        types  = types_arr)
    mb = (cells_arr.nbytes + types_arr.nbytes) / 1e6
    print(f"  {sp}: {N} patients ({found} with images) | {mb:.0f} MB → {out_path}")
    del cells_arr, types_arr
    gc.collect()

del reservoir
gc.collect()

# ── Build celltype_agg.parquet ─────────────────────────────────────
print("\nBuilding per-type aggregate features...")
rows = []
all_patient_keys = list(agg_sum.keys())

for k in all_patient_keys:
    yr, aid = k.split('|', 1)
    row = {'year': yr, 'album_id': aid}
    s = agg_sum[k]        # (N_TYPES, 384)
    c = agg_count[k]      # (N_TYPES,)
    for ti, ct in enumerate(CELL_TYPES):
        row[f'{ct}_count'] = int(c[ti])
        if c[ti] > 0:
            mean_emb = s[ti] / c[ti]
        else:
            mean_emb = np.zeros(CELL_DIM, dtype=np.float32)
        for di in range(CELL_DIM):
            row[f'{ct}_X{di}'] = float(mean_emb[di])
    rows.append(row)

del agg_sum, agg_count
gc.collect()

agg_df = pd.DataFrame(rows)
out_agg = os.path.join(DATA, 'celltype_agg.parquet')
agg_df.to_parquet(out_agg, index=False)
print(f"  Saved: {out_agg} ({len(agg_df)} patients, {len(agg_df.columns)} cols)")

print("\n01c DONE — outputs:")
print(f"  data/reservoir_train.npz / val.npz / test.npz")
print(f"  data/celltype_agg.parquet")
