# ---------------------------------------------------------------------------
# 00b. Preprocessing: build clinical CSVs, parquet index, and aggregated
#      image-feature parquet (per-patient mean/max embeddings + cell-type
#      fractions, excluding BLAST).
#
# Inputs:  raw train/val/test CSVs + per-source cell-level parquet files
# Outputs: cleaned train/val/test clinical CSVs,
#          patient_parquet_index.json, image_features.parquet
# ---------------------------------------------------------------------------

# Library
source("~/mounts/research/src/Rfunctions/library.R")
library(jsonlite)


##### Create clinical tables #####


# Read sets
trainset <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv")
valset <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv")
testset <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv")

all_sets = trainset %>%
  distinct(year, album_id) %>%
  bind_rows(valset %>%
              distinct(year, album_id)) %>%
  bind_rows(testset %>%
              distinct(year, album_id))

listfiles1 = list.files("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet", full.names = TRUE)
dir.create("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet_final")

for (i in listfiles1) {
  
  print(i)

  df = arrow::read_parquet(i) %>%
    mutate(year = ifelse(str_detect(year, "Cella"), "Cella", year)) %>%
    dplyr::inner_join(all_sets) %>%
    dplyr::select(-c(imagepath))
  
  if (i == "Desktop/Preleukemia/data/parquet/preleukemia_pb_Croatia_1.parquet") {
    df = df %>%
      mutate(album_id = ifelse(nchar(album_id)==9, paste0("0", album_id), album_id))
  }
  
  df = df %>%
    mutate(year = ifelse(str_detect(year, "Cella"), "Cella", year),
           nc_ratio = nuc_area/cyt_area)
  
  arrow::write_parquet(df, gsub("\\/parquet\\/", "\\/parquet_final\\/", i))
  
}


# Clean clinical data
trainset = trainset %>%
  mutate(album_id = as.character(album_id)) %>%
  select("album_id", "year",
         "age", "gender",
         "hb", "hct", "wbc", "plt", "mch", "mchc", "mcv", "rdw",
         "ba", "eo", "lym", "metamyelo", "mo", "myelo", "ne", "band",
         "event")
valset = valset %>%
  mutate(album_id = as.character(album_id)) %>%
  select("album_id", "year",
         "age", "gender",
         "hb", "hct", "wbc", "plt", "mch", "mchc", "mcv", "rdw",
         "ba", "eo", "lym", "metamyelo", "mo", "myelo", "ne", "band",
         "event")
testset = testset %>%
  mutate(album_id = as.character(album_id)) %>%
  select("album_id", "year",
         "age", "gender",
         "hb", "hct", "wbc", "plt", "mch", "mchc", "mcv", "rdw",
         "ba", "eo", "lym", "metamyelo", "mo", "myelo", "ne", "band",
         "event")


# Save also sets into xlsx
write_csv(trainset, "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/training_set_clinical.csv")
write_csv(valset, "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/validation_set_clinical.csv")
write_csv(testset, "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/test_set_clinical.csv")



##### Create json files #####


# ── Paths ─────────────────────────────────────────────────────────────────────
setwd("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training")

project_root <- getwd()
parquet_dir  <- file.path(project_root, "data", "parquet")
out_path     <- file.path(project_root, "data", "patient_parquet_index.json")

# ── Scan parquet files ────────────────────────────────────────────────────────
parquet_files <- list.files(parquet_dir, pattern = "\\.parquet$", full.names = TRUE)
cat(sprintf("Found %d parquet files in %s\n", length(parquet_files), parquet_dir))

if (length(parquet_files) == 0) {
  stop("No parquet files found. Make sure you are running from the project root.")
}

# ── Build index ───────────────────────────────────────────────────────────────
index <- list()

for (fpath in parquet_files) {
  # Relative path for the stored value (always data/parquet/<file>)
  rel_path <- paste0("data/parquet/", basename(fpath))
  
  # Read only year and album_id columns — fast even for large files
  patients <- read_parquet(fpath, col_select = c("year", "album_id")) |>
    distinct(year, album_id)
  
  # Build keys and add to index
  keys <- paste(patients$year, patients$album_id, sep = "|")
  new_entries <- setNames(rep(list(rel_path), length(keys)), keys)
  index <- c(index, new_entries)
  
  cat(sprintf("  %-55s  %d patients\n", basename(fpath), nrow(patients)))
}

cat(sprintf("\nTotal unique patients indexed: %d\n", length(index)))

# ── Write JSON ────────────────────────────────────────────────────────────────
write(
  toJSON(index, auto_unbox = TRUE, pretty = FALSE),
  file = out_path
)

cat(sprintf("Written: %s  (%.1f KB)\n", out_path, file.size(out_path) / 1024))



##### Create image_features_noblast.parquet #####


# ── Constants ─────────────────────────────────────────────────────────────────
BLAST_TYPES <- c("BLAST")

NOBLAST_TYPES <- c(
  "BAND_NEUTROPHIL", "BASOPHIL", "EOSINOPHIL", "ERYTHROBLAST",
  "GIANT_PLATELET", "LYMPHOCYTE", "METAMYELOCYTE", "MONOCYTE",
  "MYELOCYTE", "PLATELET_AGGREGATION", "SEGMENTED_NEUTROPHIL"
)

EMBED_COLS <- paste0("X", 0:383)

# ── Paths ─────────────────────────────────────────────────────────────────────
parquet_dir <- file.path("data", "parquet")
out_path    <- file.path("data", "image_features.parquet")

parquet_files <- list.files(parquet_dir, pattern = "\\.parquet$", full.names = TRUE)
cat(sprintf("Found %d parquet files\n", length(parquet_files)))

# ── Process each file ─────────────────────────────────────────────────────────
results <- vector("list", length(parquet_files))

for (i in seq_along(parquet_files)) {
  fpath <- parquet_files[i]
  cat(sprintf("[%d/%d] %s\n", i, length(parquet_files), basename(fpath)))
  
  df <- read_parquet(fpath) |>
    filter(!celltype %in% BLAST_TYPES)
  
  # Mean and max of embeddings per patient
  emb_agg <- df |>
    group_by(year, album_id) |>
    summarise(
      n_cells_noblast = n(),
      across(all_of(EMBED_COLS), list(mean = mean, max = max),
             .names = "{.col}_{.fn}"),
      .groups = "drop"
    )
  
  # Cell-type fractions per patient
  frac_agg <- df |>
    group_by(year, album_id) |>
    summarise(
      across(all_of(character(0)), ~ NULL),   # dummy to set groups
      total = n(),
      .groups = "drop"
    )
  
  # Compute each fraction as count / sum(11 tracked types)
  # Filter to NOBLAST_TYPES only so denominator = sum of 11 types (fracs sum to 1)
  # PLASMA_CELL is excluded from fraction denominator but NOT from embeddings/n_cells
  frac_wide <- df |>
    filter(celltype %in% NOBLAST_TYPES) |>
    mutate(celltype = paste0("frac_", tolower(celltype))) |>
    group_by(year, album_id, celltype) |>
    summarise(n = n(), .groups = "drop") |>
    group_by(year, album_id) |>
    mutate(frac = n / sum(n)) |>
    ungroup() |>
    select(year, album_id, celltype, frac) |>
    tidyr::pivot_wider(
      names_from  = celltype,
      values_from = frac,
      values_fill = 0
    )
  
  results[[i]] <- left_join(emb_agg, frac_wide, by = c("year", "album_id"))
}

# ── Combine and write ─────────────────────────────────────────────────────────
cat("\nCombining results...\n")
out <- bind_rows(results)
cat(sprintf("Total patients: %d | Columns: %d\n", nrow(out), ncol(out)))

write_parquet(out, out_path)
cat(sprintf("Written: %s  (%.1f MB)\n", out_path, file.size(out_path) / 1024^2))
