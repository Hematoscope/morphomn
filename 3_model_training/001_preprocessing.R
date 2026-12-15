# =============================================================================
# 001_preprocessing.R
# Preprocessing pipeline for the Morpho-MN study.
#
# Steps performed:
#   1. Load raw clinical tables (train / val / test) and parquet cell-feature
#      files from the data lake.
#   2. Rename columns, derive morphological flags (macropolycyte, vacuoli,
#      segmentation, granulation), join cohort membership, and strip background.
#   3. Write per-cohort parquet files to data/parquet/.
#   4. Save slim clinical CSVs (training/validation/test_set_clinical.csv).
#   5. Build data/patient_parquet_index.json — a key→relative-path lookup used
#      by downstream Python scripts to locate each patient's parquet file.
#   6. Produce data/image_features.parquet — per-patient mean/max embeddings
#      and cell-type fraction features (11 non-blast, non-background types).
#
# Run from the project root:
#   Rscript 001_preprocessing.R
# =============================================================================

# ── Libraries ─────────────────────────────────────────────────────────────────
source("~/mounts/research/src/Rfunctions/library.R")
library(jsonlite)


##### Create clinical tables #####


# Celltypes
celltypes = data.frame(celltype = 1:14,
                       celltypes = c("BAND_NEUTROPHIL",
                                     "BASOPHIL",
                                     "BLAST",
                                     "EOSINOPHIL",
                                     "ERYTHROBLAST",
                                     "GIANT_PLATELET",
                                     "LYMPHOCYTE",
                                     "METAMYELOCYTE",
                                     "MONOCYTE",
                                     "MYELOCYTE",
                                     "PLASMA_CELL",
                                     "PLATELET_AGGREGATION",
                                     "SEGMENTED_NEUTROPHIL",
                                     "BACKGROUND"))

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

listfiles1 = list.files("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet_6_11", full.names = TRUE, pattern = "parquet")


for (i in listfiles1) {
  
  print(i)
  
  # i = listfiles1[5]
  df = arrow::read_parquet(i)
  
  # Process
  df = df %>%
    dplyr::select(year = mgg_database, album_id, image_name, everything())
  
  # Process
  df = df %>%
    dplyr::select(year, album_id,
                  celltype = class_label,
                  imagepath=image_name,
                  macropolycyte,
                  segmentation = neut_segmentation,
                  granulation = neut_granulation,
                  vacuoli = vacuolated,
                  ends_with("_area"),
                  ends_with("_um2"),
                  ends_with("_compactness"),
                  ends_with("_eccentricity"),
                  ends_with("_solidity"),
                  starts_with("X", ignore.case = FALSE)) %>% 
    rename_with(~gsub("entire_", "cell_", .x)) %>% 
    rename_with(~gsub("nucleus_", "nuc_", .x)) %>% 
    rename_with(~gsub("cytoplasm_", "cyt_", .x)) %>%
    mutate(macropolycyte = ifelse(macropolycyte > 0.8, 1, 0),
           segmentation = ifelse(segmentation==0, "Normal",
                                 ifelse(segmentation==1, "Hyposegmented",
                                        ifelse(segmentation==2, "Hypersegmented", segmentation))),
           granulation = ifelse(granulation==0, "Normal",
                                ifelse(granulation==1, "Hyposegmented",
                                       ifelse(granulation==2, "Hypersegmented", granulation))),
           vacuoli = ifelse(vacuoli > 0.8, 1, 0)
    )
  
  ## Rename
  df = df %>%
    dplyr::left_join(celltypes) %>%
    dplyr::select(-celltype) %>%
    dplyr::rename(celltype = celltypes)
  df = df %>%
    dplyr::select(year, album_id, imagepath, celltype,
                  macropolycyte, vacuoli, segmentation, granulation,
                  everything())
  
  # Remove background
  df = df %>%
    dplyr::filter(!celltype == "BACKGROUND")
  
  # Rename
  if (str_detect(i, "croatia")) {
    df = df %>%
      mutate(album_id = ifelse(nchar(album_id)==9, paste0("0", album_id), album_id))
  }
  
  # Add set
  df = df %>%
    mutate(year1 = year,
           year = ifelse(str_detect(year, "Cella"), "Cella", year),
           year = ifelse(str_detect(year, "Thailand"), "Thailand", year),
           album_id = as.character(album_id)) %>%
    dplyr::inner_join(all_sets) %>%
    dplyr::select(-c(imagepath))
  
  df = df %>%
    mutate(nc_ratio = nuc_area/cyt_area)

  arrow::write_parquet(df, paste0("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/parquet/", basename(i)))
  
}



# Clean clinical data
trainset = trainset %>%
  mutate(album_id = as.character(album_id)) %>%
  select("album_id", "year",
         "age", "gender",
         "hb", "hct", "wbc", "plt", "mch", "mchc", "mcv", "rdw",
         "ba", "eo", "lym", "metamyelo", "mo", "myelo", "ne", "band",
         "event", "time_to_event")
valset = valset %>%
  mutate(album_id = as.character(album_id)) %>%
  select("album_id", "year",
         "age", "gender",
         "hb", "hct", "wbc", "plt", "mch", "mchc", "mcv", "rdw",
         "ba", "eo", "lym", "metamyelo", "mo", "myelo", "ne", "band",
         "event", "time_to_event")
testset = testset %>%
  mutate(album_id = as.character(album_id)) %>%
  select("album_id", "year",
         "age", "gender",
         "hb", "hct", "wbc", "plt", "mch", "mchc", "mcv", "rdw",
         "ba", "eo", "lym", "metamyelo", "mo", "myelo", "ne", "band",
         "event", "time_to_event")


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

