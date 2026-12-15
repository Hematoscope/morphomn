# ============================================================
# Script 3 — 3_Cell_selection.R
# ============================================================
# Description: Selects representative cell images for morphological review
#   by identifying the top and bottom 50 cells per significant feature,
#   filtered by HUS Cella samples. Features correspond to the top-25 SHAP
#   morphological features from the XGBoost-Cox model.
#
# Inputs:
#   - top_25_shap.csv                          : top-25 SHAP features
#   - whole_train_val_test.csv                 : split-level data
#   - xgb_cox_celltype_test_predictions.csv    : test-set predictions
#   - xgb_cox_celltype_validation_predictions.csv : validation-set predictions
#   - parquet_6_11/*.parquet                   : cell-level image features
#
# Outputs:
#   - Cell_selection/*.xlsx : top/bottom 50 cell lists per feature
#
# Usage:
#   Rscript 10_Cell_selection.R
# ============================================================

source("mounts/research/src/Rfunctions/library.R")
library(dplyr)
library(caret)
library(tidyr)
library(openxlsx)
library(reshape2)
library(patchwork)
library(arrow)

# ── Load data ────────────────────────────────────────────────

top      <- read_csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/top_25_shap.csv")
all      <- read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
test_prob <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv")
val_prob  <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_validation_predictions.csv")

all_prob <- bind_rows(
  test_prob %>% select(year, album_id, true_label, pred),
  val_prob  %>% select(year, album_id, true_label, pred)
)

all <- all %>%
  filter(set %in% c("validation", "test")) %>%
  left_join(all_prob, by = c("year", "album_id")) %>%
  distinct(year, sample_id, .keep_all = TRUE)

# ── Load parquet cell data ────────────────────────────────────

parquet_files <- list.files(
  "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet_6_11",
  pattern = "\\.parquet$", full.names = TRUE, recursive = TRUE
)
ds <- open_dataset(parquet_files, format = "parquet")

cell_type    <- c("SEGMENTED_NEUTROPHIL", "LYMPHOCYTE", "NEUTROPHIL_SEGMENTED", "MONOCYTE", "EOSINOPHIL")
sig_features <- c("X15", "X71", "X29", "X326", "X78", "X87", "X42", "X192", "X295")
other_cols   <- c("celltype", "year", "album_id", "imagepath")

ds <- ds %>%
  rename(year = mgg_database, imagepath = image_name) %>%
  mutate(
    celltype = case_when(
      class_label == 1  ~ "BAND_NEUTROPHIL",
      class_label == 2  ~ "BASOPHIL",
      class_label == 3  ~ "BLAST",
      class_label == 4  ~ "EOSINOPHIL",
      class_label == 5  ~ "ERYTHROBLAST",
      class_label == 6  ~ "GIANT_PLATELET",
      class_label == 7  ~ "LYMPHOCYTE",
      class_label == 8  ~ "METAMYELOCYTE",
      class_label == 9  ~ "MONOCYTE",
      class_label == 10 ~ "MYELOCYTE",
      class_label == 11 ~ "PLASMA_CELL",
      class_label == 12 ~ "PLATELET_AGGREGATION",
      class_label == 13 ~ "SEGMENTED_NEUTROPHIL",
      class_label == 14 ~ "BACKGROUND",
      TRUE ~ NA_character_
    )
  )

df <- ds %>%
  select(all_of(c(sig_features, other_cols, "celltype"))) %>%
  filter(celltype %in% cell_type) %>%
  collect() %>%
  mutate(
    sample_id = paste(album_id, year, sep = "_"),
    year1     = year,
    year      = ifelse(year == "Thailand_2026", "Thailand",
                ifelse(str_detect(year, "Cella"), "Cella", year))
  )

overlap <- inner_join(df %>% distinct(year, album_id), all %>% distinct(year, album_id), by = c("year", "album_id"))
nrow(overlap)

# Filter to HUS Cella samples only
df <- df %>% filter(grepl("^Cella", year))

overlap <- inner_join(df %>% distinct(year, album_id), all %>% distinct(year, album_id), by = c("year", "album_id"))
nrow(overlap)

merged_df <- df %>%
  inner_join(all %>% select(year, album_id, pred, true_label),
             by = c("year", "album_id"), relationship = "many-to-many")

# ── Helper: select top/bottom 50 cells ───────────────────────

select_cells <- function(df, feature_col, top_n = 50) {
  x_cols  <- grep("^X", names(df), value = TRUE)
  df_feat <- df[, c(feature_col, setdiff(names(df), x_cols))]

  top50 <- df_feat[df_feat$true_label == 1 & df_feat$pred == 1, ]
  top50 <- top50[order(-top50[[feature_col]]), ]
  top50 <- top50 %>% slice_min(order_by = .data[[feature_col]], n = top_n, with_ties = FALSE)

  bot50 <- df_feat[df_feat$true_label == 0 & df_feat$pred == 0, ]
  bot50 <- bot50[order(bot50[[feature_col]]), ]
  bot50 <- bot50 %>% slice_max(order_by = .data[[feature_col]], n = top_n, with_ties = FALSE)

  list(top = top50, bot = bot50)
}

out_dir <- "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Cell_selection"

# ── X15: SEGMENTED_NEUTROPHIL (p95, high value = low risk) ───

seg_df    <- merged_df[merged_df$celltype == "SEGMENTED_NEUTROPHIL", ]
x_cols    <- grep("^X", names(seg_df), value = TRUE)
seg_x15   <- seg_df[, c("X15", setdiff(names(seg_df), x_cols))]
x15_cut   <- quantile(seg_x15$X15, 0.95, na.rm = TRUE)
seg_x15   <- seg_x15[seg_x15$X15 >= x15_cut, ]

top50_x15 <- seg_x15[seg_x15$true_label == 1 & seg_x15$pred == 1, ]
top50_x15 <- top50_x15[order(-top50_x15$X15), ] %>% slice_min(order_by = X15, n = 50, with_ties = FALSE)
bot50_x15 <- seg_x15[seg_x15$true_label == 0 & seg_x15$pred == 0, ]
bot50_x15 <- bot50_x15[order(bot50_x15$X15), ] %>% slice_max(order_by = X15, n = 50, with_ties = FALSE)

write_xlsx(top50_x15, file.path(out_dir, "high50_SEGMENTED_NEUTROPHIL_x15_true_label_1.xlsx"))
write_xlsx(bot50_x15, file.path(out_dir, "low50_SEGMENTED_NEUTROPHIL_x15_true_label_0.xlsx"))

# ── X71: SEGMENTED_NEUTROPHIL (p95, high value = low risk) ───

seg_x71 <- seg_df[, c("X71", setdiff(names(seg_df), x_cols))]
x71_cut <- quantile(seg_x71$X71, 0.95, na.rm = TRUE)
seg_x71 <- seg_x71[seg_x71$X71 >= x71_cut, ]

top50_x71 <- seg_x71[seg_x71$true_label == 1 & seg_x71$pred == 1, ]
top50_x71 <- top50_x71[order(-top50_x71$X71), ] %>% slice_min(order_by = X71, n = 50, with_ties = FALSE)
bot50_x71 <- seg_x71[seg_x71$true_label == 0 & seg_x71$pred == 0, ]
bot50_x71 <- bot50_x71[order(bot50_x71$X71), ] %>% slice_max(order_by = X71, n = 50, with_ties = FALSE)

write_xlsx(top50_x71, file.path(out_dir, "high50_SEGMENTED_NEUTROPHIL_x71_true_label_1.xlsx"))
write_xlsx(bot50_x71, file.path(out_dir, "low50_SEGMENTED_NEUTROPHIL_x71_true_label_0.xlsx"))

# ── X29: SEGMENTED_NEUTROPHIL (mean) ─────────────────────────

seg_x29 <- merged_df %>%
  filter(celltype == "SEGMENTED_NEUTROPHIL") %>%
  select(X29, all_of(setdiff(names(.), x_cols)))

top50_x29 <- seg_x29 %>% filter(true_label == 1, pred == 1) %>% arrange(X29)        %>% slice_head(n = 50)
bot50_x29 <- seg_x29 %>% filter(true_label == 0, pred == 0) %>% arrange(desc(X29))  %>% slice_head(n = 50)

write_xlsx(top50_x29, file.path(out_dir, "high50_X29_SEGMENTED_NEUTROPHIL.xlsx"))
write_xlsx(bot50_x29, file.path(out_dir, "low50_X29_SEGMENTED_NEUTROPHIL.xlsx"))

# ── X295: SEGMENTED_NEUTROPHIL (mean) ────────────────────────

seg_x295 <- seg_df[, c("X295", setdiff(names(seg_df), x_cols))]

top50_x295 <- seg_x295[seg_x295$true_label == 1 & seg_x295$pred == 1, ]
top50_x295 <- top50_x295[order(-top50_x295$X295), ] %>% slice_min(order_by = X295, n = 50, with_ties = FALSE)
bot50_x295 <- seg_x295[seg_x295$true_label == 0 & seg_x295$pred == 0, ]
bot50_x295 <- bot50_x295[order(bot50_x295$X295), ] %>% slice_max(order_by = X295, n = 50, with_ties = FALSE)

write_xlsx(top50_x295, file.path(out_dir, "high50_SEGMENTED_NEUTROPHIL_x295_true_label_1.xlsx"))
write_xlsx(bot50_x295, file.path(out_dir, "low50_SEGMENTED_NEUTROPHIL_x295_true_label_0.xlsx"))

# ── X326: LYMPHOCYTE (mean, high value = low risk) ───────────

lym_df  <- merged_df %>% filter(celltype == "LYMPHOCYTE")
lym_x326 <- lym_df %>% select(X326, all_of(setdiff(names(.), x_cols)))

top50_x326 <- lym_x326 %>% filter(true_label == 1, pred == 1) %>% arrange(X326)       %>% slice_head(n = 50)
bot50_x326 <- lym_x326 %>% filter(true_label == 0, pred == 0) %>% arrange(desc(X326)) %>% slice_head(n = 50)

write_xlsx(top50_x326, file.path(out_dir, "high50_X326_LYMPHOCYTE.xlsx"))
write_xlsx(bot50_x326, file.path(out_dir, "low50_X326_LYMPHOCYTE.xlsx"))

# ── X78: LYMPHOCYTE (mean, high value = high risk) ───────────

lym_x78 <- lym_df %>% select(X78, all_of(setdiff(names(.), x_cols)))

top50_x78 <- lym_x78 %>% filter(true_label == 1, pred == 1) %>% arrange(desc(X78)) %>% slice_head(n = 50)
bot50_x78 <- lym_x78 %>% filter(true_label == 0, pred == 0) %>% arrange(X78)        %>% slice_head(n = 50)

write_xlsx(top50_x78, file.path(out_dir, "high50_X78_LYMPHOCYTE.xlsx"))
write_xlsx(bot50_x78, file.path(out_dir, "low50_X78_LYMPHOCYTE.xlsx"))

# ── X42: LYMPHOCYTE (mean, high value = low risk) ────────────

lym_x42 <- lym_df %>% select(X42, all_of(setdiff(names(.), x_cols)))

top50_x42 <- lym_x42 %>% filter(true_label == 1, pred == 1) %>% arrange(X42)        %>% slice_head(n = 50)
bot50_x42 <- lym_x42 %>% filter(true_label == 0, pred == 0) %>% arrange(desc(X42))  %>% slice_head(n = 50)

write_xlsx(top50_x42, file.path(out_dir, "high50_X42_LYMPHOCYTE.xlsx"))
write_xlsx(bot50_x42, file.path(out_dir, "low50_X42_LYMPHOCYTE.xlsx"))

# ── X192: EOSINOPHIL (p95, high value = low risk) ────────────

eos_df  <- merged_df[merged_df$celltype == "EOSINOPHIL", ]
eos_x192 <- eos_df[, c("X192", setdiff(names(eos_df), x_cols))]
x192_cut <- quantile(eos_x192$X192, 0.95, na.rm = TRUE)
eos_x192 <- eos_x192[eos_x192$X192 >= x192_cut, ]

top50_x192 <- eos_x192[eos_x192$true_label == 1 & eos_x192$pred == 1, ]
top50_x192 <- top50_x192[order(-top50_x192$X192), ] %>% slice_min(order_by = X192, n = 50, with_ties = FALSE)
bot50_x192 <- eos_x192[eos_x192$true_label == 0 & eos_x192$pred == 0, ]
bot50_x192 <- bot50_x192[order(bot50_x192$X192), ] %>% slice_max(order_by = X192, n = 50, with_ties = FALSE)

write_xlsx(top50_x192, file.path(out_dir, "high50_EOSINOPHIL_x192_true_label_1.xlsx"))
write_xlsx(bot50_x192, file.path(out_dir, "low50_EOSINOPHIL_x192_true_label_0.xlsx"))

# ── X87: MONOCYTE (p95, high value = low risk) ───────────────

mono_df  <- merged_df[merged_df$celltype == "MONOCYTE", ]
mono_x87 <- mono_df[, c("X87", setdiff(names(mono_df), x_cols))]
x87_cut  <- quantile(mono_x87$X87, 0.95, na.rm = TRUE)
mono_x87 <- mono_x87[mono_x87$X87 >= x87_cut, ]

top50_x87 <- mono_x87[mono_x87$true_label == 1 & mono_x87$pred == 1, ]
top50_x87 <- top50_x87[order(-top50_x87$X87), ] %>% slice_min(order_by = X87, n = 50, with_ties = FALSE)
bot50_x87 <- mono_x87[mono_x87$true_label == 0 & mono_x87$pred == 0, ]
bot50_x87 <- bot50_x87[order(bot50_x87$X87), ] %>% slice_max(order_by = X87, n = 50, with_ties = FALSE)

write_xlsx(top50_x87, file.path(out_dir, "high50_MONOCYTE_x87_true_label_1.xlsx"))
write_xlsx(bot50_x87, file.path(out_dir, "low50_MONOCYTE_x87_true_label_0.xlsx"))
