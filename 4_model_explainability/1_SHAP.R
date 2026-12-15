# ============================================================
# Script 1 — 1_SHAP.R
# ============================================================
# Description: Loads SHAP scores and top-25 features from the XGBoost-Cox
#   model, merges morphological image features, then produces individual
#   SHAP-vs-feature scatter plots with LOESS smoothing (outlier-filtered)
#   for all SHAP columns, plus a combined 2x5 plot for the top-10 features.
#
# Inputs:
#   - SHAP_score_samples.csv              : sample-level SHAP values
#   - top_25_shap.csv                     : top-25 feature list
#   - add_preleukemia_status.csv          : augmented preleukemia labels
#   - image_features_celltype.parquet     : morphological feature values by celltype
#   - image_features.parquet              : additional morphological features
#
# Outputs:
#   - SHAP_topfeatures.csv               : merged SHAP + feature table
#   - {output_dir}/SHAP_<feature>.png    : individual SHAP scatter plots
#   - combined_top10.png                 : combined 2x5 plot of top-10 features
#
# Usage:
#   Rscript 08_SHAP.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(png)
library(grid)
library(gridExtra)
library(patchwork)

# ── Load data ────────────────────────────────────────────────

df  <- read_csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/SHAP_score_samples.csv")
top <- read_csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/top_25_shap.csv")
add <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/add_preleukemia_status.csv")

ds <- open_dataset("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/image_features_celltype.parquet")
selected_cols <- c("year", "album_id", top$variable)
df_new <- ds %>%
  select(any_of(selected_cols)) %>%
  collect()

dx     <- open_dataset("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/image_features.parquet")
keep_cols <- names(dx)[!startsWith(names(dx), "X")]
dx_new    <- dx %>% select(all_of(keep_cols)) %>% collect()

# ── Merge feature data into SHAP frame ───────────────────────

df <- df %>%
  left_join(df_new, by = c("year", "album_id"), suffix = c("", "_new"))

cols_add <- intersect(c("year", "album_id", top$variable), names(add))
cols_add <- setdiff(cols_add, c("year", "album_id", names(df)))
if (length(cols_add) > 0) {
  df <- df %>%
    left_join(add %>% select(year, album_id, all_of(cols_add)), by = c("year", "album_id"))
}
df <- df %>%
  left_join(dx_new, by = c("year", "album_id"))

write.csv(df, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/SHAP_topfeatures.csv", row.names = FALSE)

# ── Feature labels ────────────────────────────────────────────

feature_labels <- c(
  "age"                            = "Age (years)",
  "plt"                            = "Platelet (E9/L)",
  "rdw"                            = "RDW (%)",
  "frac_segmented_neutrophil"      = "Segm Neutrophil (%,image)",
  "mch"                            = "MCH (pg)",
  "mcv"                            = "MCV (fL)",
  "X15_SEGMENTED_NEUTROPHIL_p95"   = "X15_SEGMENTED_NEUTROPHIL_p95",
  "wbc"                            = "White Blood Cell (E9/L)",
  "ne"                             = "Neutrophil (%)",
  "hct"                            = "Hematocrit (E12/L)",
  "hb"                             = "Hemoglobin (g/dL)",
  "mo"                             = "Monocyte (%)",
  "frac_monocyte"                  = "Monocyte (%,image)",
  "X71_SEGMENTED_NEUTROPHIL_p95"   = "X71_SEGMENTED_NEUTROPHIL_p95",
  "X29_SEGMENTED_NEUTROPHIL_mean"  = "X29_SEGMENTED_NEUTROPHIL_mean",
  "mchc"                           = "MCHC (g/L)",
  "X326_LYMPHOCYTE_mean"           = "X326_LYMPHOCYTE_mean",
  "frag_giant_platelet"            = "Giant Platelet (%,image)",
  "X87_MONOCYTE_p95"               = "X87_MONOCYTE_p95",
  "myelo"                          = "Myelocyte (%)",
  "X78_LYMPHOCYTE_mean"            = "X78_LYMPHOCYTE_mean",
  "X42_LYMPHOCYTE_mean"            = "X42_LYMPHOCYTE_mean",
  "eo"                             = "Eosinophil (%)",
  "X192_EOSINOPHIL_p95"            = "X192_EOSINOPHIL_p95",
  "X295_SEGMENTED_NEUTROPHIL_mean" = "X295_SEGMENTED_NEUTROPHIL_mean"
)

# ── Individual SHAP scatter plots ────────────────────────────

output_dir <- "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results"
if (!dir.exists(output_dir)) dir.create(output_dir)

shap_cols    <- grep("^SHAP_", names(df), value = TRUE)
feature_names <- sub("^SHAP_", "", shap_cols)
print(feature_names)

for (shap_col in shap_cols) {
  feature_col <- sub("^SHAP_", "", shap_col)
  if (!feature_col %in% names(df)) { message("Skipping: ", shap_col, " - feature not found"); next }
  if (!is.numeric(df[[feature_col]]) || !is.numeric(df[[shap_col]])) { message("Skipping: ", shap_col, " - non-numeric data"); next }

  x_vals <- df[[feature_col]]
  y_vals <- df[[shap_col]]
  Q1_x <- quantile(x_vals, 0.25, na.rm = TRUE); Q3_x <- quantile(x_vals, 0.75, na.rm = TRUE); IQR_x <- Q3_x - Q1_x
  Q1_y <- quantile(y_vals, 0.25, na.rm = TRUE); Q3_y <- quantile(y_vals, 0.75, na.rm = TRUE); IQR_y <- Q3_y - Q1_y
  df_filtered <- df[
    x_vals >= (Q1_x - 1.5 * IQR_x) & x_vals <= (Q3_x + 1.5 * IQR_x) &
    y_vals >= (Q1_y - 1.5 * IQR_y) & y_vals <= (Q3_y + 1.5 * IQR_y),
  ]

  x_label <- ifelse(feature_col %in% names(feature_labels), feature_labels[feature_col], feature_col)

  p <- ggplot(df_filtered, aes_string(x = feature_col, y = shap_col)) +
    geom_point(alpha = 0.5, size = 0.3) +
    geom_smooth(method = "loess", color = "blue", se = TRUE) +
    labs(title = paste("SHAP vs", x_label), x = x_label, y = "SHAP value") +
    theme_minimal() +
    theme(axis.title = element_text(color = "black"), axis.text = element_text(color = "black"))

  file_name <- paste0(output_dir, "/", shap_col, ".png")
  ggsave(filename = file_name, plot = p, width = 6, height = 5, dpi = 600)
  message("Saved: ", file_name)
}

# ── Combined top-10 plot ──────────────────────────────────────

plots <- list()

for (feature_col in names(feature_labels)[1:10]) {
  shap_col <- paste0("SHAP_", feature_col)
  if (!shap_col %in% names(df)) next
  if (!is.numeric(df[[feature_col]]) || !is.numeric(df[[shap_col]])) next

  x_vals <- df[[feature_col]]; y_vals <- df[[shap_col]]
  Q1_x <- quantile(x_vals, 0.25, na.rm = TRUE); Q3_x <- quantile(x_vals, 0.75, na.rm = TRUE); IQR_x <- Q3_x - Q1_x
  Q1_y <- quantile(y_vals, 0.25, na.rm = TRUE); Q3_y <- quantile(y_vals, 0.75, na.rm = TRUE); IQR_y <- Q3_y - Q1_y
  df_filtered <- df[
    x_vals >= (Q1_x - 1.5 * IQR_x) & x_vals <= (Q3_x + 1.5 * IQR_x) &
    y_vals >= (Q1_y - 1.5 * IQR_y) & y_vals <= (Q3_y + 1.5 * IQR_y),
  ]

  p <- ggplot(df_filtered, aes_string(x = feature_col, y = shap_col)) +
    geom_point(alpha = 0.5, size = 0.3) +
    geom_smooth(method = "loess", color = "blue") +
    labs(x = feature_labels[feature_col], y = "SHAP value") +
    theme_minimal() +
    theme(
      axis.title  = element_text(color = "black"),
      axis.text   = element_text(color = "black"),
      panel.grid  = element_blank(),
      axis.line   = element_line(color = "black")
    )
  plots[[feature_col]] <- p
}

combined_plot <- wrap_plots(plots, nrow = 2, ncol = 5)
combined_plot

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/combined_top10.png",
  plot = combined_plot, width = 15, height = 6, dpi = 600
)
