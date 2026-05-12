# ---------------------------------------------------------------------------
# 17b. SHAP value visualisation (companion to 17a_xgboost_SHAP_extraction)
#
# Inputs:  SHAP_score.csv with per-sample SHAP values and feature values
# Outputs: per-feature SHAP-vs-value PNGs and a combined top-10 panel PNG
# ---------------------------------------------------------------------------
source("~/mounts/research/src/Rfunctions/library.R")
library(png)
library(grid)
library(gridExtra)
library(patchwork)

df <- read_csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/SHAP_score.csv")




# ---- 1. Create output folder ----
output_dir <- "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/SHAP"

if (!dir.exists(output_dir)) {
  dir.create(output_dir)
}

# ---- 2. Identify SHAP columns ----
shap_cols <- grep("^SHAP_", names(df), value = TRUE)

# Extract feature names from SHAP columns
feature_names <- sub("^SHAP_", "", shap_cols)

print(feature_names)

feature_labels <- c(
  "age" = "Age (years)",
  "plt" = "Platelet (E9/L)",
  "rdw" = "RDW (%)",
  "ne" = "Neutrophil (%)",
  "wbc" = "White blood cells (%)",
  "mo"  = "Monocyte (%)",
  "frac_segmented_neutrophil"     = "Segm Neutrophil (%,image)",
  "mch"                           = "MCH (pg)",
  "hct"                           = "Hematocrit (E12/L)",                     
  "mcv"                           =  "MCV (fL)",
  "frac_monocyte"                 =  "Monocyte (%,image)",
  "myelo"                         =  "Myelocyte (%)",
  "X17_MONOCYTE_mean"             =  "X17_MONOCYTE_mean",
  "eo"                            =  "Eosinophil (%)",
  "X29_SEGMENTED_NEUTROPHIL_p95"  =  "X29_SEGMENTED_NEUTROPHIL_p95",
  "X138_MONOCYTE_mean"            =  "X138_MONOCYTE_mean",
  "X295_SEGMENTED_NEUTROPHIL_p95" =  "X295_SEGMENTED_NEUTROPHIL_p95",
  "X138_MONOCYTE_p95"             =  "X138_MONOCYTE_p95",
  "X101_LYMPHOCYTE_p05"           =  "X101_LYMPHOCYTE_p05",
  "X372_EOSINOPHIL_mean"          =  "X372_EOSINOPHIL_mean",
  "X347_SEGMENTED_NEUTROPHIL_p05" =  "X347_SEGMENTED_NEUTROPHIL_p05",
  "frac_giant_platelet"           =  "Giant Platelet (%,image)",
  "ba"                            =  "Basophil (%)",
  "X139_SEGMENTED_NEUTROPHIL_p95" =  "X139_SEGMENTED_NEUTROPHIL_p95",
  "X87_MONOCYTE_p05"              =  "X87_MONOCYTE_p05"
)



# ---- 3. Loop over SHAP columns ----
for (shap_col in shap_cols) {
  
  # Get corresponding feature name
  feature_col <- sub("^SHAP_", "", shap_col)
  
  # Skip if feature not found
  if (!feature_col %in% names(df)) {
    message(paste("Skipping:", shap_col, "- feature not found"))
    next
  }
  
  # Skip non-numeric columns
  if (!is.numeric(df[[feature_col]]) | !is.numeric(df[[shap_col]])) {
    message(paste("Skipping:", shap_col, "- non-numeric data"))
    next
  }
  
  # ---- 4. Remove outliers (IQR method) ----
  x_vals <- df[[feature_col]]
  y_vals <- df[[shap_col]]
  
  Q1_x <- quantile(x_vals, 0.25, na.rm = TRUE)
  Q3_x <- quantile(x_vals, 0.75, na.rm = TRUE)
  IQR_x <- Q3_x - Q1_x
  
  Q1_y <- quantile(y_vals, 0.25, na.rm = TRUE)
  Q3_y <- quantile(y_vals, 0.75, na.rm = TRUE)
  IQR_y <- Q3_y - Q1_y
  
  df_filtered <- df[
    x_vals >= (Q1_x - 1.5 * IQR_x) & x_vals <= (Q3_x + 1.5 * IQR_x) &
      y_vals >= (Q1_y - 1.5 * IQR_y) & y_vals <= (Q3_y + 1.5 * IQR_y),
  ]
  
  # ---- 5. Define X-axis label ----
  x_label <- ifelse(feature_col %in% names(feature_labels),
                    feature_labels[feature_col],
                    feature_col)
  
  # ---- 6. Create plot ----
  p <- ggplot(df_filtered, aes_string(x = feature_col, y = shap_col)) +
    geom_point(alpha = 0.5, size=0.3) +
    geom_smooth(method = "loess", color = "blue", se = TRUE) +
    labs(
      title = paste("SHAP vs", x_label),
      x = x_label,
      y = "SHAP value"
    ) +
    theme_minimal() +
    theme(
      axis.title = element_text(color = "black"),
      axis.text = element_text(color = "black")
    )
  
  # ---- 7. Define filename ----
  file_name <- paste0(output_dir, "/", shap_col, ".png")
  
  # ---- 8. Save plot ----
  ggsave(
    filename = file_name,
    plot = p,
    width = 6,
    height = 5,
    dpi = 600
  )
  
  message(paste("Saved:", file_name))
}

# ---- Done ----

plots <- list()

for (feature_col in names(feature_labels)[1:10]) {
  
  shap_col <- paste0("SHAP_", feature_col)
  
  if (!shap_col %in% names(df)) next
  
  # Skip non-numeric
  if (!is.numeric(df[[feature_col]]) | !is.numeric(df[[shap_col]])) next
  
  # ---- Remove outliers (IQR method) ----
  x_vals <- df[[feature_col]]
  y_vals <- df[[shap_col]]
  
  Q1_x <- quantile(x_vals, 0.25, na.rm = TRUE)
  Q3_x <- quantile(x_vals, 0.75, na.rm = TRUE)
  IQR_x <- Q3_x - Q1_x
  
  Q1_y <- quantile(y_vals, 0.25, na.rm = TRUE)
  Q3_y <- quantile(y_vals, 0.75, na.rm = TRUE)
  IQR_y <- Q3_y - Q1_y
  
  df_filtered <- df[
    x_vals >= (Q1_x - 1.5 * IQR_x) & x_vals <= (Q3_x + 1.5 * IQR_x) &
      y_vals >= (Q1_y - 1.5 * IQR_y) & y_vals <= (Q3_y + 1.5 * IQR_y),
  ]
  
  # ---- Plot ----
  p <- ggplot(df_filtered, aes_string(x = feature_col, y = shap_col)) +
    geom_point(alpha = 0.5,size=0.3) +
    geom_smooth(method = "loess", color = "blue") +
    labs(
      x = feature_labels[feature_col],
      y = "SHAP value"
    ) +
    theme_minimal() +
    theme(
      axis.title = element_text(color = "black"),
      axis.text = element_text(color = "black"),
      panel.grid = element_blank(),      # removes all grid lines
      axis.line = element_line(color = "black")  # keeps axis lines
    )
  
  plots[[feature_col]] <- p
}

# ---- Combine plots ----
combined_plot <- wrap_plots(plots, nrow = 2, ncol = 5)

combined_plot


ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/SHAP/combined_top10.png",
  plot = combined_plot,
  width = 15,
  height = 6,
  dpi = 600
)

