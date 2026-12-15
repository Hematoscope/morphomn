# =============================================================================
# 024_celltypes_in_SSL.R
# Bar chart of cell-type representation among the top-1000 age-adjusted
# imaging features selected by the XGBoost-Cox model.
#
# Reads the XGBoost-Cox full feature matrix (xgb_cox_celltype_all_data.parquet)
# and the training clinical CSV, extracts the 1000 selected feature names,
# derives the contributing cell type for each feature, counts how many
# selected features come from each cell type, and saves a bar plot.
#
# Output:
#   results/xgboost_cox/model_feature_cell_types.png
#
# Run from the project root:
#   Rscript 024_celltypes_in_SSL.R
# =============================================================================

# ── Libraries ─────────────────────────────────────────────────────────────────
.libPaths("/home/HUSTIETOALLAS/hus54047847/mounts/research/R")
source("~/mounts/research/src/Rfunctions/library.R")
library(xgboost)
library(SHAPforxgboost)

# ── Parameters ────────────────────────────────────────────────────────────────
source("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")

# ── Data ──────────────────────────────────────────────────────────────────────
trainset <- read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_all_data.parquet")

tte = read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/training_set_clinical.csv") |>
  mutate(year     = trimws(year),
         album_id = trimws(album_id)) |>
  select(year, album_id, time_to_event)
trainset <- trainset |>
  left_join(tte, by = c("year", "album_id"))
trainset <- trainset |> filter(!split %in% c("validation", "test"))


# Names of 1000 features
tt = names(trainset)[23:1021]
start1 = which(names(trainset)=="band")+1
end1 = which(names(trainset)=="frac_band_neutrophil")-1
tt = names(trainset)[start1:end1]
if (!length(tt)==1000) {
  stop()
}

# Celltypes
tt = str_to_sentence(gsub("SEGMENTED", "Segm",
                          gsub("_", " ",
                               gsub("_[^_]*$", "",
                                    gsub("^X[[:digit:]]+_", "", tt)))))
tt1 = as.data.frame(table(tt)) %>%
  dplyr::rename(Celltype = tt) %>%
  dplyr::filter(Freq > 1) %>%
  dplyr::filter(!str_detect(Celltype, "Frac|Plasma"))

# Plot
g = ggplot(tt1, aes(x = reorder(Celltype, -Freq), y = Freq)) +
  # Add the perfect calibration diagonal
  geom_bar(stat = "identity") +
  
  xlab("Cell type") +
  
  # # Styling
  # scale_x_continuous(limits = c(0, 1), name = "Predicted Probability") +
  # scale_y_continuous(limits = c(0, 1), name = "Observed Probability") +
  # theme_minimal(base_size = 12) +
  theme_bw() +
  theme(axis.line = element_line(colour = "black"),
        axis.text.x = element_text(color = "black", angle = 45, hjust = 1, vjust = 1),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.border = element_blank(),
        panel.background = element_blank()) +
  theme(axis.text = element_text(size = 12, color = "black")); g

ggsave(plot = g, filename = "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/model_feature_cell_types.png", width = 6.5, height = 4, dpi = 600, units = "in")
#ggsave(plot = g, filename = paste0(results, "/model_feature_cell_types.png"), width = 6, height = 4, dpi = 600, units = "in")
