# ---------------------------------------------------------------------------
# 18. Bar chart of cell-type distribution among the selected top-1000 features.
#
# Inputs:  xgb_all_data_train.parquet (column names 23:1022 = imaging features)
# Outputs: results/model_feature_cell_types.png
# ---------------------------------------------------------------------------

# Library
source("~/mounts/research/src/Rfunctions/library.R")
library(xgboost)
library(SHAPforxgboost)

# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# Read sets
trainset <- arrow::read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_train.parquet")

# Names of 1000 features
tt = names(trainset)[23:1022]

# Celltypes
tt = str_to_sentence(gsub("SEGMENTED", "Segm",
                          gsub("_", " ",
                               gsub("_[^_]*$", "",
                                    gsub("^X[[:digit:]]+_", "", tt)))))
tt1 = as.data.frame(table(tt)) %>%
  dplyr::rename(Celltype = tt)

# Plot
g = ggplot(tt1, aes(x = reorder(Celltype, -Freq), y = Freq)) +
  geom_bar(stat = "identity") +

  xlab("Cell type") +

  theme_bw() +
  theme(axis.line = element_line(colour = "black"),
        axis.text.x = element_text(color = "black", angle = 45, hjust = 1, vjust = 1),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.border = element_blank(),
        panel.background = element_blank()) +
  theme(axis.text = element_text(size = 12, color = "black")); g

ggsave(plot = g, filename = paste0(results, "/model_feature_cell_types.png"), width = 6, height = 4, dpi = 600, units = "in")
