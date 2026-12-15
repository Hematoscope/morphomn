# ============================================================
# Script 6 — 6_CBC_vs_SSL_correlation.R
# ============================================================
# Description: Correlates CBC-based cell-type proportions with PBS
#   (image-based) proportions derived from the parquet cell-level data.
#   Spearman correlations are computed overall and stratified by cohort,
#   with scatter plots annotated with R and p-values.
#
# Inputs:
#   - parquet dataset at model_training/data/parquet : cell-level image data
#   - unnormed_23112026.csv                          : unnormalized clinical data
#
# Outputs:
#   - correlation_ALL_23112026.png      : overall correlation scatter plots
#   - correlation_bycohort_23112026.png : per-cohort correlation scatter plots
#
# Usage:
#   Rscript 6_CBC_vs_SSL_correlation.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(xgboost)
library(survival)
library(Hmisc)
library(survivalROC)
library(caret)
library(survminer)
library(pROC)
library(MLmetrics)
library(MatchIt)
library(PRROC)
library(rBayesianOptimization)
library(arrow)

# ── Load and compute SSL proportions ─────────────────────────

ds <- open_dataset("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/parquet")

cell_list <- c("SEGMENTED_NEUTROPHIL", "BAND_NEUTROPHIL", "LYMPHOCYTE", "MONOCYTE",
               "EOSINOPHIL", "BASOPHIL", "BLAST", "METAMYELOCYTE", "PLASMA_CELL", "MYELOCYTE")

df_new <- ds %>%
  select(year, album_id, celltype) %>%
  filter(celltype %in% cell_list) %>%
  collect() %>%
  mutate(sample_id = paste0(album_id, "_", year))

df_prop <- df_new %>%
  count(sample_id, celltype) %>%
  group_by(sample_id) %>%
  mutate(prop = n / sum(n)) %>%
  ungroup()

df_sample_level <- df_prop %>%
  select(sample_id, celltype, prop) %>%
  pivot_wider(names_from = celltype, values_from = prop, values_fill = 0)

# ── Merge with clinical data ──────────────────────────────────

unnorm <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unnormed_23112026.csv")
data_all <- unnorm %>%
  left_join(df_sample_level, by = "sample_id")

# ── Correlation: overall ──────────────────────────────────────

celltype_cbc  <- c("ne", "lym", "mo", "eo", "ba")
celltype_ssl  <- c("SEGMENTED_NEUTROPHIL", "LYMPHOCYTE", "MONOCYTE", "EOSINOPHIL", "BASOPHIL")
celltype_names <- c("Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil")

plot_data <- data.frame()
for (i in seq_along(celltype_cbc)) {
  temp <- data.frame(
    CBC      = data_all[[celltype_cbc[i]]],
    SSL      = data_all[[celltype_ssl[i]]],
    CellType = celltype_names[i]
  )
  plot_data <- rbind(plot_data, temp)
}
plot_data$CellType <- factor(plot_data$CellType, levels = celltype_names)

cor_stats <- plot_data %>%
  group_by(CellType) %>%
  summarise(
    r = cor(CBC, SSL, use = "complete.obs"),
    p = cor.test(CBC, SSL, method = "spearman")$p.value
  ) %>%
  mutate(
    r       = round(r, 3),
    p_label = ifelse(p < 0.001, "p < 0.001", paste0("p = ", signif(p, 3))),
    label   = paste0("R = ", r, "\n", p_label)
  )

all_plot <- ggplot(plot_data, aes(x = CBC, y = SSL)) +
  geom_point(size = 0.2, alpha = 0.4) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_wrap(~ CellType, scales = "free") +
  geom_label(
    data = cor_stats,
    aes(x = -Inf, y = Inf, label = label),
    hjust = -0.1, vjust = 1.2, inherit.aes = FALSE,
    fill = "white", alpha = 0.5, label.size = NA
  ) +
  theme_classic() +
  labs(
    x     = "CBC-based cell proportion (%)",
    y     = "PBS-based cell proportion (%)",
    title = "Correlation of Differential Cell Proportions"
  )
all_plot

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/correlation_ALL_23112026.png",
  plot = all_plot, width = 7, height = 5, dpi = 600
)

# ── Correlation: by cohort ────────────────────────────────────

table(data_all$cohort)
data_all <- data_all %>%
  mutate(cohort = recode(cohort,
                         "Thailand" = 1L, "MLL" = 2L, "Croatia" = 3L, "HUS" = 4L))
cohort_labels <- c("1" = "Thailand", "2" = "Germany", "3" = "Croatia", "4" = "Finland")

plot_data <- data.frame()
for (i in seq_along(celltype_cbc)) {
  temp <- data.frame(
    CBC      = data_all[[celltype_cbc[i]]],
    SSL      = data_all[[celltype_ssl[i]]],
    CellType = celltype_names[i],
    Cohort   = factor(data_all$cohort, levels = 1:4, labels = cohort_labels)
  )
  plot_data <- rbind(plot_data, temp)
}
plot_data$CellType <- factor(plot_data$CellType, levels = celltype_names)

cor_stats <- plot_data %>%
  group_by(Cohort, CellType) %>%
  summarise(
    r = cor(CBC, SSL, use = "complete.obs"),
    p = cor.test(CBC, SSL)$p.value,
    .groups = "drop"
  ) %>%
  mutate(
    r       = round(r, 3),
    p_label = ifelse(p < 0.001, "p < 0.001", paste0("p = ", signif(p, 3))),
    label   = paste0("R = ", r, "\n", p_label)
  )

co_plot <- ggplot(plot_data, aes(x = CBC, y = SSL)) +
  geom_point(size = 0.2, alpha = 0.4) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_grid(CellType ~ Cohort, scales = "free") +
  theme_bw() +
  theme(
    axis.line         = element_line(colour = "black"),
    axis.text         = element_text(size = 10, colour = "black"),
    strip.background  = element_rect(fill = "white"),
    strip.text        = element_text(size = 10, face = "bold", colour = "black"),
    panel.grid.major  = element_blank(),
    panel.grid.minor  = element_blank(),
    panel.border      = element_blank(),
    panel.background  = element_blank()
  ) +
  geom_label(
    data = cor_stats,
    aes(x = -Inf, y = Inf, label = label),
    hjust = -0.1, vjust = 1.2, inherit.aes = FALSE,
    size = 4, fill = "white", alpha = 0.8, label.size = NA
  ) +
  labs(x = "CBC-based cell proportion (%)", y = "PBS-based cell proportion (%)")
co_plot

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/correlation_bycohort_23112026.png",
  plot = co_plot, width = 8, height = 6, dpi = 600
)
