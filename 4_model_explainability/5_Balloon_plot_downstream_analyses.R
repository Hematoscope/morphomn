# ============================================================
# Script 5 — 5_Balloon_plot_downstream_analyses.R
# ============================================================
# Description: Generates balloon (bubble) plots comparing clinical lab
#   values between preleukemia and control groups across the whole
#   train/validation/test dataset, using Wilcoxon tests with
#   Benjamini-Hochberg adjustment. Bubble size encodes -log10(adjusted
#   p-value) and colour encodes the mean difference.
#
# Inputs:
#   - training_set.csv      : training split with group labels and CBC features
#   - validation_set.csv    : validation split
#   - test_set.csv          : test split
#   - xgboost_predictions.csv : model predictions (true_label, pred_all, split)
#
# Outputs:
#   - Clinicla_Labvalues_balloon_whole_test_23032026.png : balloon plot
#
# Usage:
#   Rscript Balloon_plot_downstream_analyses.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(pROC)
library(xgboost)
library(caret)
library(SHAPforxgboost)
library(PRROC)
library(reshape2)
library(patchwork)
library(rstatix)
library(pheatmap)

# ── Load and combine data ────────────────────────────────────

train <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv")
val   <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv")
test  <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv")

df <- bind_rows(train, val, test) %>%
  mutate(
    event = ifelse(time > 0, 1, 0),
    male  = ifelse(gender == "male", 1, 0)
  )

test_prob <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgboost_predictions.csv") %>%
  mutate(sample_id = paste0(album_id, "_", year)) %>%
  filter(split == "test") %>%
  select(-year, -album_id)

test <- test %>%
  inner_join(test_prob, by = "sample_id") %>%
  mutate(
    result = case_when(
      true_label == 1 & pred_all == 1 ~ "TP",
      true_label == 0 & pred_all == 0 ~ "TN",
      true_label == 0 & pred_all == 1 ~ "FP",
      true_label == 1 & pred_all == 0 ~ "FN",
      TRUE ~ NA_character_
    ),
    group_p = ifelse(pred_all == 1, "predicted_pos", "predicted_neg"),
    male    = ifelse(gender == "male", 1, 0)
  )

# ── Feature definitions ──────────────────────────────────────

features <- c(
  age  = "Age",
  male = "Sex (male)",
  hb   = "Hemoglobin",
  wbc  = "WBC",
  plt  = "Platelet",
  mch  = "MCH",
  mchc = "MCHC",
  mcv  = "MCV",
  rdw  = "RDW",
  ne   = "Neutrophils",
  band = "Band Neutrophil",
  lym  = "Lymphocytes",
  mo   = "Monocytes",
  eo   = "Eosinophils",
  ba   = "Basophils"
)

my_order <- c(
  "Age", "Sex (male)", "Hemoglobin", "WBC", "Platelet",
  "MCH", "MCHC", "MCV", "RDW", "Neutrophils",
  "Band Neutrophil", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils"
)

# ── Prepare long data ────────────────────────────────────────

df_long <- df %>%
  select(group, all_of(names(features))) %>%
  pivot_longer(cols = -group, names_to = "feature", values_to = "value") %>%
  filter(!is.na(value)) %>%
  mutate(feature = recode(feature, !!!features))

df_longs <- test %>%
  select(group_p, all_of(names(features))) %>%
  pivot_longer(cols = -group_p, names_to = "feature", values_to = "value") %>%
  filter(!is.na(value)) %>%
  mutate(feature = recode(feature, !!!features))

# ── Statistical comparison functions ────────────────────────

compute_stats <- function(data, group1, group2, comparison_name) {
  data %>%
    filter(group %in% c(group1, group2)) %>%
    group_by(feature) %>%
    summarise(
      p_value = if (n_distinct(group) == 2)
        wilcox.test(value ~ group)$p.value
      else NA_real_,
      mean_g1 = mean(value[group == group1], na.rm = TRUE),
      mean_g2 = mean(value[group == group2], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      p_adj   = p.adjust(p_value, method = "BH"),
      diff    = mean_g1 - mean_g2,
      size    = ifelse(is.na(-log10(p_adj)), 0, -log10(p_adj)),
      p_label = case_when(
        is.na(p_adj)    ~ "",
        p_adj < 0.001   ~ "<0.001",
        TRUE            ~ as.character(signif(p_adj, 2))
      ),
      significant = !is.na(p_adj) & p_adj < 0.05,
      comparison  = comparison_name
    )
}

compute_stats2 <- function(data, group1, group2, comparison_name) {
  data %>%
    filter(group_p %in% c(group1, group2)) %>%
    group_by(feature) %>%
    summarise(
      p_value = if (n_distinct(group_p) == 2)
        wilcox.test(value ~ group_p)$p.value
      else NA_real_,
      mean_g1 = mean(value[group_p == group1], na.rm = TRUE),
      mean_g2 = mean(value[group_p == group2], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      p_adj   = p.adjust(p_value, method = "BH"),
      diff    = mean_g1 - mean_g2,
      size    = ifelse(is.na(-log10(p_adj)), 0, -log10(p_adj)),
      p_label = case_when(
        is.na(p_adj)    ~ "",
        p_adj < 0.001   ~ "<0.001",
        TRUE            ~ as.character(signif(p_adj, 2))
      ),
      significant = !is.na(p_adj) & p_adj < 0.05,
      comparison  = comparison_name
    )
}

# ── Compute comparisons ──────────────────────────────────────

stats_pc <- compute_stats(df_long, "preleukemia", "control", "Preleukemia vs Control")
stats_pm <- compute_stats2(df_longs, "predicted_pos", "predicted_neg",
                           "Predicted Preleukemia vs Predicted Control")

df_stats_all <- bind_rows(stats_pc, stats_pm) %>%
  mutate(
    comparison = factor(comparison, levels = c(
      "Preleukemia vs Control",
      "Predicted Preleukemia vs Predicted Control"
    )),
    feature = factor(feature, levels = my_order)
  )

# ── Plot ─────────────────────────────────────────────────────

fixed_max <- 0.1

p_top <- ggplot(df_stats_all, aes(x = comparison, y = feature, size = size, fill = diff)) +
  geom_point(
    shape  = 21,
    color  = "black",
    stroke = ifelse(df_stats_all$significant, 1.5, 0.5)
  ) +
  geom_text(aes(label = p_label), hjust = -0.6, size = 3.5) +
  scale_fill_gradient2(
    low      = "#2166AC",
    mid      = "white",
    high     = "#B2182B",
    midpoint = 0,
    limits   = c(-fixed_max, fixed_max),
    oob      = scales::squish,
    name     = "Deviation\n(Preleukemia - Comparator)"
  ) +
  scale_size_continuous(range = c(4, 14), name = "-log10(adjusted p-value)") +
  scale_y_discrete(limits = rev(my_order)) +
  theme_bw() +
  labs(title = "Preleukemia Comparisons", x = "", y = "Feature") +
  theme(
    plot.title  = element_text(hjust = 0.5, face = "bold", color = "black"),
    axis.text.x = element_text(face = "bold", color = "black"),
    text        = element_text(color = "black"),
    axis.text   = element_text(color = "black"),
    axis.title  = element_text(color = "black"),
    strip.text  = element_text(color = "black"),
    panel.grid  = element_blank()
  )

p_top

# ── Save ─────────────────────────────────────────────────────

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinicla_Labvalues_balloon_whole_test_23032026.png",
  plot     = p_top,
  width    = 10,
  height   = 8,
  dpi      = 600
)
