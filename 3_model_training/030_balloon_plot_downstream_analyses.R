# ============================================================
# Script 030 — 030_balloon_plot_downstream_analyses.R
# ============================================================
# Description: Produces balloon plots comparing clinical and laboratory
#   CBC values between groups (preleukemia vs control, actual vs predicted)
#   across the whole dataset and the test set. For the test set, also
#   compares TP/TN/FP/FN subgroups. Computes bootstrap CIs for median
#   follow-up and a Wilcoxon test on predicted vs true MN detection timing.
#
# Inputs:
#   - whole_train_val_test.csv                     : whole-dataset clinical data
#   - xgb_cox_celltype_test_predictions.csv        : test-set model predictions
#
# Outputs:
#   - Clinicla_Labvalues_balloon_whole_test_091220026.png  : whole-data balloon plot
#   - test_set_09122026.png                                : test-set TP/TN/FP/FN balloon plot
#
# Usage:
#   Rscript 030_balloon_plot_downstream_analyses.R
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
library(boot)

# ── Load data ────────────────────────────────────────────────

df <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
df <- df %>% mutate(event = ifelse(time > 0, 1, 0))
df$male <- ifelse(df$gender == "male", 1, 0)

test_prob <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv")
test_prob <- test_prob %>%
  mutate(sample_id = paste0(album_id, "_", year)) %>%
  filter(split == "test") %>%
  select(-year, -album_id)

test <- df %>%
  filter(set == "test") %>%
  inner_join(test_prob, by = "sample_id")

test <- test %>%
  mutate(
    result = case_when(
      true_label == 1 & pred == 1 ~ "TP",
      true_label == 0 & pred == 0 ~ "TN",
      true_label == 0 & pred == 1 ~ "FP",
      true_label == 1 & pred == 0 ~ "FN",
      TRUE ~ NA_character_
    ),
    group_p = ifelse(pred == 1, "predicted_pos", "predicted_neg"),
    male    = ifelse(gender == "male", 1, 0)
  )

# ── Bootstrap CI for median follow-up ───────────────────────

df_compare <- test %>%
  select(true_label, pred, time_to_event) %>%
  pivot_longer(
    cols = c(true_label, pred),
    names_to = "group",
    values_to = "status"
  ) %>%
  filter(status == 1, !is.na(time_to_event)) %>%
  mutate(
    group = recode(group,
                   true_label = "True MN",
                   pred       = "Predicted MN")
  )

median_boot <- function(data, indices) {
  median(data[indices], na.rm = TRUE)
}

get_median_ci <- function(x, R = 5000) {
  b  <- boot(data = x, statistic = median_boot, R = R)
  ci <- boot.ci(b, type = "perc")
  tibble(
    N               = length(x),
    Median_days     = median(x),
    Median_year     = median(x) / 365.25,
    Lower_95CI_year = ci$percent[4] / 365.25,
    Upper_95CI_year = ci$percent[5] / 365.25
  )
}

followup_summary <- df_compare %>%
  group_by(group) %>%
  group_modify(~ get_median_ci(.x$time_to_event)) %>%
  ungroup()
print(followup_summary)

wilcox_result <- wilcox.test(time_to_event ~ group, data = df_compare, exact = FALSE)
cat("Wilcoxon p-value:", format.pval(wilcox_result$p.value, digits = 3), "\n")

# ── Feature vector and order ──────────────────────────────────

features <- c(
  age   = "Age",    male = "Sex (male)", hb  = "Hemoglobin",
  wbc   = "WBC",   plt  = "Platelet",   mch = "MCH",
  mchc  = "MCHC",  mcv  = "MCV",        rdw = "RDW",
  ne    = "Neutrophils", band = "Band Neutrophil", lym = "Lymphocytes",
  mo    = "Monocytes",   eo   = "Eosinophils",     ba  = "Basophils"
)
my_order <- c("Age","Sex (male)","Hemoglobin","WBC","Platelet","MCH","MCHC",
              "MCV","RDW","Neutrophils","Band Neutrophil","Lymphocytes",
              "Monocytes","Eosinophils","Basophils")

# ── Whole dataset balloon plot ────────────────────────────────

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

compute_stats <- function(data, group1, group2, comparison_name) {
  data %>%
    filter(group %in% c(group1, group2)) %>%
    group_by(feature) %>%
    summarise(
      p_value = if (n_distinct(group) == 2) wilcox.test(value ~ group)$p.value else NA_real_,
      mean_g1 = mean(value[group == group1], na.rm = TRUE),
      mean_g2 = mean(value[group == group2], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      p_adj       = p.adjust(p_value, method = "BH"),
      diff        = mean_g1 - mean_g2,
      size        = -log10(p_adj),
      size        = ifelse(is.na(size), 0, size),
      p_label     = case_when(is.na(p_adj) ~ "", p_adj < 0.001 ~ "<0.001", TRUE ~ as.character(signif(p_adj, 2))),
      significant = ifelse(!is.na(p_adj) & p_adj < 0.05, TRUE, FALSE),
      comparison  = comparison_name
    )
}

compute_stats2 <- function(data, group1, group2, comparison_name) {
  data %>%
    filter(group_p %in% c(group1, group2)) %>%
    group_by(feature) %>%
    summarise(
      p_value = if (n_distinct(group_p) == 2) wilcox.test(value ~ group_p)$p.value else NA_real_,
      mean_g1 = mean(value[group_p == group1], na.rm = TRUE),
      mean_g2 = mean(value[group_p == group2], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      p_adj       = p.adjust(p_value, method = "BH"),
      diff        = mean_g1 - mean_g2,
      size        = -log10(p_adj),
      size        = ifelse(is.na(size), 0, size),
      p_label     = case_when(is.na(p_adj) ~ "", p_adj < 0.001 ~ "<0.001", TRUE ~ as.character(signif(p_adj, 2))),
      significant = ifelse(!is.na(p_adj) & p_adj < 0.05, TRUE, FALSE),
      comparison  = comparison_name
    )
}

stats_pc <- compute_stats(df_long,  "preleukemia",   "control",       "Pre-MN vs Control\n(Actual)")
stats_pm <- compute_stats2(df_longs, "predicted_pos", "predicted_neg", "Pre-MN vs Control\n(Predicted)")

df_stats_all <- bind_rows(stats_pc, stats_pm) %>%
  mutate(
    comparison = factor(comparison, levels = c("Pre-MN vs Control\n(Actual)", "Pre-MN vs Control\n(Predicted)")),
    feature    = factor(feature, levels = my_order),
    size_plot  = scales::rescale(pmin(size, 60), to = c(4, 14), from = c(0, 60))
  )

p_top <- ggplot(df_stats_all,
                aes(x = comparison, y = feature, size = size_plot, fill = diff)) +
  geom_point(shape = 21, color = "black",
             stroke = ifelse(df_stats_all$significant, 1.5, 0.5)) +
  geom_text(aes(label = p_label), hjust = -0.6, size = 3.5) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                       midpoint = 0, limits = c(-0.1, 0.1), oob = scales::squish,
                       name = "Deviation\n(Pre-MN - Control)") +
  scale_size_identity(name = "-log10(p-value)",
                      breaks = c(4, 6, 8, 10, 12, 14),
                      labels = c("0", "12", "24", "36", "48", "60"),
                      guide = "legend") +
  scale_y_discrete(limits = rev(my_order)) +
  theme_bw() +
  labs(x = "", y = "Feature") +
  theme(
    plot.title  = element_text(hjust = 0.5, face = "bold", color = "black"),
    axis.text.x = element_text(face = "bold", color = "black", angle = 45, vjust = 1, hjust = 1),
    text        = element_text(color = "black"),
    axis.text   = element_text(color = "black"),
    axis.title  = element_text(color = "black"),
    strip.text  = element_text(color = "black"),
    panel.grid  = element_blank()
  )
p_top

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinicla_Labvalues_balloon_whole_test_091220026.png",
  plot = p_top, width = 6.5, height = 8, dpi = 600
)

# ── Test set TP/TN/FP/FN balloon plot ────────────────────────

test_long <- test %>%
  select(group, result, all_of(names(features))) %>%
  pivot_longer(cols = -c(group, result), names_to = "feature", values_to = "value") %>%
  filter(!is.na(value)) %>%
  mutate(feature = recode(feature, !!!features))

comparisons_list <- list(
  list(type = "group",  levels = c("control", "preleukemia"), name = "Preleukemia vs Control"),
  list(type = "result", levels = c("TN", "TP"),               name = "TP vs TN"),
  list(type = "result", levels = c("FP", "TP"),               name = "FP vs TP"),
  list(type = "result", levels = c("FN", "TP"),               name = "FN vs TP")
)

compute_balloon <- function(df, comparison, size_cap = 10) {
  type_col  <- comparison$type
  levels    <- comparison$levels
  comp_name <- comparison$name
  df_subset <- df %>% filter(.data[[type_col]] %in% levels)
  df_subset %>%
    group_by(feature) %>%
    summarise(
      p_value = if (n_distinct(.data[[type_col]]) == 2) wilcox.test(value ~ .data[[type_col]])$p.value else NA_real_,
      mean_1  = mean(value[.data[[type_col]] == levels[2]], na.rm = TRUE),
      mean_2  = mean(value[.data[[type_col]] == levels[1]], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      p_adj       = p.adjust(p_value, method = "BH"),
      diff        = mean_1 - mean_2,
      size_orig   = -log10(p_adj),
      size        = ifelse(is.na(size_orig), 0, pmin(size_orig, size_cap)),
      p_label     = case_when(is.na(p_adj) ~ "", p_adj < 0.001 ~ "<0.001", TRUE ~ as.character(signif(p_adj, 2))),
      significant = ifelse(!is.na(p_adj) & p_adj < 0.05, TRUE, FALSE),
      comparison  = comp_name
    )
}

balloon_df <- map_dfr(comparisons_list, ~ compute_balloon(test_long, .x)) %>%
  mutate(
    feature    = factor(feature, levels = rev(my_order)),
    comparison = factor(comparison, levels = c("Preleukemia vs Control", "TP vs TN", "FP vs TP", "FN vs TP"))
  )

test_plot <- ggplot(balloon_df,
                    aes(x = comparison, y = feature, size = size, fill = diff)) +
  geom_point(shape = 21, color = "black",
             stroke = ifelse(balloon_df$significant, 1.5, 0.5)) +
  geom_text(aes(label = p_label), hjust = -1, size = 3.5) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                       midpoint = 0, limits = c(-5, 5), oob = scales::squish,
                       name = "Difference") +
  scale_size_continuous(range = c(4, 10), name = "-log10(adjusted p-value)") +
  theme_bw() +
  labs(title = "Test set", x = "", y = "Feature") +
  theme(
    plot.title  = element_text(hjust = 0.5, face = "bold"),
    axis.text.x = element_text(face = "bold"),
    text        = element_text(color = "black"),
    axis.text   = element_text(color = "black"),
    axis.title  = element_text(color = "black"),
    strip.text  = element_text(color = "black"),
    panel.grid  = element_blank()
  )
test_plot

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/test_set_09122026.png",
  plot = test_plot, width = 10, height = 8, dpi = 600
)
