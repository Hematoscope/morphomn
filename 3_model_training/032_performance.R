# ============================================================
# Script 032 — 032_performance.R
# ============================================================
# Description: Computes and saves model performance for three XGBoost-Cox
#   models (all features, clinical, morphology) on the test set and on
#   multiple subgroups (age-matched, HUS/MLL/Thai cohorts, MDS/AML disease
#   subsets, patient-level). Outputs confusion-matrix heatmaps, ROC/PR
#   comparison plots, C-index tables, and a full performance CSV with
#   bootstrap 95% CIs.
#
# Inputs:
#   - xgb_cox_celltype_test_predictions.csv      : all-feature model predictions
#   - xgb_cox_celltype_morphology_test_predictions.csv
#   - xgb_cox_celltype_clinical_test_predictions.csv
#   - whole_train_val_test.csv                   : clinical metadata
#   - clinical_data_combined.xlsx                : preleukemia group labels
#   - MDS/etiology.csv, AML/etiology.csv        : disease classification
#   - add_preleukemia_status.csv                 : augmented preleukemia labels
#
# Outputs:
#   - Confusion Matrix PNGs (all features, clinical, morphology, by cohort/disease)
#   - ROC_comparison.png, PR_comparison.png, ROC_PR_combined.png
#   - *_Model_performance.csv (per model/subgroup)
#   - C_index_all_datasets.csv
#   - Performance_all_datasets_vertical.csv
#   - Performance_subgroups_95CI.csv
#
# Usage:
#   Rscript 032_performance.R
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
library(Hmisc)
library(rms)
library(MatchIt)
library(readxl)

# ── Load and merge predictions ───────────────────────────────

data <- read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
all  <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv")
morphology <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_morphology_test_predictions.csv")
clinical   <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_clinical_test_predictions.csv")
preleukemia <- read_excel("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined.xlsx", sheet = "preleukemia_group")
preleukemia <- preleukemia %>%
  mutate(
    disease = case_when(
      MDS == 1 ~ "MDS",
      AML == 1 ~ "AML",
      TRUE ~ NA_character_
    )
  )
mds <- read_csv("~/mounts/research/husdatalake/disease/processed_data/MDS/etiology.csv")
aml <- read_csv("~/mounts/research/husdatalake/disease/processed_data/AML/etiology.csv")

test_prob <- all %>%
  select(year, album_id, split, true_label,
         pred_all = pred,
         prob_all = prob) %>%
  full_join(
    clinical %>%
      select(year, album_id, split, true_label,
             pred_clin = pred,
             prob_clin = prob),
    by = c("year", "album_id", "split", "true_label")
  ) %>%
  full_join(
    morphology %>%
      select(year, album_id, split, true_label,
             pred_morph = pred,
             prob_morph = prob),
    by = c("year", "album_id", "split", "true_label")
  )

subject_preds <- test_prob %>%
  left_join(
    data %>%
      select(year, album_id, cohort, henkilotunnus, age, group, time_to_event) %>%
      distinct(),
    by = c("year", "album_id")
  ) %>%
  mutate(
    disease = case_when(
      henkilotunnus %in% aml$henkilotunnus ~ "AML",
      henkilotunnus %in% mds$henkilotunnus ~ "MDS",
      TRUE ~ "other"
    )
  )

subject_preds <- subject_preds %>%
  left_join(
    preleukemia %>%
      select(ID, disease) %>%
      rename(disease_new = disease),
    by = c("album_id" = "ID")
  ) %>%
  mutate(disease = coalesce(disease_new, disease)) %>%
  select(-disease_new)

table(subject_preds$cohort)

# ── Update preleukemia group disease labels ──────────────────

data2 <- data %>%
  mutate(
    disease = case_when(
      henkilotunnus %in% aml$henkilotunnus ~ "AML",
      henkilotunnus %in% mds$henkilotunnus ~ "MDS",
      TRUE ~ "other"
    )
  ) %>%
  left_join(
    preleukemia %>%
      select(ID, disease) %>%
      rename(disease_new = disease),
    by = c("album_id" = "ID")
  ) %>%
  mutate(disease = coalesce(disease_new, disease)) %>%
  select(-disease_new) %>%
  mutate(disease = if_else(group == "preleukemia", disease, "other"))

data2 %>%
  filter(group == "preleukemia", disease %in% c("AML", "MDS")) %>%
  summarise(AML = sum(disease == "AML"), MDS = sum(disease == "MDS"), Total = n())

write_csv(data2, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/add_preleukemia_status.csv")

# ── Helper functions ─────────────────────────────────────────

# Safely retrieve a cell count from a confusion matrix table
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (!(r %in% rownames(tab)) || !(c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

# Harrell's C-index from a data frame with time_to_event and true_label
calculate_cindex <- function(data, score_col = "prob_all") {
  df <- data %>%
    select(time_to_event, true_label, all_of(score_col)) %>%
    filter(
      !is.na(time_to_event),
      !is.na(true_label),
      !is.na(.data[[score_col]]),
      is.finite(time_to_event),
      time_to_event >= 0
    )
  if (!all(df$true_label %in% c(0, 1))) {
    stop("true_label must be coded as 0 (censored) and 1 (event).")
  }
  result <- survival::concordance(
    Surv(time_to_event, true_label) ~ score,
    data = df %>% rename(score = all_of(score_col)),
    reverse = TRUE
  )
  return(result$concordance)
}

# Full performance metrics including AUROC, PRAUC, C-index, CM-based stats
calculate_performance <- function(data, prob_col, pred_col,
                                  time_col = "time_to_event",
                                  event_col = "true_label") {
  df <- data %>%
    select(all_of(time_col), all_of(event_col), all_of(prob_col), all_of(pred_col)) %>%
    rename(
      time      = all_of(time_col),
      true_label = all_of(event_col),
      score     = all_of(prob_col),
      predicted = all_of(pred_col)
    ) %>%
    filter(
      !is.na(time), !is.na(true_label), !is.na(score), !is.na(predicted),
      is.finite(time), is.finite(score), time >= 0
    )
  if (!all(df$true_label %in% c(0, 1))) stop("true_label must be coded as 0 and 1.")
  if (!all(df$predicted  %in% c(0, 1))) stop(paste(pred_col, "must contain only 0 and 1."))

  c_index <- tryCatch({
    survival::concordance(Surv(time, true_label) ~ score, data = df, reverse = TRUE)$concordance
  }, error = function(e) NA_real_)

  TP <- sum(df$predicted == 1 & df$true_label == 1)
  TN <- sum(df$predicted == 0 & df$true_label == 0)
  FP <- sum(df$predicted == 1 & df$true_label == 0)
  FN <- sum(df$predicted == 0 & df$true_label == 1)

  sensitivity <- ifelse(TP + FN > 0, TP / (TP + FN), NA_real_)
  specificity <- ifelse(TN + FP > 0, TN / (TN + FP), NA_real_)
  ppv         <- ifelse(TP + FP > 0, TP / (TP + FP), NA_real_)
  F1  <- ifelse(!is.na(ppv) && !is.na(sensitivity) && (ppv + sensitivity) > 0,
                2 * ppv * sensitivity / (ppv + sensitivity), NA_real_)
  beta <- 10
  F10 <- ifelse(!is.na(ppv) && !is.na(sensitivity) && (beta^2 * ppv + sensitivity) > 0,
                (1 + beta^2) * ppv * sensitivity / (beta^2 * ppv + sensitivity), NA_real_)

  auroc <- tryCatch({
    if (length(unique(df$true_label)) < 2) NA_real_
    else as.numeric(pROC::auc(pROC::roc(df$true_label, df$score, levels = c(0, 1), direction = "<", quiet = TRUE)))
  }, error = function(e) NA_real_)

  prauc <- tryCatch({
    if (length(unique(df$true_label)) < 2) NA_real_
    else PRROC::pr.curve(scores.class0 = df$score[df$true_label == 1],
                         scores.class1 = df$score[df$true_label == 0],
                         curve = FALSE)$auc.integral
  }, error = function(e) NA_real_)

  tibble(N = nrow(df), Events = sum(df$true_label == 1),
         C_index = c_index, Sensitivity = sensitivity, Specificity = specificity,
         PPV = ppv, F1 = F1, F10 = F10, AUROC = auroc, PRAUC = prauc)
}

# Bootstrap-CI wrapper using pred_all / prob_all columns
calculate_metrics <- function(df) {
  df <- df %>% filter(!is.na(true_label), !is.na(pred_all), !is.na(prob_all), !is.na(time_to_event))
  y <- df$true_label; pred <- df$pred_all; score <- df$prob_all; time <- df$time_to_event
  TP <- sum(y == 1 & pred == 1); TN <- sum(y == 0 & pred == 0)
  FP <- sum(y == 0 & pred == 1); FN <- sum(y == 1 & pred == 0)
  sensitivity <- ifelse(TP + FN > 0, TP / (TP + FN), NA)
  specificity <- ifelse(TN + FP > 0, TN / (TN + FP), NA)
  ppv         <- ifelse(TP + FP > 0, TP / (TP + FP), NA)
  f1  <- ifelse(!is.na(ppv) && !is.na(sensitivity) && ppv + sensitivity > 0,
                2 * ppv * sensitivity / (ppv + sensitivity), NA)
  f10 <- ifelse(!is.na(ppv) && !is.na(sensitivity) && (10 * ppv + sensitivity) > 0,
                11 * ppv * sensitivity / (10 * ppv + sensitivity), NA)
  auroc <- if (length(unique(y)) == 2) as.numeric(pROC::auc(pROC::roc(y, score, levels = c(0, 1), direction = "<", quiet = TRUE))) else NA
  prauc <- if (length(unique(y)) == 2) PRROC::pr.curve(scores.class0 = score[y == 1], scores.class1 = score[y == 0], curve = FALSE)$auc.integral else NA
  c_index <- tryCatch(survival::concordance(Surv(time, y) ~ score, reverse = TRUE)$concordance, error = function(e) NA_real_)
  c(C_index = c_index, Sensitivity = sensitivity, Specificity = specificity,
    PPV = ppv, F1 = f1, F10 = f10, AUROC = auroc, PRAUC = prauc)
}

calculate_metrics_CI <- function(df, B = 2000) {
  estimates <- calculate_metrics(df)
  boot_results <- replicate(B, {
    idx <- sample(seq_len(nrow(df)), size = nrow(df), replace = TRUE)
    calculate_metrics(df[idx, , drop = FALSE])
  })
  boot_results <- t(boot_results)
  ci <- apply(boot_results, 2, function(x) {
    x <- x[is.finite(x)]
    if (length(x) < 100) return(c(NA, NA))
    quantile(x, c(0.025, 0.975), na.rm = TRUE)
  })
  data.frame(Metric = names(estimates), Estimate = as.numeric(estimates),
             Lower_95CI = ci[1, ], Upper_95CI = ci[2, ])
}

# ── C-index for overall test set ─────────────────────────────

subject_preds <- subject_preds %>%
  mutate(age_group = ifelse(age < 50, "<50", ">=50"))

subject_preds_test_under50 <- subject_preds %>% filter(age_group == "<50")
subject_preds_test_50plus  <- subject_preds %>% filter(age_group == ">=50")

models <- c("All-feature" = "prob_all", "Clinical" = "prob_clin", "Morphology" = "prob_morph")

cindex_df <- tibble(
  Model   = names(models),
  C_index = sapply(models, function(x) calculate_cindex(subject_preds, x))
) %>% mutate(C_index = round(C_index, 3))

print(cindex_df)

# ── Helper: build CM heatmap data frame ──────────────────────

make_cm_percent <- function(data, true_col, pred_col) {
  cm <- table(True = data[[true_col]], Pred = data[[pred_col]])
  cm_df <- as.data.frame(cm)
  colnames(cm_df) <- c("True", "Pred", "Freq")
  cm_df %>%
    group_by(True) %>%
    mutate(Percent = round(Freq / sum(Freq) * 100, 1)) %>%
    ungroup() %>%
    mutate(text_color = ifelse(Percent >= 50, "white", "black"))
}

make_heatmap <- function(cm_percent, title, fill_high) {
  ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
    geom_tile(color = "white", width = 0.97, height = 0.97) +
    geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
              color = cm_percent$text_color, size = 6) +
    scale_color_identity() +
    scale_fill_gradient(low = "white", high = fill_high) +
    coord_fixed() +
    labs(title = title, x = "Predicted Label", y = "True Label", fill = "%") +
    theme_minimal(base_size = 18) +
    theme(panel.grid = element_blank())
}

# ── All features ─────────────────────────────────────────────

cm <- table(True = subject_preds$true_label, Pred = subject_preds$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds, "true_label", "pred_all")
heatmap_plot_all <- make_heatmap(cm_percent, " All features", "#d62728")
print(heatmap_plot_all)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of All-feature Model.png",
       heatmap_plot_all, width = 6, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/All-feature Model_performance.csv")

# ── Age-matched ───────────────────────────────────────────────

match_model <- matchit(true_label ~ age, data = subject_preds, method = "nearest", ratio = 10)
summary(match_model)
matched_data <- match.data(match_model)
ggplot(matched_data, aes(x = age, fill = true_label)) +
  geom_density(alpha = 0.4) +
  labs(title = "Age Distribution After Matching")

cm <- table(True = matched_data$true_label, Pred = matched_data$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

roc_matched <- roc(matched_data$true_label, matched_data$prob_all, levels = c(0, 1), direction = "<")
labels <- matched_data$true_label
pr_matched <- pr.curve(scores.class0 = matched_data$prob_all[labels == 1],
                       scores.class1 = matched_data$prob_all[labels == 0], curve = TRUE)

cm_percent <- make_cm_percent(matched_data, "true_label", "pred_all")
heatmap_plot_all_age <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
            color = cm_percent$text_color, size = 6) +
  scale_color_identity() +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = " All features (age-matched)", x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
heatmap_plot_all_age
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Age-matched Model.png",
       heatmap_plot_all_age, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Age-matched Model_performance.csv")

# ── Clinical features ─────────────────────────────────────────

cm <- table(True = subject_preds$true_label, Pred = subject_preds$pred_clin)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds, "true_label", "pred_clin")
heatmap_plot_cli <- make_heatmap(cm_percent, " Clinical features", "#1f77b4")
heatmap_plot_cli
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Clinical-feature Model.png",
       heatmap_plot_cli, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinical-feature Model_performance.csv")

# ── Morphology features ───────────────────────────────────────

cm <- table(True = subject_preds$true_label, Pred = subject_preds$pred_morph)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds, "true_label", "pred_morph")
heatmap_plot_mor <- make_heatmap(cm_percent, " Morphology features", "#2ca02c")
heatmap_plot_mor
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Morphology-feature Model.png",
       heatmap_plot_mor, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Morphology-feature Model_performance.csv")

combined_cm <- heatmap_plot_all | heatmap_plot_cli | heatmap_plot_mor
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix.png",
       combined_cm, width = 22, height = 6, dpi = 600)

# ── ROC comparison ────────────────────────────────────────────

roc_all   <- roc(subject_preds$true_label, subject_preds$prob_all,  levels = c(0, 1), direction = "<")
roc_clin  <- roc(subject_preds$true_label, subject_preds$prob_clin, levels = c(0, 1), direction = "<")
roc_morph <- roc(subject_preds$true_label, subject_preds$prob_morph, levels = c(0, 1), direction = "<")

col_all   <- "#d62728"
col_clin  <- "#1f77b4"
col_morph <- "#2ca02c"

plot(roc_all,  col = col_all,  lwd = 4, xlim = c(1, 0), ylim = c(0, 1), legacy.axes = TRUE,
     xlab = "False Positive Rate", ylab = "True Positive Rate")
plot(roc_clin,  col = col_clin,  lwd = 4, add = TRUE)
plot(roc_morph, col = col_morph, lwd = 4, add = TRUE)
legend("right",
       legend = c(paste0("All features (AUC = ", round(auc(roc_all),  2), ")"),
                  paste0("Clinical (AUC = ",      round(auc(roc_clin),  2), ")"),
                  paste0("Morphology (AUC = ",    round(auc(roc_morph), 2), ")")),
       col = c(col_all, col_clin, col_morph), lwd = 4, cex = 0.8)

png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/ROC_comparison.png", width = 800, height = 800, res = 150)
plot(roc_all,  col = col_all,  lwd = 4, xlim = c(1, 0), ylim = c(0, 1), legacy.axes = TRUE,
     xlab = "False Positive Rate", ylab = "True Positive Rate")
plot(roc_clin,  col = col_clin,  lwd = 4, add = TRUE)
plot(roc_morph, col = col_morph, lwd = 4, add = TRUE)
legend("right",
       legend = c(paste0("All features (AUC = ", round(auc(roc_all),  2), ")"),
                  paste0("Clinical (AUC = ",      round(auc(roc_clin),  2), ")"),
                  paste0("Morphology (AUC = ",    round(auc(roc_morph), 2), ")")),
       col = c(col_all, col_clin, col_morph), lwd = 4, cex = 0.8)
dev.off()

# ── PR comparison ─────────────────────────────────────────────

labels  <- subject_preds$true_label
pr_all  <- pr.curve(scores.class0 = subject_preds$prob_all[labels == 1],
                    scores.class1 = subject_preds$prob_all[labels == 0], curve = TRUE)
pr_clin <- pr.curve(scores.class0 = subject_preds$prob_clin[labels == 1],
                    scores.class1 = subject_preds$prob_clin[labels == 0], curve = TRUE)
pr_morph <- pr.curve(scores.class0 = subject_preds$prob_morph[labels == 1],
                     scores.class1 = subject_preds$prob_morph[labels == 0], curve = TRUE)

plot(pr_all$curve[,1], pr_all$curve[,2], type = "l", col = col_all, lwd = 4,
     xlim = c(0,1), ylim = c(0,1), xlab = "Recall", ylab = "Precision")
lines(pr_clin$curve[,1],  pr_clin$curve[,2],  col = col_clin,  lwd = 4)
lines(pr_morph$curve[,1], pr_morph$curve[,2], col = col_morph, lwd = 4)
legend("right",
       legend = c(paste0("All features (AUC = ", round(pr_all$auc.integral,  2), ")"),
                  paste0("Clinical (AUC = ",      round(pr_clin$auc.integral,  2), ")"),
                  paste0("Morphology (AUC = ",    round(pr_morph$auc.integral, 2), ")")),
       col = c(col_all, col_clin, col_morph), lwd = 4, cex = 0.8)

png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/PR_comparison.png", width = 800, height = 800, res = 150)
plot(pr_all$curve[,1], pr_all$curve[,2], type = "l", col = col_all, lwd = 4,
     xlim = c(0,1), ylim = c(0,1), xlab = "Recall", ylab = "Precision")
lines(pr_clin$curve[,1],  pr_clin$curve[,2],  col = col_clin,  lwd = 4)
lines(pr_morph$curve[,1], pr_morph$curve[,2], col = col_morph, lwd = 4)
legend("right",
       legend = c(paste0("All features (AUC = ", round(pr_all$auc.integral,  2), ")"),
                  paste0("Clinical (AUC = ",      round(pr_clin$auc.integral,  2), ")"),
                  paste0("Morphology (AUC = ",    round(pr_morph$auc.integral, 2), ")")),
       col = c(col_all, col_clin, col_morph), lwd = 4, cex = 0.8)
dev.off()

# ── Combined ROC + PR ─────────────────────────────────────────

png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/ROC_PR_combined.png", width = 1000, height = 500, res = 50)
par(mfrow = c(1, 2), mar = c(5, 5, 4, 2))

plot(roc_all, col = col_all, lwd = 7, xlim = c(1, 0), ylim = c(0, 1), legacy.axes = TRUE,
     xlab = "False Positive Rate", ylab = "True Positive Rate",
     frame.plot = FALSE, axes = FALSE, cex.lab = 2, cex.axis = 1.6)
axis(1); axis(2)
plot(roc_clin,  col = col_clin,  lwd = 7, add = TRUE)
plot(roc_morph, col = col_morph, lwd = 7, add = TRUE)
legend("right",
       legend = c(paste0("All (AUC = ",       round(auc(roc_all),  2), ")"),
                  paste0("Clinical (AUC = ",   round(auc(roc_clin),  2), ")"),
                  paste0("Morphology (AUC = ", round(auc(roc_morph), 2), ")")),
       col = c(col_all, col_clin, col_morph), lwd = 7, bty = "n", cex = 2)

plot(pr_all$curve[,1], pr_all$curve[,2], type = "l", col = col_all, lwd = 7,
     xlim = c(0, 1), ylim = c(0, 1), xlab = "Recall", ylab = "Precision",
     frame.plot = FALSE, axes = FALSE, cex.lab = 2, cex.axis = 1.6)
axis(1); axis(2)
lines(pr_clin$curve[,1],  pr_clin$curve[,2],  col = col_clin,  lwd = 7)
lines(pr_morph$curve[,1], pr_morph$curve[,2], col = col_morph, lwd = 7)
legend("right",
       legend = c(paste0("All (AUC = ",       round(pr_all$auc.integral,  2), ")"),
                  paste0("Clinical (AUC = ",   round(pr_clin$auc.integral,  2), ")"),
                  paste0("Morphology (AUC = ", round(pr_morph$auc.integral, 2), ")")),
       col = c(col_all, col_clin, col_morph), lwd = 7, bty = "n", cex = 2)
dev.off()

# ── HUS cohort ────────────────────────────────────────────────

subject_preds_hus <- subject_preds %>% filter(cohort == 4)

roc_hus <- roc(subject_preds_hus$true_label, subject_preds_hus$prob_all, levels = c(0, 1), direction = "<")

prob   <- as.numeric(subject_preds_hus$prob_all)
y_true <- as.integer(unlist(subject_preds_hus$true_label))
if (sum(y_true == 1) == 0 | sum(y_true == 0) == 0) {
  stop("Cannot compute PR curve: need at least 1 positive and 1 negative sample")
}
pr <- pr.curve(scores.class0 = prob[y_true == 1], scores.class1 = prob[y_true == 0], curve = TRUE)

cm <- table(True = subject_preds_hus$true_label, Pred = subject_preds_hus$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds_hus, "true_label", "pred_all")
heatmap_plot_hus <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), size = 6) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix of All-feature Model (HUS) (Row-wise %)",
       x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
print(heatmap_plot_hus)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/HUS_Confusion Matrix of All-feature Model.png",
       heatmap_plot_hus, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/HUS_All-feature Model_performance.csv")

labels <- subject_preds_hus$true_label
pr_all <- pr.curve(scores.class0 = subject_preds_hus$prob_all[labels == 1],
                   scores.class1 = subject_preds_hus$prob_all[labels == 0], curve = TRUE)

# ── MLL cohort ────────────────────────────────────────────────

subject_preds_mll <- subject_preds %>% filter(cohort == 2)
roc_mll <- roc(subject_preds_mll$true_label, subject_preds_mll$prob_all, levels = c(0, 1), direction = "<")
labels  <- subject_preds_mll$true_label
pr_mll  <- pr.curve(scores.class0 = subject_preds_mll$prob_all[labels == 1],
                    scores.class1 = subject_preds_mll$prob_all[labels == 0], curve = TRUE)

cm <- table(True = subject_preds_mll$true_label, Pred = subject_preds_mll$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds_mll, "true_label", "pred_all")
heatmap_plot_mll <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), size = 6) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix of All-feature Model (MLL) (Row-wise %)",
       x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
print(heatmap_plot_mll)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MLL_Confusion Matrix of All-feature Model.png",
       heatmap_plot_mll, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MLL_All-feature Model_performance.csv")

labels      <- subject_preds_mll$true_label
pr_all_mll  <- pr.curve(scores.class0 = subject_preds_mll$prob_all[labels == 1],
                        scores.class1 = subject_preds_mll$prob_all[labels == 0], curve = TRUE)

# ── Thai cohort ───────────────────────────────────────────────

subject_preds_thai <- subject_preds %>% filter(cohort == 1)
roc_thai <- roc(subject_preds_thai$true_label, subject_preds_thai$prob_all, levels = c(0, 1), direction = "<")
labels   <- subject_preds_thai$true_label
pr_thai  <- pr.curve(scores.class0 = subject_preds_thai$prob_all[labels == 1],
                     scores.class1 = subject_preds_thai$prob_all[labels == 0], curve = TRUE)

cm <- table(True = subject_preds_thai$true_label, Pred = subject_preds_thai$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds_thai, "true_label", "pred_all")
heatmap_plot_thai <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), size = 6) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix of All-feature Model (Thai) (Row-wise %)",
       x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
print(heatmap_plot_thai)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Thai_Confusion Matrix of All-feature Model.png",
       heatmap_plot_thai, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Thai_All-feature Model_performance.csv")

labels         <- subject_preds_thai$true_label
pr_all_thai    <- pr.curve(scores.class0 = subject_preds_thai$prob_all[labels == 1],
                           scores.class1 = subject_preds_thai$prob_all[labels == 0], curve = TRUE)

# ── MDS disease subgroup ──────────────────────────────────────

subject_preds_mds <- subject_preds %>% filter(disease != "AML" | is.na(disease))

roc_mds <- roc(subject_preds_mds$true_label, subject_preds_mds$prob_all, levels = c(0, 1), direction = "<")
prob   <- as.numeric(subject_preds_mds$prob_all)
y_true <- as.integer(unlist(subject_preds_mds$true_label))
pr <- pr.curve(scores.class0 = prob[y_true == 1], scores.class1 = prob[y_true == 0], curve = TRUE)
cat("PRAUC =", pr$auc.integral, "\n")

cm <- table(True = subject_preds_mds$true_label, Pred = subject_preds_mds$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds_mds, "true_label", "pred_all")
labels <- subject_preds_mds$true_label
pr_all <- PRROC::pr.curve(scores.class0 = subject_preds_mds$prob_all[labels == 1],
                          scores.class1 = subject_preds_mds$prob_all[labels == 0], curve = FALSE)

heatmap_plot_mds <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), size = 6) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix of All-feature Model (MDS) (Row-wise %)",
       x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
print(heatmap_plot_mds)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MDS_Confusion Matrix of All-feature Model.png",
       heatmap_plot_mds, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MDS_All-feature Model_performance.csv")

# ── AML disease subgroup ──────────────────────────────────────

subject_preds_aml <- subject_preds %>% filter(disease != "MDS" | is.na(disease))

roc_aml <- roc(subject_preds_aml$true_label, subject_preds_aml$prob_all, levels = c(0, 1), direction = "<")
prob   <- as.numeric(subject_preds_aml$prob_all)
y_true <- as.integer(unlist(subject_preds_aml$true_label))
pr <- pr.curve(scores.class0 = prob[y_true == 1], scores.class1 = prob[y_true == 0], curve = TRUE)
cat("PRAUC =", pr$auc.integral, "\n")

cm <- table(True = subject_preds_aml$true_label, Pred = subject_preds_aml$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds_aml, "true_label", "pred_all")
heatmap_plot_aml <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), size = 6) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix of All-feature Model (AML) (Row-wise %)",
       x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
print(heatmap_plot_aml)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/AML_Confusion Matrix of All-feature Model.png",
       heatmap_plot_aml, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/AML_All-feature Model_performance.csv")

# ── Patient-level analysis ────────────────────────────────────

subject_preds_patient_level <- subject_preds %>%
  filter(is.na(henkilotunnus)) %>%
  bind_rows(
    subject_preds %>%
      filter(!is.na(henkilotunnus)) %>%
      group_by(henkilotunnus) %>%
      slice_max(order_by = time_to_event, n = 1, with_ties = FALSE, na_rm = FALSE) %>%
      ungroup()
  )

roc_patient <- roc(subject_preds_patient_level$true_label, subject_preds_patient_level$prob_all,
                   levels = c(0, 1), direction = "<")
prob   <- as.numeric(subject_preds_patient_level$prob_all)
y_true <- as.integer(unlist(subject_preds_patient_level$true_label))
pr <- pr.curve(scores.class0 = prob[y_true == 1], scores.class1 = prob[y_true == 0], curve = TRUE)
cat("PRAUC =", pr$auc.integral, "\n")

cm <- table(True = subject_preds_patient_level$true_label, Pred = subject_preds_patient_level$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- make_cm_percent(subject_preds_patient_level, "true_label", "pred_all")
heatmap_plot_patient <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), size = 6) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Confusion Matrix of All-feature Model (Patient-level) (Row-wise %)",
       x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 14)
print(heatmap_plot_patient)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Patient-level_Confusion Matrix of All-feature Model.png",
       heatmap_plot_patient, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Patient-level_All-feature Model_performance.csv")

# ── C-index for additional datasets ──────────────────────────

additional_datasets <- list(
  subject_preds_aml          = subject_preds_aml,
  subject_preds_mds          = subject_preds_mds,
  subject_preds_hus          = subject_preds_hus,
  subject_preds_thai         = subject_preds_thai,
  subject_preds_mll          = subject_preds_mll,
  subject_preds_patient_level = subject_preds_patient_level,
  matched_data               = matched_data,
  subject_preds_test_under50 = subject_preds_test_under50,
  subject_preds_test_50plus  = subject_preds_test_50plus
)

additional_cindex <- map_dfr(
  names(additional_datasets),
  function(dataset_name) {
    tibble(
      Dataset = dataset_name,
      Model   = "All-feature",
      C_index = calculate_cindex(additional_datasets[[dataset_name]], score_col = "prob_all")
    )
  }
)

original_cindex <- cindex_df %>%
  mutate(Dataset = "subject_preds") %>%
  select(Dataset, Model, C_index)

cindex_df <- bind_rows(original_cindex, additional_cindex) %>%
  mutate(C_index = round(C_index, 3))

print(cindex_df)
write_csv(cindex_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/C_index_all_datasets.csv")

# ── Full performance table for all datasets and models ───────

all_datasets <- list(
  subject_preds               = subject_preds,
  subject_preds_aml           = subject_preds_aml,
  subject_preds_mds           = subject_preds_mds,
  subject_preds_hus           = subject_preds_hus,
  subject_preds_thai          = subject_preds_thai,
  subject_preds_mll           = subject_preds_mll,
  matched_data                = matched_data,
  subject_preds_patient_level = subject_preds_patient_level
)

models_list <- list(
  "All-feature" = list(prob = "prob_all",  pred = "pred_all"),
  "Clinical"    = list(prob = "prob_clin", pred = "pred_clin"),
  "Morphology"  = list(prob = "prob_morph", pred = "pred_morph")
)

required_cols <- c("time_to_event", "true_label",
                   "prob_all", "prob_clin", "prob_morph",
                   "pred_all", "pred_clin", "pred_morph")

column_check <- map_dfr(names(all_datasets), function(dataset_name) {
  tibble(Dataset  = dataset_name,
         Variable = required_cols,
         Exists   = required_cols %in% names(all_datasets[[dataset_name]]))
})
print(column_check, n = Inf)
if (any(!column_check$Exists)) stop("Some required columns are missing. Check column_check.")

performance_df <- map_dfr(names(all_datasets), function(dataset_name) {
  data_sub <- all_datasets[[dataset_name]]
  map_dfr(names(models_list), function(model_name) {
    model_cols <- models_list[[model_name]]
    calculate_performance(
      data     = data_sub,
      prob_col = unname(model_cols$prob),
      pred_col = unname(model_cols$pred)
    ) %>%
      mutate(Dataset = dataset_name, Model = model_name, .before = 1)
  })
})

print(performance_df, n = Inf, width = Inf)

performance_vertical <- performance_df %>%
  pivot_longer(
    cols = c(C_index, Sensitivity, Specificity, PPV, F1, F10, AUROC, PRAUC),
    names_to = "Performance", values_to = "Value"
  ) %>%
  mutate(
    Performance = factor(Performance,
                         levels = c("C_index","Sensitivity","Specificity","PPV","F1","F10","AUROC","PRAUC"),
                         labels = c("C-index","Sensitivity","Specificity","PPV","F1","F10","AUROC","PRAUC"))
  ) %>%
  arrange(Dataset, Model, Performance) %>%
  select(Dataset, Model, Performance, Value, N, Events)

print(performance_vertical, n = Inf)
write.csv(performance_vertical,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Performance_all_datasets_vertical.csv",
          row.names = FALSE)

# ── Bootstrap 95% CI for key subgroups ───────────────────────

data_set <- list(
  subject_preds_aml          = subject_preds_aml,
  subject_preds_mds          = subject_preds_mds,
  matched_data               = matched_data,
  subject_preds_test_under50 = subject_preds_test_under50,
  subject_preds_test_50plus  = subject_preds_test_50plus
)

set.seed(123)

df_performance <- map_dfr(names(data_set), function(nm) {
  result <- calculate_metrics_CI(data_set[[nm]], B = 2000)
  result$Dataset <- nm
  result
}) %>% select(Dataset, Metric, Estimate, Lower_95CI, Upper_95CI)

df_performance_wide <- df_performance %>%
  mutate(Result = sprintf("%.2f (%.2f–%.2f)", Estimate, Lower_95CI, Upper_95CI)) %>%
  select(Metric, Dataset, Result) %>%
  pivot_wider(names_from = Dataset, values_from = Result) %>%
  mutate(Metric = factor(Metric,
                         levels = c("C_index","Sensitivity","Specificity","PPV","F1","F10","AUROC","PRAUC"))) %>%
  arrange(Metric) %>%
  mutate(Metric = as.character(Metric))

df_performance_wide
write.csv(df_performance_wide,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Performance_subgroups_95CI.csv",
          row.names = FALSE)
