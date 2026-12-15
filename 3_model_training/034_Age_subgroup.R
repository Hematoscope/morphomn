# ============================================================
# 034 — 034_Age_subgroup.R
# ============================================================
# Description: Performs age-stratified performance analysis (<50 vs >=50
#   years) for the all-feature XGBoost-Cox model. Computes confusion matrices,
#   CM heatmaps, C-index, AUROC, and PRAUC per age group and saves results.
#
# Inputs:
#   - add_preleukemia_status.csv           : augmented preleukemia labels + set assignments
#   - xgb_cox_celltype_test_predictions.csv : all-feature model predictions
#
# Outputs:
#   - screening_metrics_by_age_50cutoff_27112026.csv
#   - screening_performance_by_age_50cutoff_27112026.png
#   - Confusion Matrix of Clinical-feature Model_Age >=50_27112026.png
#   - Clinical-feature Model_performance_Age >=50_27112026.csv
#   - age_subgroup_performance_metrics.csv
#   - Performance_subject_preds_test_by_age.csv
#   - Performance_subject_preds_test_by_age_wide.csv
#
# Usage:
#   Rscript 034_Age_subgroup.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(pROC)
library(PRROC)
library(purrr)
library(patchwork)
library(tibble)

# ── Load data ────────────────────────────────────────────────

subject_preds_test <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/add_preleukemia_status.csv") %>%
  filter(set == "test")

all <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv")

subject_preds_test <- subject_preds_test %>%
  left_join(all %>% select(year, album_id, pred, true_label, prob), by = c("year", "album_id")) %>%
  rename(pred_all = pred)

# ── Define age groups ─────────────────────────────────────────

subject_preds_test <- subject_preds_test %>%
  mutate(age_group = ifelse(age < 50, "<50", ">=50"))
table(subject_preds_test$age_group)

# ── Confusion matrix counts and derived metrics ───────────────

metrics_by_age <- subject_preds_test %>%
  group_by(age_group) %>%
  summarise(
    n  = n(),
    TP = sum(pred_all == 1 & true_label == 1),
    FP = sum(pred_all == 1 & true_label == 0),
    FN = sum(pred_all == 0 & true_label == 1),
    TN = sum(pred_all == 0 & true_label == 0),
    .groups = "drop"
  ) %>%
  rowwise() %>%
  mutate(
    Sensitivity = ifelse((TP + FN) > 0, TP / (TP + FN), NA),
    Specificity = ifelse((TN + FP) > 0, TN / (TN + FP), NA),
    Accuracy    = ifelse((TP + TN + FP + FN) > 0, (TP + TN) / (TP + TN + FP + FN), NA),
    PPV         = ifelse((TP + FP) > 0, TP / (TP + FP), NA),
    F1          = ifelse((PPV + Sensitivity) > 0, 2 * (PPV * Sensitivity) / (PPV + Sensitivity), NA),
    F10         = ifelse((PPV + Sensitivity) > 0, (1 + 10^2) * (PPV * Sensitivity) / ((10^2 * PPV) + Sensitivity), NA),
    Prevalence  = (TP + FN) / n
  ) %>%
  ungroup()

metrics_by_age <- metrics_by_age %>%
  rowwise() %>%
  mutate(
    PPV_CI  = list(prop.test(TP, TP + FP)$conf.int),
    Sens_CI = list(prop.test(TP, TP + FN)$conf.int)
  ) %>%
  unnest_wider(PPV_CI, names_sep = "_") %>%
  rename(PPV_lower = PPV_CI_1, PPV_upper = PPV_CI_2) %>%
  unnest_wider(Sens_CI, names_sep = "_") %>%
  rename(Sens_lower = Sens_CI_1, Sens_upper = Sens_CI_2) %>%
  ungroup()

auc_by_age <- subject_preds_test %>%
  group_by(age_group) %>%
  summarise(
    ROC_AUC = ifelse(length(unique(true_label)) > 1,
                     as.numeric(auc(roc(true_label, pred_all))), NA),
    PR_AUC  = ifelse(length(unique(true_label)) > 1,
                     pr.curve(scores.class0 = pred_all[true_label == 1],
                              scores.class1 = pred_all[true_label == 0],
                              curve = FALSE)$auc.integral, NA),
    .groups = "drop"
  )

metrics_by_age <- metrics_by_age %>%
  left_join(auc_by_age, by = "age_group")

write.csv(metrics_by_age,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/screening_metrics_by_age_50cutoff_27112026.csv",
          row.names = FALSE)

# ── Bar chart: Prevalence / PPV / Sensitivity by age ─────────

performance_long <- metrics_by_age %>%
  select(age_group, Prevalence, PPV, PPV_lower, PPV_upper, Sensitivity, Sens_lower, Sens_upper) %>%
  pivot_longer(cols = c(Prevalence, PPV, Sensitivity), names_to = "Metric", values_to = "Value") %>%
  mutate(
    lower  = case_when(Metric == "PPV" ~ PPV_lower, Metric == "Sensitivity" ~ Sens_lower, TRUE ~ NA_real_),
    upper  = case_when(Metric == "PPV" ~ PPV_upper, Metric == "Sensitivity" ~ Sens_upper, TRUE ~ NA_real_),
    Metric = factor(Metric, levels = c("Prevalence", "PPV", "Sensitivity"))
  )

png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/screening_performance_by_age_50cutoff_27112026.png",
    width = 1600, height = 1200, res = 150)
ggplot(performance_long, aes(x = age_group, y = Value, fill = Metric)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_errorbar(aes(ymin = lower, ymax = upper),
                position = position_dodge(width = 0.8), width = 0.2, na.rm = TRUE) +
  geom_text(aes(label = sprintf("%.2f", Value),
                y = case_when(Metric == "Prevalence" ~ Value + 0.02,
                              Metric == "PPV" ~ Value + 0.15,
                              Metric == "Sensitivity" ~ Value + 0.25)),
            position = position_dodge(width = 0.8), vjust = 0) +
  ylim(0, 1.1) +
  labs(title = "Screening Tool Performance by Age Group (<50 vs >=50)",
       y = "Metric Value", x = "Age Group") +
  theme_minimal()
dev.off()

# ── Confusion matrix heatmap for age >=50 ────────────────────

get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (!(r %in% rownames(tab)) || !(c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

subject_preds_50plus <- subject_preds_test %>% filter(age_group == ">=50")
cm <- table(True = subject_preds_50plus$true_label, Pred = subject_preds_50plus$pred_all)
TP <- get_count(cm, "1", "1"); TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1"); FN <- get_count(cm, "1", "0")
total <- TP + TN + FP + FN
accuracy    <- if (total > 0)  (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
beta2 <- 10
F1  <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
F10 <- if (!is.na(precision) && !is.na(recall) && (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else NA

cm_percent <- as.data.frame(cm) %>%
  setNames(c("True", "Pred", "Freq")) %>%
  group_by(True) %>%
  mutate(Percent = round(Freq / sum(Freq) * 100, 1)) %>%
  ungroup() %>%
  mutate(text_color = ifelse(Percent >= 50, "white", "black"))

heatmap_plot_cli <- ggplot(cm_percent, aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white", width = 0.97, height = 0.97) +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)), color = cm_percent$text_color, size = 6) +
  scale_color_identity() +
  scale_fill_gradient(low = "white", high = "#1f77b4") +
  coord_fixed() +
  labs(title = " Clinical features in Age >=50", x = "Predicted Label", y = "True Label", fill = "%") +
  theme_minimal(base_size = 18) +
  theme(panel.grid = element_blank())
heatmap_plot_cli

ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Clinical-feature Model_Age >=50_27112026.png",
       heatmap_plot_cli, width = 8, height = 6, dpi = 600)

metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1", "F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1, F10), 2)
)
write_csv(metrics_df, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinical-feature Model_performance_Age >=50_27112026.csv")

png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinical-feature Model_performance (Age >=50)_27112026.png",
    width = 1200, height = 600, res = 150)
table_grob <- tableGrob(metrics_df)
grid.newpage()
grid.draw(arrangeGrob(
  textGrob("Clinical-feature Model_performance (Age >=50)", gp = gpar(fontsize = 16, fontface = "bold")),
  table_grob, ncol = 1, heights = c(0.1, 0.9)
))
dev.off()

# ── C-index and AUROC by age group ───────────────────────────

df_eval <- subject_preds_test %>%
  filter(age_group %in% c("<50", ">=50"),
         !is.na(true_label), !is.na(pred_all), !is.na(prob), !is.na(time_to_event))

metrics_age <- df_eval %>%
  group_by(age_group) %>%
  group_modify(~ {
    df_sub <- .x
    fit_cindex <- survival::concordance(Surv(time_to_event, true_label) ~ pred_all, data = df_sub, reverse = TRUE)
    c_index    <- fit_cindex$concordance
    c_se       <- sqrt(fit_cindex$var)
    c_lower    <- max(0, c_index - 1.96 * c_se)
    c_upper    <- min(1, c_index + 1.96 * c_se)

    n_events    <- sum(df_sub$true_label == 1)
    n_nonevents <- sum(df_sub$true_label == 0)

    if (n_events > 0 && n_nonevents > 0) {
      roc_fit <- pROC::roc(response = df_sub$true_label, predictor = df_sub$prob, quiet = TRUE, direction = "<")
      auroc   <- as.numeric(pROC::auc(roc_fit))
      pr_fit  <- PRROC::pr.curve(scores.class0 = df_sub$prob[df_sub$true_label == 1],
                                  scores.class1 = df_sub$prob[df_sub$true_label == 0], curve = FALSE)
      prauc   <- pr_fit$auc.integral
    } else { auroc <- NA_real_; prauc <- NA_real_ }

    tibble(N = nrow(df_sub), N_events = n_events, N_nonevents = n_nonevents,
           C_index = c_index, C_index_lower = c_lower, C_index_upper = c_upper,
           AUROC = auroc, PRAUC = prauc)
  }) %>%
  ungroup() %>%
  mutate(across(c(C_index, C_index_lower, C_index_upper, AUROC, PRAUC), ~ round(.x, 3)),
         C_index_95CI = sprintf("%.3f (%.3f–%.3f)", C_index, C_index_lower, C_index_upper))

metrics_age
write.csv(metrics_age,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/age_subgroup_performance_metrics.csv",
          row.names = FALSE)

# ── Full performance function and results ─────────────────────

calculate_performance <- function(data, prob_col = "prob", pred_col = "pred_all",
                                  time_col = "time_to_event", event_col = "true_label") {
  df <- data %>%
    select(all_of(time_col), all_of(event_col), all_of(prob_col), all_of(pred_col)) %>%
    rename(time = all_of(time_col), true_label = all_of(event_col),
           score = all_of(prob_col), predicted = all_of(pred_col)) %>%
    filter(!is.na(time), !is.na(true_label), !is.na(score), !is.na(predicted),
           is.finite(time), is.finite(score), time >= 0)
  if (!all(df$true_label %in% c(0, 1))) stop("true_label must be coded as 0 and 1.")
  if (!all(df$predicted  %in% c(0, 1))) stop("pred_all must contain only 0 and 1.")

  c_index <- tryCatch(
    survival::concordance(Surv(time, true_label) ~ score, data = df, reverse = TRUE)$concordance,
    error = function(e) NA_real_
  )
  TP <- sum(df$predicted == 1 & df$true_label == 1)
  TN <- sum(df$predicted == 0 & df$true_label == 0)
  FP <- sum(df$predicted == 1 & df$true_label == 0)
  FN <- sum(df$predicted == 0 & df$true_label == 1)

  sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA_real_
  specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA_real_
  ppv         <- if ((TP + FP) > 0) TP / (TP + FP) else NA_real_
  F1  <- if (!is.na(ppv) && !is.na(sensitivity) && (ppv + sensitivity) > 0) 2 * ppv * sensitivity / (ppv + sensitivity) else NA_real_
  beta <- 10
  F10 <- if (!is.na(ppv) && !is.na(sensitivity) && (beta^2 * ppv + sensitivity) > 0) {
    (1 + beta^2) * ppv * sensitivity / (beta^2 * ppv + sensitivity)
  } else NA_real_

  auroc <- tryCatch({
    if (length(unique(df$true_label)) < 2) NA_real_
    else as.numeric(pROC::auc(pROC::roc(df$true_label, df$score, levels = c(0,1), direction = "<", quiet = TRUE)))
  }, error = function(e) NA_real_)

  prauc <- tryCatch({
    if (length(unique(df$true_label)) < 2) NA_real_
    else PRROC::pr.curve(scores.class0 = df$score[df$true_label == 1],
                         scores.class1 = df$score[df$true_label == 0], curve = FALSE)$auc.integral
  }, error = function(e) NA_real_)

  tibble(N = nrow(df), Events = sum(df$true_label == 1), C_index = c_index,
         Sensitivity = sensitivity, Specificity = specificity, PPV = ppv,
         F1 = F1, F10 = F10, AUROC = auroc, PRAUC = prauc)
}

subject_preds_test_under50 <- subject_preds_test %>% filter(age_group == "<50")
subject_preds_test_50plus  <- subject_preds_test %>% filter(age_group == ">=50")

performance_under50 <- calculate_performance(subject_preds_test_under50) %>% mutate(Age_group = "<50",  .before = 1)
performance_50plus  <- calculate_performance(subject_preds_test_50plus)  %>% mutate(Age_group = ">=50", .before = 1)

performance_age <- bind_rows(performance_under50, performance_50plus) %>%
  mutate(across(c(C_index, Sensitivity, Specificity, PPV, F1, F10, AUROC, PRAUC), ~ round(.x, 2)))

performance_age_vertical <- performance_age %>%
  pivot_longer(cols = c(C_index, Sensitivity, Specificity, PPV, F1, F10, AUROC, PRAUC),
               names_to = "Performance", values_to = "Value") %>%
  mutate(Performance = factor(Performance,
                              levels = c("C_index","Sensitivity","Specificity","PPV","F1","F10","AUROC","PRAUC"),
                              labels = c("C-index","Sensitivity","Specificity","PPV","F1","F10","AUROC","PRAUC"))) %>%
  arrange(factor(Age_group, levels = c("<50", ">=50")), Performance) %>%
  select(Age_group, Performance, Value, N, Events)

print(performance_age_vertical, n = Inf, width = Inf)

write.csv(performance_age_vertical,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Performance_subject_preds_test_by_age.csv",
          row.names = FALSE)
write.csv(performance_age,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Performance_subject_preds_test_by_age_wide.csv",
          row.names = FALSE)
