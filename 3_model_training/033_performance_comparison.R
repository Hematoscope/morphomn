# ============================================================
# 033 — 033_performance_comparison.R
# ============================================================
# Description: Computes test-set performance metrics (sensitivity,
#   specificity, precision, accuracy, F1, F10, AUROC, PRAUC) with
#   stratified bootstrap 95% CIs for the all-feature, clinical, and
#   morphology XGBoost-Cox models. Performs pairwise model comparisons
#   with paired bootstrap permutation tests and Holm correction.
#
# Inputs:
#   - results/xgboost_cox/xgb_cox_celltype_test_predictions.csv
#   - results/xgboost_cox/xgb_cox_celltype_morphology_test_predictions.csv
#   - results/xgboost_cox/xgb_cox_celltype_clinical_test_predictions.csv
#
# Outputs:
#   - results/Model_performance_95CI.csv
#   - results/Model_comparison.csv
#
# Usage:
#   Rscript 033_performance_comparison.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(pROC)
library(PRROC)
library(tibble)

all<-read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv")
morphology<-read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_morphology_test_predictions.csv")
clinical<-read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_clinical_test_predictions.csv")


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

# ── Prepare data ─────────────────────────────────────────────

required_cols <- c(
  "true_label",
  "pred_all", "prob_all",
  "pred_clin", "prob_clin",
  "pred_morph", "prob_morph"
)

df <- test_prob[, required_cols]

# Use the same complete subjects for all three models
df <- df[complete.cases(df), ]

# Convert outcome to integer
df$true_label <- as.integer(as.character(df$true_label))

if (!all(df$true_label %in% c(0, 1))) {
  stop("true_label must be coded as 0 and 1.")
}

if (length(unique(df$true_label)) != 2) {
  stop("Both positive and negative subjects are required.")
}

# Check prediction coding
pred_cols <- c("pred_all", "pred_clin", "pred_morph")

for (col in pred_cols) {
  
  df[[col]] <- as.integer(as.character(df[[col]]))
  
  if (!all(df[[col]] %in% c(0, 1))) {
    stop(paste(col, "must be coded as 0 and 1."))
  }
}

# Check continuous Cox risk scores
score_cols <- c("prob_all", "prob_clin", "prob_morph")

for (col in score_cols) {
  
  if (!is.numeric(df[[col]]) ||
      any(!is.finite(df[[col]]))) {
    stop(paste(col, "must contain finite numeric scores."))
  }
}


# ── Performance metrics function ──────────────────────────────

calculate_metrics <- function(y, pred, score) {
  
  TP <- sum(y == 1 & pred == 1)
  TN <- sum(y == 0 & pred == 0)
  FP <- sum(y == 0 & pred == 1)
  FN <- sum(y == 1 & pred == 0)
  
  # Sensitivity
  sensitivity <- TP / (TP + FN)
  
  # Specificity
  specificity <- TN / (TN + FP)
  
  # Precision
  precision <- ifelse(
    TP + FP == 0,
    NA,
    TP / (TP + FP)
  )
  
  # Accuracy
  accuracy <- (TP + TN) / length(y)
  
  # F1 score
  F1 <- ifelse(
    2 * TP + FP + FN == 0,
    NA,
    2 * TP / (2 * TP + FP + FN)
  )
  
  # F10 score (beta squared = 10)
  F10 <- ifelse(
    11 * TP + FP + 10 * FN == 0,
    NA,
    11 * TP / (11 * TP + FP + 10 * FN)
  )
  
  # AUROC using continuous Cox risk scores
  AUROC <- as.numeric(
    pROC::auc(
      pROC::roc(
        y,
        score,
        levels = c(0, 1),
        direction = "<",
        quiet = TRUE
      )
    )
  )
  
  # PRAUC using continuous Cox risk scores
  PRAUC <- PRROC::pr.curve(
    scores.class0 = score[y == 1],
    scores.class1 = score[y == 0],
    curve = FALSE
  )$auc.integral
  
  return(c(
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    Accuracy = accuracy,
    F1 = F1,
    F10 = F10,
    AUROC = AUROC,
    PRAUC = PRAUC
  ))
}



# ── Bootstrap 95% CI ──────────────────────────────────────────

calculate_bootstrap_ci <- function(
    df,
    pred_col,
    score_col,
    n_boot = 2000,
    seed = 123
) {
  
  y <- df$true_label
  pred <- df[[pred_col]]
  score <- df[[score_col]]
  
  # Original performance estimates
  point_est <- calculate_metrics(
    y = y,
    pred = pred,
    score = score
  )
  
  # Stratified bootstrap
  pos_idx <- which(y == 1)
  neg_idx <- which(y == 0)
  
  set.seed(seed)
  
  boot_results <- replicate(n_boot, {
    
    # Resample positive and negative subjects separately
    idx <- c(
      sample(pos_idx, length(pos_idx), replace = TRUE),
      sample(neg_idx, length(neg_idx), replace = TRUE)
    )
    
    calculate_metrics(
      y = y[idx],
      pred = pred[idx],
      score = score[idx]
    )
  })
  
  # Calculate percentile 95% CI
  ci <- t(
    apply(boot_results, 1, function(x) {
      
      quantile(
        x,
        probs = c(0.025, 0.975),
        na.rm = TRUE,
        names = FALSE
      )
      
    })
  )
  
  result <- data.frame(
    Metric = names(point_est),
    Estimate = as.numeric(point_est),
    Lower95CI = ci[, 1],
    Upper95CI = ci[, 2]
  )
  
  return(result)
}


# ── Evaluate all-feature model ────────────────────────────────

res_all <- calculate_bootstrap_ci(
  df = df,
  pred_col = "pred_all",
  score_col = "prob_all",
  n_boot = 2000,
  seed = 123
)

res_all$Model <- "All-feature"


# ── Evaluate clinical model ───────────────────────────────────

res_clin <- calculate_bootstrap_ci(
  df = df,
  pred_col = "pred_clin",
  score_col = "prob_clin",
  n_boot = 2000,
  seed = 123
)

res_clin$Model <- "Clinical"


# ── Evaluate morphology model ─────────────────────────────────

res_morph <- calculate_bootstrap_ci(
  df = df,
  pred_col = "pred_morph",
  score_col = "prob_morph",
  n_boot = 2000,
  seed = 123
)

res_morph$Model <- "Morphology"


# ── Combine results ───────────────────────────────────────────

performance_df <- rbind(
  res_all,
  res_clin,
  res_morph
)

performance_df <- performance_df[
  ,
  c(
    "Model",
    "Metric",
    "Estimate",
    "Lower95CI",
    "Upper95CI"
  )
]


# ── Format results for publication ────────────────────────────

performance_df$Result <- sprintf(
  "%.3f (%.3f–%.3f)",
  performance_df$Estimate,
  performance_df$Lower95CI,
  performance_df$Upper95CI
)

# Long format
performance_df


# ── Wide format for manuscript table ──────────────────────────

performance_wide <- reshape(
  performance_df[, c("Model", "Metric", "Result")],
  idvar = "Metric",
  timevar = "Model",
  direction = "wide"
)

colnames(performance_wide) <- sub(
  "^Result\\.",
  "",
  colnames(performance_wide)
)

performance_wide
write_csv(performance_wide,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Model_performance_95CI.csv")
# ── Statistical model comparison ─────────────────────────────

# ── Paired bootstrap comparison function ──────────────────────

compare_models_bootstrap <- function(
    df,
    pred_A,
    score_A,
    pred_B,
    score_B,
    model_A,
    model_B,
    n_boot = 5000,
    seed = 123
) {
  
  y <- df$true_label
  
  # Predictions and scores
  predA <- df[[pred_A]]
  scoreA <- df[[score_A]]
  
  predB <- df[[pred_B]]
  scoreB <- df[[score_B]]
  
  # Original performance
  metrics_A <- calculate_metrics(
    y, predA, scoreA
  )
  
  metrics_B <- calculate_metrics(
    y, predB, scoreB
  )
  
  # Observed difference: A - B
  observed_diff <- metrics_A - metrics_B
  
  # Stratified paired bootstrap
  pos_idx <- which(y == 1)
  neg_idx <- which(y == 0)
  
  set.seed(seed)
  
  boot_diff <- replicate(n_boot, {
    
    # Same subjects sampled for both models
    idx <- c(
      sample(pos_idx, length(pos_idx), replace = TRUE),
      sample(neg_idx, length(neg_idx), replace = TRUE)
    )
    
    # Model A
    boot_A <- calculate_metrics(
      y[idx],
      predA[idx],
      scoreA[idx]
    )
    
    # Model B
    boot_B <- calculate_metrics(
      y[idx],
      predB[idx],
      scoreB[idx]
    )
    
    # Paired difference
    boot_A - boot_B
    
  })
  
  # Calculate 95% CI and bootstrap p-value
  results <- lapply(seq_along(observed_diff), function(i) {
    
    x <- boot_diff[i, ]
    
    # Remove undefined bootstrap estimates
    x <- x[is.finite(x)]
    
    if (length(x) < 100) {
      return(data.frame(
        Metric = names(observed_diff)[i],
        Model_A = model_A,
        Model_B = model_B,
        Difference = observed_diff[i],
        Lower95CI = NA_real_,
        Upper95CI = NA_real_,
        P_value = NA_real_,
        N_boot_valid = length(x)
      ))
    }
    
    # Percentile bootstrap 95% CI
    ci <- quantile(
      x,
      probs = c(0.025, 0.975),
      names = FALSE
    )
    
    # Two-sided null-centered bootstrap p-value
    centered_diff <- x - mean(x)
    
    p_value <- (
      sum(abs(centered_diff) >= abs(observed_diff[i])) + 1
    ) / (length(x) + 1)
    
    data.frame(
      Metric = names(observed_diff)[i],
      Model_A = model_A,
      Model_B = model_B,
      Difference = observed_diff[i],
      Lower95CI = ci[1],
      Upper95CI = ci[2],
      P_value = p_value,
      N_boot_valid = length(x)
    )
    
  })
  
  do.call(rbind, results)
}

# ── All-feature vs clinical ───────────────────────────────────

comp_all_clin <- compare_models_bootstrap(
  df = df,
  pred_A = "pred_all",
  score_A = "prob_all",
  pred_B = "pred_clin",
  score_B = "prob_clin",
  model_A = "All-feature",
  model_B = "Clinical",
  n_boot = 5000,
  seed = 123
)


# ── All-feature vs morphology ─────────────────────────────────

comp_all_morph <- compare_models_bootstrap(
  df = df,
  pred_A = "pred_all",
  score_A = "prob_all",
  pred_B = "pred_morph",
  score_B = "prob_morph",
  model_A = "All-feature",
  model_B = "Morphology",
  n_boot = 5000,
  seed = 123
)


# ── Clinical vs morphology ────────────────────────────────────

comp_clin_morph <- compare_models_bootstrap(
  df = df,
  pred_A = "pred_clin",
  score_A = "prob_clin",
  pred_B = "pred_morph",
  score_B = "prob_morph",
  model_A = "Clinical",
  model_B = "Morphology",
  n_boot = 5000,
  seed = 123
)


# ── Combine all comparisons ───────────────────────────────────

comparison_df <- rbind(
  comp_all_clin,
  comp_all_morph,
  comp_clin_morph
)


# ── Multiple comparison correction (Holm) ─────────────────────

# Holm correction across the three pairwise comparisons
# separately for each performance metric

comparison_df$P_adjusted <- ave(
  comparison_df$P_value,
  comparison_df$Metric,
  FUN = function(x) {
    p.adjust(x, method = "holm")
  }
)


# ── Add statistical significance ──────────────────────────────

comparison_df$Significance <- ifelse(
  is.na(comparison_df$P_adjusted), NA,
  ifelse(comparison_df$P_adjusted < 0.001, "***",
         ifelse(comparison_df$P_adjusted < 0.01, "**",
                ifelse(comparison_df$P_adjusted < 0.05, "*", "NS")))
)


# ── Format results ────────────────────────────────────────────

comparison_df$Difference_95CI <- sprintf(
  "%.3f (%.3f–%.3f)",
  comparison_df$Difference,
  comparison_df$Lower95CI,
  comparison_df$Upper95CI
)

comparison_df$P_value <- signif(
  comparison_df$P_value, 3
)

comparison_df$P_adjusted <- signif(
  comparison_df$P_adjusted, 3
)

# ── Final comparison table ────────────────────────────────────

comparison_final <- comparison_df[
  ,
  c(
    "Metric",
    "Model_A",
    "Model_B",
    "Difference_95CI",
    "P_value",
    "P_adjusted",
    "Significance",
    "N_boot_valid"
  )
]

comparison_final
write_csv(comparison_final,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Model_comparison.csv")

