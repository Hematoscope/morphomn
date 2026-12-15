# ============================================================
# Script 12 — 12_decision_curve_analysis.R
# ============================================================
# Description: Performs decision curve analysis (DCA) on the XGBoost-Cox
#   model test-set predictions. Calibrates the raw hazard score to a
#   probability using a Cox model on the training set, then runs DCA at
#   a 5-year horizon with both the calibrated probability and the raw
#   cut-off indicator.
#
# Inputs:
#   - whole_train_val_test.csv                     : clinical data with survival times
#   - xgb_cox_celltype_test_predictions.csv        : test-set model predictions
#   - xgb_cox_celltype_train_predictions.csv       : training-set predictions for calibration
#   - xgb_cox_celltype_results.csv                 : model results (threshold)
#
# Outputs:
#   - DCA plots displayed to screen (plot(dca_res))
#
# Usage:
#   Rscript 12_decision_curve_analysis.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(dcurves)
library(ggplot2)
library(patchwork)
library(survival)

# ── Load data ────────────────────────────────────────────────

df <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")

test <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv") %>%
  left_join(df %>% select(year, album_id, time, time_to_event, age), by = c("year", "album_id")) %>%
  mutate(age_group = ifelse(age < 50, "<50", ">=50"))

train <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_train_predictions.csv") %>%
  left_join(df %>% select(year, album_id, time, time_to_event, age), by = c("year", "album_id")) %>%
  mutate(age_group = ifelse(age < 50, "<50", ">=50"))

thres <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_results.csv")

# ── Calibrate Cox model on training set ──────────────────────

horizon_t <- 5

train$log_risk <- log(train$prob)
test$log_risk  <- log(test$prob)

cal_cox  <- coxph(Surv(time_to_event, true_label) ~ log_risk, data = train)
beta_cal <- coef(cal_cox)[["log_risk"]]
bh       <- basehaz(cal_cox, centered = FALSE)

get_s0_at_t <- function(bh_df, t_val) {
  idx <- max(which(bh_df$time <= t_val), na.rm = TRUE)
  if (is.infinite(idx) || length(idx) == 0) return(1.0)
  exp(-bh_df$hazard[idx])
}

s0_t <- get_s0_at_t(bh, horizon_t)

predict_event_prob <- function(log_risk_vec, s0, beta) {
  lp  <- beta * log_risk_vec
  s_t <- s0 ^ exp(lp)
  1 - s_t
}

test$event_prob_t <- predict_event_prob(test$log_risk, s0_t, beta_cal)
range(test$event_prob_t, na.rm = TRUE)

# ── DCA: calibrated probability ───────────────────────────────

dca_res <- dca(
  Surv(time_to_event, true_label) ~ event_prob_t,
  data       = test,
  time       = horizon_t * 365,
  thresholds = seq(0.01, 0.50, by = 0.01)
)

head(as.data.frame(dca_res))
plot(dca_res, smooth = TRUE)

# ── DCA: calibrated probability + raw cut-off indicator ──────

raw_cutoff <- 134480.7
test$high_risk_raw_cut <- as.integer(test$prob >= raw_cutoff)

dca_res <- dca(
  Surv(time_to_event, true_label) ~ event_prob_t + high_risk_raw_cut,
  data       = test,
  time       = horizon_t * 365,
  thresholds = seq(0.01, 0.50, by = 0.01)
)

plot(dca_res, smooth = TRUE)
