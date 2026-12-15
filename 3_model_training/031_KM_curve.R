# ============================================================
# Script 031 — 031_KM_curve.R
# ============================================================
# Description: Produces Kaplan-Meier cumulative incidence plots for
#   sample-level and patient-level data, stratified by model prediction
#   (positive vs negative). Fits Cox proportional hazards models and
#   extracts hazard ratios with 95% CIs.
#
# Inputs:
#   - xgb_cox_celltype_test_predictions.csv : model predictions
#   - whole_train_val_test.csv              : clinical data with survival times
#
# Outputs:
#   - Culm_survival_plot_09122026.png          : sample-level KM plot
#   - cox_result_sample_level.csv              : Cox HR results (sample-level)
#   - Culm_survival_plot_Patientlevel_13122026.png : patient-level KM plot
#   - cox_result_patient_level.csv             : Cox HR results (patient-level)
#
# Usage:
#   Rscript 031_KM_curve.R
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
library(gridExtra)
library(grid)

# ── Load data ────────────────────────────────────────────────

subject_preds <- read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv")
df <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")

subject_preds <- subject_preds %>%
  left_join(
    df %>% select(year, album_id, time, time_to_event, henkilotunnus),
    by = c("year", "album_id")
  )

subject_preds$time_year <- subject_preds$time_to_event / 365

# ── Sample-level cumulative incidence ────────────────────────

subject_preds <- subject_preds %>%
  mutate(
    risk_group = factor(
      case_when(
        pred == 1 ~ "Positive prediction",
        pred == 0 ~ "Negative Prediction"
      ),
      levels = c("Positive prediction", "Negative Prediction")
    )
  )
table(subject_preds$risk_group)

subject_preds <- subject_preds %>%
  filter(!is.na(true_label), !is.na(risk_group), !is.na(time_year)) %>%
  mutate(
    true_label = as.numeric(true_label),
    time_year  = as.numeric(time_year),
    risk_group = as.factor(risk_group)
  )

fit <- survfit(Surv(time_year, true_label) ~ risk_group, data = subject_preds)

cul <- ggsurvplot(
  fit,
  fun = "event",
  pval = TRUE,
  pval.method = TRUE,
  pval.coord = c(0.5, 0.27),
  risk.table = TRUE,
  xlim = c(0, 5),
  break.time.by = 1,
  xlab = "Time (years)",
  ylab = "Cumulative incidence",
  legend.title = "Prediction Group",
  legend.labs = c("Positive Prediction", "Negative Prediction"),
  palette = c("#80cdc1", "#018571"),
  risk.table.height = 0.25,
  risk.table.y.text.col = TRUE,
  risk.table.y.text = FALSE,
  risk.table.pos = "out",
  surv.scale = "percent",
  break.x.by = 1,
  fontsize = 4,
  conf.int = TRUE,
  surv.median.line = "hv",
  tables.theme = theme_cleantable()
)
cul$plot  <- cul$plot  + guides(color = guide_legend(ncol = 2))
cul$table <- cul$table + guides(colour = "none")
cul <- cul$plot / cul$table + plot_layout(heights = c(5, 2))
cul

ggsave(
  "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Culm_survival_plot_09122026.png",
  plot = cul, dpi = 600, width = 6, height = 5, units = "in"
)

table(subject_preds$risk_group)

fits <- coxph(Surv(time_year, true_label) ~ risk_group, data = subject_preds)
summary(fits)
c_index <- survConcordance(Surv(time_to_event, true_label) ~ prob, data = subject_preds)
c_index$concordance

df_cox <- subject_preds %>%
  filter(!is.na(time_year), !is.na(true_label), !is.na(risk_group)) %>%
  mutate(
    true_label = as.numeric(true_label),
    risk_group = factor(risk_group, levels = c("Negative Prediction", "Positive prediction"))
  )

fit_cox <- coxph(Surv(time_year, true_label) ~ risk_group, data = df_cox)

cox_result <- tidy(fit_cox, exponentiate = TRUE, conf.int = TRUE) %>%
  select(term, estimate, conf.low, conf.high, p.value) %>%
  rename(HR = estimate, CI_lower = conf.low, CI_upper = conf.high, P_value = p.value)

print(cox_result)
write_csv(cox_result, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/cox_result_sample_level.csv")

# ── Patient-level cumulative incidence ────────────────────────

subject_preds <- subject_preds %>%
  filter(is.na(henkilotunnus)) %>%
  bind_rows(
    subject_preds %>%
      filter(!is.na(henkilotunnus)) %>%
      group_by(henkilotunnus) %>%
      slice_max(order_by = time_to_event, n = 1, with_ties = FALSE, na_rm = FALSE) %>%
      ungroup()
  )

subject_preds <- subject_preds %>%
  mutate(
    risk_group = factor(
      case_when(
        pred == 1 ~ "Positive prediction",
        pred == 0 ~ "Negative Prediction"
      ),
      levels = c("Positive prediction", "Negative Prediction")
    )
  )
table(subject_preds$risk_group)

subject_preds <- subject_preds %>%
  filter(!is.na(true_label), !is.na(risk_group), !is.na(time_year)) %>%
  mutate(
    true_label = as.numeric(true_label),
    time_year  = as.numeric(time_year),
    risk_group = as.factor(risk_group)
  )

fit <- survfit(Surv(time_year, true_label) ~ risk_group, data = subject_preds)

cul <- ggsurvplot(
  fit,
  fun = "event",
  pval = TRUE,
  pval.method = TRUE,
  pval.coord = c(0.5, 0.27),
  risk.table = TRUE,
  xlim = c(0, 5),
  break.time.by = 1,
  xlab = "Time (years)",
  ylab = "Cumulative incidence",
  legend.title = "Prediction Group",
  legend.labs = c("Positive Prediction", "Negative Prediction"),
  palette = c("#80cdc1", "#018571"),
  risk.table.height = 0.25,
  risk.table.y.text.col = TRUE,
  risk.table.y.text = FALSE,
  risk.table.pos = "out",
  surv.scale = "percent",
  break.x.by = 1,
  fontsize = 4,
  conf.int = TRUE,
  surv.median.line = "hv",
  tables.theme = theme_cleantable()
)
cul$plot  <- cul$plot  + guides(color = guide_legend(ncol = 2))
cul$table <- cul$table + guides(colour = "none")
cul <- cul$plot / cul$table + plot_layout(heights = c(5, 2))
cul

ggsave(
  "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Culm_survival_plot_Patientlevel_13122026.png",
  plot = cul, dpi = 600, width = 6, height = 5, units = "in"
)

df_cox <- subject_preds %>%
  filter(!is.na(time_year), !is.na(true_label), !is.na(risk_group)) %>%
  mutate(
    true_label = as.numeric(true_label),
    risk_group = factor(risk_group, levels = c("Negative Prediction", "Positive prediction"))
  )

fit_cox <- coxph(Surv(time_year, true_label) ~ risk_group, data = df_cox)

cox_result <- tidy(fit_cox, exponentiate = TRUE, conf.int = TRUE) %>%
  select(term, estimate, conf.low, conf.high, p.value) %>%
  rename(HR = estimate, CI_lower = conf.low, CI_upper = conf.high, P_value = p.value)

print(cox_result)
write_csv(cox_result, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/cox_result_patient_level.csv")
