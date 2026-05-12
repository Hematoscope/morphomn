# ---------------------------------------------------------------------------
# 21. Kaplan-Meier cumulative-incidence curves for predicted risk groups
#
# Inputs:  subject_preds_testset.csv (subject-level predictions and survival)
# Outputs: cumulative incidence KM plot (PNG) and Cox/C-index summaries
# ---------------------------------------------------------------------------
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


subject_preds<-read_csv("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/subject_preds_testset.csv")

# Convert days to years for plotting
subject_preds$time_year <- subject_preds$time_to_event / 365

#####################################
#Cumulative incidence plot
####################################

# Create risk groups based on predicted probability
subject_preds$risk_group <- factor(
  ifelse(subject_preds$prob_all > 0.5, "Positive Prediction", "Negative Prediction"),
  levels = c("Positive Prediction", "Negative Prediction")   # specify the order
)



# -------------------------------
# 2. Fit KM survival curve
# -------------------------------

fit <- survfit(Surv(time_year, event) ~ risk_group, data = subject_preds)

subject_preds$risk_group <- factor(subject_preds$risk_group, levels = c("Negative Prediction", "Positive Prediction"))
fits <- coxph(Surv(time_year, event) ~ risk_group, data = subject_preds)
summary(fits)
summary(fits)$coefficients
summary(fits)$conf.int
exp(coef(fits))                  # HR
exp(confint(fits))
c_index <- survConcordance(Surv(time_to_event, event) ~ prob_all, data = subject_preds)

c_index$concordance
# -------------------------------
# 3. Plot KM with customization
# -------------------------------

cul<-ggsurvplot(
  fit,
  fun = "event",               # cumulative incidence
  pval = TRUE,
  pval.method = TRUE,
  pval.coord = c(0.5, 0.27),  # (x, y) position,
  risk.table = TRUE,           # show risk table
  xlim = c(0, 5),              # limit x-axis to 5 years
  break.time.by = 1,           # x-axis ticks every 1 year
  xlab = "Time (years)",
  ylab = "Cumulative incidence",
  #title = "Kaplan–Meier Cumulative Incidence by Predicted Group",
  #subtitle = "Predicted High vs Low Risk",
  legend.title = "Prediction Group",
  legend.labs = c("Positive Prediction", "Negative Prediction"),
  palette = c("#80cdc1", "#018571"),  # custom colors
  risk.table.height = 0.25,    # height of risk table
  risk.table.y.text.col = TRUE, # color labels
  risk.table.y.text = FALSE,   # do not rotate text
  fontsize = 4,                # adjust font size
  conf.int = TRUE,             # show confidence interval
  surv.median.line = "hv",     # horizontal/vertical median line
  tables.theme = theme_cleantable()  # clean theme for risk table
)
cul
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Culm_survival_plot_April.png", plot = cul, 
       dpi=600, width = 6, height = 5, units = "in")



cox_all   <- coxph(Surv(time_year, event) ~ pred_all, data = subject_preds)
cox_clin  <- coxph(Surv(time_year, event) ~ pred_clin, data = subject_preds)
cox_morph <- coxph(Surv(time_year, event) ~ pred_morph, data = subject_preds)

summary(cox_all)
summary(cox_clin)
summary(cox_morph)

c_index <- survConcordance(Surv(time_to_event, event) ~ prob_all, data = subject_preds)
c_index2 <- survConcordance(Surv(time_to_event, event) ~ prob_clin, data = subject_preds)
c_index3 <- survConcordance(Surv(time_to_event, event) ~ prob_morph, data = subject_preds)
#