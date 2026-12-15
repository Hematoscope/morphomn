# ============================================================
# Script 5 — 5_baseline_table.R
# ============================================================
# Description: Builds and saves baseline characteristic tables stratified by
#   cohort, clinical group, and train/validation/test set. Also computes
#   median follow-up per group using the reverse Kaplan-Meier method and
#   saves the unnormalized clinical data for downstream analyses.
#
# Inputs:
#   - whole_train_val_test.csv                            : split clinical data
#   - clinical_data_combined_all_sites_with_image_data.rds : unnormalized data
#
# Outputs:
#   - unnormed_23112026.csv                  : unnormalized data for downstream use
#   - unnorm_tab_all_23112026.png/docx       : baseline table by cohort (all patients)
#   - unnorm_tab_all_control23112026.png/docx: baseline table by cohort (control only)
#   - unnorm_by_group_23112026.png/docx      : baseline table by clinical group
#   - unnorm_by_set_23112026.png/docx        : baseline table by split set
#
# Usage:
#   Rscript 5_baseline_table.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(gt)
library(xgboost)
library(survival)
library(Hmisc)
library(survivalROC)
library(caret)
library(survminer)
library(pROC)
library(MLmetrics)
library(SHAPforxgboost)
library(arrow)
library(officer)
library(gtsummary)

# ── Load data ────────────────────────────────────────────────

data  <- read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
data2 <- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")

data2 <- data2 %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))

clinical_features <- c("age","gender","hb","wbc","plt","mch","mchc","mcv","rdw","ba","eo","lym",
                       "metamyelo","mo","myelo","ne","band")

data <- data %>%
  select(-all_of(clinical_features)) %>%
  left_join(
    data2 %>% select(sample_id, all_of(clinical_features)),
    by = "sample_id"
  )

data$patient_id <- ifelse(data$cohort == 4, data$henkilotunnus, data$ID)

df_patient_count <- data %>%
  group_by(set) %>%
  summarise(n_patient = n_distinct(patient_id), .groups = "drop")
df_patient_count

# ── Cohort labels and clean columns ──────────────────────────

data$cohort <- factor(data$cohort,
                      levels = c(1, 2, 3, 4),
                      labels = c("Thailand", "MLL", "Croatia", "HUS"))
table(data$cohort)

data <- data %>%
  select(-matches("(proportion|median|range)$"))

write.csv(data, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unnormed_23112026.csv", row.names = FALSE)

# ── Median follow-up ──────────────────────────────────────────

data <- data %>%
  mutate(time_years = time_to_event / 365.25)

median_fu <- function(time, event) {
  event_rev <- 1 - event
  fit       <- survfit(Surv(time, event_rev) ~ 1)
  median    <- summary(fit)$table["median"]
  c(median = median, min = min(time, na.rm = TRUE), max = max(time, na.rm = TRUE))
}

result <- data %>%
  group_by(group) %>%
  summarise(
    median_fu = median_fu(time_years, event)["median"],
    min_fu    = median_fu(time_years, event)["min"],
    max_fu    = median_fu(time_years, event)["max"]
  )

control_data <- data %>%
  filter(group == "control", time_to_event > 1825)
range(control_data$time_to_event)

Thai <- data %>% filter(cohort == "Thailand")
median(Thai$time_to_event)

data %>%
  group_by(cohort) %>%
  summarise(n_subjects = n_distinct(subject_id))

# ── Baseline table: by cohort (all patients) ──────────────────

tab_all <- data %>%
  select(cohort, group, age, gender, hb, wbc, plt, ne, lym, mo, eo, ba, time_years) %>%
  tbl_summary(
    by = cohort,
    statistic = list(all_continuous() ~ "{median} ({p25}, {p75})", all_categorical() ~ "{n} ({p}%)"),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%
  add_p(test = list(all_continuous() ~ "kruskal.test", all_categorical() ~ "chisq.test")) %>%
  add_n() %>%
  bold_labels()

gt_table <- as_gt(tab_all)
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_23112026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_23112026.docx")

data %>%
  filter(cohort %in% c("Thailand", "Croatia", "MLL")) %>%
  group_by(cohort) %>%
  summarise(n_unique_ID = n_distinct(ID[!is.na(ID)]), .groups = "drop")

length(unique(data$henkilotunnus))

# ── Baseline table: by cohort (control only) ─────────────────

data_subset <- data[data$group == "control", ]

tab_control <- data_subset %>%
  select(cohort, group, age, gender, hb, wbc, plt, ne, lym, mo, eo, ba, time_years) %>%
  tbl_summary(
    by = cohort,
    statistic = list(all_continuous() ~ "{median} ({p25}, {p75})", all_categorical() ~ "{n} ({p}%)"),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%
  add_p(test = list(all_continuous() ~ "kruskal.test", all_categorical() ~ "chisq.test")) %>%
  add_n() %>%
  bold_labels()

gt_table <- as_gt(tab_control)
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_control23112026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_control23112026.docx")

# ── Baseline table: by group ──────────────────────────────────

by_group <- data %>%
  select(group, age, gender, hb, wbc, plt, ne, lym, mo, eo, ba, time_years, mcv, rdw, mch, mchc) %>%
  tbl_summary(
    by = group,
    statistic = list(all_continuous() ~ "{median} ({p25}, {p75})", all_categorical() ~ "{n} ({p}%)"),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%
  add_p(test = list(all_continuous() ~ "kruskal.test", all_categorical() ~ "chisq.test")) %>%
  add_n() %>%
  bold_labels()

gt_table <- as_gt(by_group)
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_group_23112026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_group_23112026.docx")

summary_table <- data %>%
  group_by(group, set) %>%
  summarise(n = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = set, values_from = n, values_fill = 0)
print(summary_table)
print(table(data$set))

# ── Baseline table: by split set ─────────────────────────────

by_set <- data %>%
  select(set, age, gender, hb, wbc, plt, ne, lym, mo, eo, ba, time_years) %>%
  tbl_summary(
    by = set,
    statistic = list(all_continuous() ~ "{median} ({p25}, {p75})", all_categorical() ~ "{n} ({p}%)"),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%
  add_p(test = list(all_continuous() ~ "kruskal.test", all_categorical() ~ "chisq.test")) %>%
  add_n() %>%
  bold_labels()

gt_table <- as_gt(by_set)
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_set_23112026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_set_23112026.docx")
