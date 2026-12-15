# ============================================================
# Script 3 — 3_split_process.R
# ============================================================
# Description: Applies inclusion/exclusion criteria, removes low-quality
#   samples, deduplicates at the subject level, identifies and removes
#   discordant subjects, and performs a stratified 50/25/25 split for
#   controls, training-only for MDS/AML, and 50/50 validation/test for
#   preleukemia. Also extracts preleukemia-annotated rows for downstream
#   disease-label assignment.
#
# Inputs:
#   - clinical_data_combined_all_sites_with_image_data_norm.rds   : normalized data
#   - clinical_data_combined_all_sites_with_image_data.rds        : unnormalized data
#   - clinical_data_combined_all_sites_04022026.xlsx              : preleukemia metadata (MLL+HUS)
#   - clinical_data_combined_HUS_only.xlsx                        : preleukemia metadata (HUS)
#   - parquet_6_11/*.parquet                                       : cell-level data for n-cell filter
#
# Outputs:
#   - df_clean.csv                                : cleaned sample-level data (all)
#   - training_set.csv                            : training split
#   - validation_set.csv                          : validation split
#   - test_set.csv                                : test split
#   - whole_train_val_test.csv                    : combined split data
#   - clinical_data_combined_all_sites_with_image_data.rds (updated)
#   - preleukemia_rows.csv                        : preleukemia-labelled rows for annotation
#
# Usage:
#   Rscript 3_split_process.R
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

# ── Load data ────────────────────────────────────────────────

df    <- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.rds")
unnorm <- read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")

# ── Inclusion/exclusion ──────────────────────────────────────

df <- df %>% filter(age >= 18)

df <- df %>%
  dplyr::filter(!((wbc >= 15 | plt >= 500 | hb < -40) & group == "control")) %>%
  dplyr::filter(!(event == 0 & time_to_event < 365))

# ── Remove samples with <30 cells ────────────────────────────

listfiles1 <- list.files(
  "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet_6_11",
  full.names = TRUE, pattern = "parquet"
)
df1 <- data.frame()
for (i in listfiles1) {
  print(i)
  df0 <- arrow::read_parquet(i, col_select = c("mgg_database", "album_id")) %>%
    group_by(mgg_database, album_id) %>%
    summarise(n = n()) %>%
    ungroup()
  df1 <- rbind(df1, df0) %>% dplyr::filter(n < 30)
}
df1 <- df1 %>%
  dplyr::rename(year = mgg_database) %>%
  mutate(
    year     = ifelse(!str_detect(year, "VisionDB"), NA, year),
    ID       = ifelse(is.na(year), album_id, NA),
    album_id = ifelse(is.na(year), NA, album_id)
  ) %>%
  mutate(ID1 = paste0(year, "_", album_id))

df <- df %>%
  mutate(ID1 = paste0(year, "_", album_id)) %>%
  dplyr::filter(is.na(ID) | (!is.na(ID) & !ID %in% df1$ID)) %>%
  dplyr::filter(is.na(year) | is.na(ID1) | (!is.na(ID1) & !ID1 %in% df1$ID1)) %>%
  dplyr::select(-ID1)

# ── Remove discordant preleukemia/MDS/AML subjects ───────────

subjects_to_clean <- df %>%
  filter(!is.na(henkilotunnus)) %>%
  group_by(henkilotunnus) %>%
  summarise(groups = list(unique(group))) %>%
  rowwise() %>%
  filter("preleukemia" %in% groups & any(c("mds", "aml") %in% groups)) %>%
  pull(henkilotunnus)

df_clean <- df %>%
  filter(
    is.na(henkilotunnus) |
      !(henkilotunnus %in% subjects_to_clean & group %in% c("aml", "mds"))
  )

# ── Filter rows with available time-to-event ─────────────────

df_clean <- df_clean %>%
  dplyr::filter(!is.na(time_to_event)) %>%
  mutate(time = ifelse(event == 1, time_to_event, -time_to_event))

# ── Remove trailing morphology stat columns ───────────────────

df_clean <- df_clean %>%
  dplyr::select(-c(which(names(df_clean) == "Band_neutrophils"):which(names(df_clean) == "age_group")))

# ── Standardise album_id and year by cohort ───────────────────

df_clean <- df_clean %>%
  mutate(
    album_id = as.character(album_id),
    ID       = as.character(ID),
    year     = as.character(year),
    album_id = case_when(
      cohort %in% c(1, 2, 3)     ~ ID,
      cohort == 4 & is.na(year)  ~ ID,
      TRUE                        ~ album_id
    ),
    year = case_when(
      cohort == 1                       ~ "Thailand",
      cohort == 2                       ~ "MLL",
      cohort == 3                       ~ "Croatia",
      cohort == 4 & is.na(album_id)    ~ "Cella",
      TRUE                              ~ year
    )
  )
df_clean$year[is.na(df_clean$year)] <- "Cella"

# ── Unique sample_id ──────────────────────────────────────────

df_clean <- df_clean %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))

sum(duplicated(df_clean$sample_id))
write.csv(df_clean,
          file = "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/df_clean.csv",
          row.names = FALSE)

df_clean <- df_clean[!duplicated(df_clean$sample_id), ]
sum(duplicated(df_clean$sample_id))

# ── Subject-level deduplication and discordant removal ───────

df_clean <- df_clean %>%
  mutate(subject_id = ifelse(cohort %in% c(1, 2, 3),
                             as.character(sample_id),
                             as.character(henkilotunnus)))

discordant_subjects <- df_clean %>%
  group_by(subject_id) %>%
  summarise(n_groups = n_distinct(group), groups = paste(unique(group), collapse = ", ")) %>%
  filter(n_groups > 1)
discordant_ids <- discordant_subjects$subject_id

df_clean <- df_clean %>%
  filter(!(subject_id %in% discordant_ids & !(group == "preleukemia")))

# ── Remove all-NA clinical or cell features ───────────────────

clinical_features <- c("age","gender","hb","wbc","plt","mch","mchc","rdw","ba","eo","lym",
                       "metamyelo","mo","myelo","ne","band")
cell_stats <- colnames(df_clean)[30:695]

n_all_na_clinical <- df_clean %>%
  summarise(n = sum(if_all(all_of(clinical_features), is.na))) %>%
  pull(n)
n_all_na_clinical

n_all_na_cell <- df_clean %>%
  summarise(n = sum(if_all(all_of(cell_stats), is.na))) %>%
  pull(n)
n_all_na_cell

df_clean <- df_clean %>%
  filter(!if_all(all_of(clinical_features), is.na),
         !if_all(all_of(cell_stats), is.na))

# ── Stratified train / validation / test split ────────────────

set.seed(123)

subjects <- df_clean %>%
  distinct(subject_id, group) %>%
  mutate(group = str_trim(tolower(group)))

subjects$set <- NA

# Controls: 50 / 25 / 25
control_ids <- subjects %>% filter(group == "control") %>% pull(subject_id)
n_control   <- length(control_ids)
control_ids <- sample(control_ids)

subjects$set[subjects$subject_id %in% control_ids[1:floor(0.5 * n_control)]] <- "train"
subjects$set[subjects$subject_id %in% control_ids[(floor(0.5 * n_control) + 1):floor(0.75 * n_control)]] <- "validation"
subjects$set[subjects$subject_id %in% control_ids[(floor(0.75 * n_control) + 1):n_control]] <- "test"

# MDS and AML: train only
subjects$set[subjects$group %in% c("mds", "aml")] <- "train"

# Preleukemia: 50 / 50 validation / test
pre_ids <- subjects %>% filter(group == "preleukemia") %>% pull(subject_id)
n_pre   <- length(pre_ids)
pre_ids <- sample(pre_ids)

subjects$set[subjects$subject_id %in% pre_ids[1:floor(n_pre / 2)]] <- "validation"
subjects$set[subjects$subject_id %in% pre_ids[(floor(n_pre / 2) + 1):n_pre]] <- "test"

table(subjects$group, subjects$set)

df_clean <- df_clean %>%
  left_join(subjects %>% select(subject_id, set), by = "subject_id")

summary_table_1 <- df_clean %>%
  group_by(cohort, set) %>%
  summarise(n = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = set, values_from = n, values_fill = 0)
print(summary_table_1)
print(table(df_clean$set))

summary_table_2 <- df_clean %>%
  group_by(cohort, group) %>%
  summarise(n = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = group, values_from = n, values_fill = 0)
print(summary_table_2)

summary_table_3 <- df_clean %>%
  group_by(group, set) %>%
  summarise(n = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = set, values_from = n, values_fill = 0)
print(summary_table_3)

# ── Save split datasets ───────────────────────────────────────

training_set   <- df_clean[df_clean$set == "train", ]
validation_set <- df_clean[df_clean$set == "validation", ]
test_set       <- df_clean[df_clean$set == "test", ]
df_all         <- bind_rows(training_set, validation_set, test_set)

summary_table_4 <- df_all %>%
  group_by(group, set) %>%
  summarise(n = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = set, values_from = n, values_fill = 0)
print(summary_table_4)

write.csv(training_set,   "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv",   row.names = FALSE)
write.csv(validation_set, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv", row.names = FALSE)
write.csv(test_set,       "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv",       row.names = FALSE)
write.csv(df_all,         "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv", row.names = FALSE)

# ── Update unnormalized RDS ───────────────────────────────────

data2 <- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds") %>%
  mutate(
    album_id = ifelse(is.na(album_id), ID, album_id),
    year     = ifelse(cohort == 4 & sampletype == "Cella", "Cella",
               ifelse(cohort == 1, "Thailand",
               ifelse(cohort == 2, "MLL",
               ifelse(cohort == 3, "Croatia", year))))
  ) %>%
  inner_join(data %>% dplyr::select(year, album_id)) %>%
  distinct()

data2 <- data2 %>%
  mutate(
    album_id = as.character(album_id),
    ID       = as.character(ID),
    year     = as.character(year),
    album_id = case_when(
      cohort %in% c(1, 2, 3)    ~ ID,
      cohort == 4 & is.na(year) ~ ID,
      TRUE                       ~ album_id
    ),
    year = case_when(
      cohort == 1                      ~ "Thailand",
      cohort == 2                      ~ "MLL",
      cohort == 3                      ~ "Croatia",
      cohort == 4 & is.na(album_id)   ~ "Cella",
      TRUE                             ~ year
    )
  )
data2$year[is.na(data2$year)] <- "Cella"
saveRDS(data2, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")

# ── Extract preleukemia rows ──────────────────────────────────

id_fix <- function(ds) {
  ds %>%
    mutate(
      album_id = as.character(album_id),
      ID       = as.character(ID),
      year     = as.character(year),
      album_id = case_when(
        cohort %in% c(1, 2, 3)    ~ ID,
        cohort == 4 & is.na(year) ~ ID,
        TRUE                       ~ album_id
      ),
      year = case_when(
        cohort == 1                      ~ "Thailand",
        cohort == 2                      ~ "MLL",
        cohort == 3                      ~ "Croatia",
        cohort == 4 & is.na(album_id)   ~ "Cella",
        TRUE                             ~ year
      )
    )
}

ds <- read_xlsx("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_04022026.xlsx")
ds <- id_fix(ds)
ds <- ds[ds$cohort %in% c(2, 4), ]
MLL_preleukemia_rows <- ds %>% filter(MDS == 1 | AML == 1, group == "preleukemia")

dh <- read_xlsx("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_HUS_only.xlsx")
dh <- id_fix(dh)
HUS_preleukemia_rows <- dh %>% filter(MDS == 1 | AML == 1, group == "preleukemia")

preleukemia_rows <- bind_rows(HUS_preleukemia_rows, MLL_preleukemia_rows) %>%
  mutate(year = if_else(is.na(year), "Cella", year))

write.csv(preleukemia_rows,
          "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/preleukemia_rows.csv",
          row.names = FALSE)
