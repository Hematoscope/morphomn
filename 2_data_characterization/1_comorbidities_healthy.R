# ---------------------------------------------------------------------------
# 1. Comorbidities of healthy (control) and preleukemia subjects
#
# Inputs:  clinical data of controls/preleukemia patients
#          diagnosis parquet files (ICD codes)
# Outputs: diagnoses_healthy.rds and diagnoses_healthy_at_sampling.rds
# ---------------------------------------------------------------------------

# Libraries
source("mounts/research/src/Rfunctions/library.R")


# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")

# Read data of controls
lagged_data1 = readRDS(paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.rds")) %>%
  distinct(henkilotunnus, .keep_all=TRUE) %>%
  dplyr::filter(group %in% c("control", "preleukemia"))

# Collect their diagnoses
if (exists("dg")) { rm(dg) }
filenames = list.files("mounts/research/husdatalake/data/diagnoses/diagnoses", full.names = TRUE, recursive = TRUE, all.files = TRUE)
for (i in seq_len(length(filenames))) {
  print(paste0(i, "/", length(filenames)))
  dg1 <- arrow::read_parquet(filenames[i], col_select = c(henkilotunnus, diagnoosi_koodi, diagnoosi_selite, kontakti_alku_hetki)) %>%
    dplyr::filter(henkilotunnus %in% unique(lagged_data1$henkilotunnus)) %>%
    dplyr::arrange(kontakti_alku_hetki) %>%
    group_by(henkilotunnus, diagnoosi_koodi) %>%
    dplyr::slice(1) %>%
    ungroup() %>%
    distinct(henkilotunnus, diagnoosi_koodi, diagnoosi_selite, kontakti_alku_hetki)
  if (i == 1) {
    dg = dg1
  } else {
    dg = rbind(dg, dg1)
  }
}

# Dgs before sampling
dg = dg %>%
  dplyr::inner_join(lagged_data1 %>% dplyr::select(henkilotunnus, date_of_event)) %>%
  dplyr::filter(kontakti_alku_hetki <= (date_of_event-60))

# Remove X, Y, Z
dg = dg %>%
  dplyr::filter(!str_detect(diagnoosi_koodi, "^(V|W|X|Y|Z)"))

# Save
saveRDS(dg, paste0(export, "/diagnoses_healthy.rds"))

# Collect unique diagnoses
dgs1 = dg %>%
  group_by(henkilotunnus, diagnoosi_koodi) %>%
  slice(1) %>%
  ungroup()

# Diagnoses in general
tmp = as.data.frame(table(dgs1$diagnoosi_koodi)) %>%
  dplyr::rename(diagnoosi_koodi = Var1) %>%
  dplyr::left_join(dg %>%
                     dplyr::select(diagnoosi_koodi, diagnoosi_selite) %>%
                     group_by(diagnoosi_koodi) %>%
                     dplyr::slice(1) %>%
                     ungroup())

# Number of diagnoses per patients
## Patients with a hematological condition
tt = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_koodi, "D(5|6|7|8|9)")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
tt = as.data.frame(table(tt$diagnoosi_selite))
## Patients wo any diagnoses
pts_wo_dgs = lagged_data1 %>%
  dplyr::filter(!henkilotunnus %in% dgs1$henkilotunnus) %>%
  mutate(n = 0)
print(paste0(length(unique(dgs1$henkilotunnus)) + nrow(pts_wo_dgs) - nrow(tt), " patients with a hematological condition"))

dg_per_pt = dgs1 %>%
  mutate(diagnoosi_koodi = gsub("\\.[[:print:]]*", "", diagnoosi_koodi)) %>%
  dplyr::filter(nchar(diagnoosi_koodi) < 4) %>%
  distinct(henkilotunnus, diagnoosi_koodi) %>%
  dplyr::group_by(henkilotunnus) %>%
  summarise(n = n()) %>%
  ungroup() %>%
  dplyr::bind_rows(pts_wo_dgs)
print(paste0("Diagnose frequencies")); quantile(dg_per_pt$n)
print(paste0("There are ", nrow(pts_wo_dgs), " patients with 0 diagnoses."))


# Look for hematological diagnoses
print(paste0("There are ", length(unique(dgs1$henkilotunnus)), " control patients with available diagnoses data in total."))
anemia = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "(?i)anemia")) %>%
  distinct(henkilotunnus)
print(paste0("There are ", nrow(anemia), " patients with anemia"))
plt = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "trombosyto|verihiuta")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
unique(plt$diagnoosi_selite)
print(paste0("There are ", nrow(plt), " patients with platelet disorders"))
coa = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "hyytym|Willebrand")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
unique(coa$diagnoosi_selite)
print(paste0("There are ", nrow(coa), " patients with coagulation disorder"))
neu = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "neut")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
unique(neu$diagnoosi_selite)
print(paste0("There are ", nrow(neu), " patients with neutrophil disorder"))

length(unique(dgs1$henkilotunnus))

aa = as.data.frame(table(dgs1$diagnoosi_selite))



############# DIAGNOSES AT SAMPLING #############


## This includes all diagnoses. You cannot read them all at once as they won't fit memory.
## Loop these one at the time (see lines 15-32), and filter only diagnoses that were assigned 0-30 days after sampling
## Importantly define column paadiagnoose == TRUE
# Collect their diagnoses
if (exists("dg")) { rm(dg) }
filenames = list.files("mounts/research/husdatalake/data/diagnoses/diagnoses", full.names = TRUE, recursive = TRUE, all.files = TRUE)
for (i in seq_len(length(filenames))) {
  print(paste0(i, "/", length(filenames)))
  dg1 <- arrow::read_parquet(filenames[i], col_select = c(henkilotunnus, diagnoosi_koodi, diagnoosi_selite, kontakti_alku_hetki, paadiagnoosi)) %>%
    dplyr::filter(henkilotunnus %in% lagged_data1$henkilotunnus & paadiagnoosi == TRUE) %>%
    dplyr::arrange(kontakti_alku_hetki)
  dg1 = lagged_data1 %>%
    dplyr::left_join(dg1) %>%
    dplyr::mutate(time_diff = as.Date(kontakti_alku_hetki) - as.Date(date_of_sampling)) %>%
    dplyr::filter(time_diff <= 30 & time_diff >= 0) %>%
    distinct(henkilotunnus, date_of_sampling, diagnoosi_koodi, diagnoosi_selite, kontakti_alku_hetki)
  if (i == 1) {
    dg = dg1
  } else {
    dg = rbind(dg, dg1)
  }
}

# Remove duplicates
dg = dg %>%
  distinct(henkilotunnus, date_of_sampling, diagnoosi_koodi, .keep_all = TRUE)

# Remove X, Y, Z
dg = dg %>%
  dplyr::filter(!str_detect(diagnoosi_koodi, "^(V|W|X|Y|Z)"))


# Save
saveRDS(dg, paste0(export, "/diagnoses_healthy_at_sampling.rds"))

# Collect unique diagnoses
dgs1 = dg %>%
  group_by(henkilotunnus, diagnoosi_koodi) %>%
  slice(1) %>%
  ungroup()


# Diagnoses in general
tmp = as.data.frame(table(dgs1$diagnoosi_koodi)) %>%
  dplyr::rename(diagnoosi_koodi = Var1) %>%
  dplyr::left_join(dg %>%
                     dplyr::select(diagnoosi_koodi, diagnoosi_selite) %>%
                     group_by(diagnoosi_koodi) %>%
                     dplyr::slice(1) %>%
                     ungroup())

# Number of diagnoses per patients
## Patients with a hematological condition
tt = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_koodi, "D(5|6|7|8|9)")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
tt = as.data.frame(table(tt$diagnoosi_selite))
## Patients wo any diagnoses
pts_wo_dgs = lagged_data1 %>%
  dplyr::filter(!henkilotunnus %in% dgs1$henkilotunnus) %>%
  mutate(n = 0)
print(paste0(length(unique(dgs1$henkilotunnus)) + nrow(pts_wo_dgs) - nrow(tt), " patients with a hematological condition"))

dg_per_pt = dgs1 %>%
  mutate(diagnoosi_koodi = gsub("\\.[[:print:]]*", "", diagnoosi_koodi)) %>%
  dplyr::filter(nchar(diagnoosi_koodi) < 4) %>%
  distinct(henkilotunnus, diagnoosi_koodi) %>%
  dplyr::group_by(henkilotunnus) %>%
  summarise(n = n()) %>%
  ungroup() %>%
  dplyr::bind_rows(pts_wo_dgs)
print(paste0("Diagnose frequencies")); quantile(dg_per_pt$n)
print(paste0("There are ", nrow(pts_wo_dgs), " patients with 0 diagnoses."))


# Look for hematological diagnoses
print(paste0("There are ", length(unique(dgs1$henkilotunnus)), " control patients with available diagnoses data in total."))
anemia = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "(?i)anemia")) %>%
  distinct(henkilotunnus)
print(paste0("There are ", nrow(anemia), " patients with anemia"))
plt = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "trombosyto|verihiuta")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
unique(plt$diagnoosi_selite)
print(paste0("There are ", nrow(plt), " patients with platelet disorders"))
coa = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "hyytym|Willebrand")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
unique(coa$diagnoosi_selite)
print(paste0("There are ", nrow(coa), " patients with coagulation disorder"))
neu = dgs1 %>%
  dplyr::filter(str_detect(diagnoosi_selite, "neut")) %>%
  distinct(henkilotunnus, .keep_all = TRUE)
unique(neu$diagnoosi_selite)
print(paste0("There are ", nrow(neu), " patients with neutrophil disorder"))

length(unique(dgs1$henkilotunnus))

aa = as.data.frame(table(dgs1$diagnoosi_selite))
