# ---------------------------------------------------------------------------
# 3. Inpatient hospitalization stats for controls and preleukemia subjects
#
# Inputs:  xgb_cox_celltype_all_data.parquet, training/validation/test
#          clinical CSVs, clinical_data_combined_all_sites_with_image_data.rds,
#          cressida_demographics.parquet, inpatient visit parquets,
#          per-sample lab location parquets
# Outputs: hospitalization_by_group.xlsx
# ---------------------------------------------------------------------------

source("mounts/research/src/Rfunctions/library.R")

source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# ── Load prediction data and join time_to_event ────────────────────────────
df <- read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_all_data.parquet")

read_clin <- function(fname) {
  read.csv(file.path("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data", fname),
           colClasses = c(year = "character", album_id = "character")) |>
    mutate(year     = trimws(year),
           album_id = trimws(album_id)) %>%
    select(year, album_id, time_to_event)
}
tte <- bind_rows(
  read_clin("training_set_clinical.csv"),
  read_clin("validation_set_clinical.csv"),
  read_clin("test_set_clinical.csv")
)

df <- df |>
  left_join(tte, by = c("year", "album_id"))

# ── Join patient identifiers ───────────────────────────────────────────────
ids <- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds") %>%
  mutate(album_id = ifelse(is.na(album_id), ID, album_id),
         year = ifelse(cohort==4 & sampletype=="Cella", "Cella",
                       ifelse(cohort==1, "Thailand",
                              ifelse(cohort==2, "MLL",
                                     ifelse(cohort==3, "Croatia", year))))) %>%
  distinct()
df = df %>%
  dplyr::left_join(ids %>% dplyr::select(-c(age, gender, hb, hct, wbc, plt, mch, mchc, mcv, rdw, ba, eo,
                                         lym, metamyelo, mo, myelo, ne, band, time_to_event)))

# ── Add mortality ──────────────────────────────────────────────────────────
asiakas = arrow::read_parquet("mounts/research/husdatalake/data/demographics/cressida_demographics.parquet")
df_healthy = df %>%
  dplyr::filter(group %in% c("control", "preleukemia")) %>%
  dplyr::left_join(asiakas %>%
                     dplyr::select(henkilotunnus, kuolinaika_pvm))
tt = df_healthy %>%
  dplyr::mutate(death = ifelse(is.na(kuolinaika_pvm), 0, 1)) %>%
  distinct(henkilotunnus, group, death)
table(tt$death, tt$group)
table(tt$death); table(tt$death) / nrow(tt)

# ── Inpatient visits ───────────────────────────────────────────────────────
inpatient = data.frame()
for (i in list.files("mounts/research/husdatalake/data/visits/inpatient", full.names = TRUE)) {
  inpatient = rbind(inpatient,
                    arrow::read_parquet(i, col_select = c("henkilotunnus", "ohjakso_alku_hetki", "ohjakso_loppu_hetki")))
}
inpatient = inpatient %>%
  dplyr::filter(henkilotunnus %in% unique(df_healthy$henkilotunnus)) %>%
  distinct()

# Subjects never hospitalized
tt = df_healthy %>%
  dplyr::filter(!henkilotunnus %in% inpatient$henkilotunnus) %>%
  distinct(henkilotunnus, group)
print(paste0("There are ", nrow(tt[tt$group=="control",]), " control subjects who have never been hospitalized"))
print(paste0("There are ", nrow(tt[tt$group=="preleukemia",]), " preleukemia subjects who have never been hospitalized"))
df_healthy = df_healthy %>%
  dplyr::filter(!henkilotunnus %in% tt$henkilotunnus)


# ── Build per-sample lab location dataset ─────────────────────────────────
dir.create(paste0(export, "/healthy/location/"), recursive = TRUE)
listfiles = list.files("mounts/research/husdatalake/data/multilab/main", full.names = TRUE)
for (i in 1:length(listfiles)) {
  print(i)
  tt = arrow::read_parquet(listfiles[i]) %>%
    dplyr::distinct(henkilotunnus, naytteenotto_hetki, pyytava_toimipiste_selite) %>%
    mutate(naytteenotto_hetki = as.Date(naytteenotto_hetki))
  arrow::write_parquet(tt, paste0(export, "/healthy/location/healthy_lab_location_", i, ".parquet"))
}

tt = data.frame()
listfiles = list.files("mounts/research/husdatalake/disease/processed_data/Preleukemia/healthy/location", full.names = TRUE)
for (i in 1:length(listfiles)) {
  print(i)
  tt1 = arrow::read_parquet(listfiles[i]) %>%
    dplyr::distinct(henkilotunnus, naytteenotto_hetki, pyytava_toimipiste_selite)
  tt = bind_rows(tt, tt1)
}

tt = tt %>%
  dplyr::filter(henkilotunnus %in% unique(df_healthy$henkilotunnus))

arrow::write_parquet(tt, paste0(export, "/healthy/healthy_lab_location.parquet"))
unlink(paste0(export, "/healthy/location"))


# ── Annotate hospitalization ───────────────────────────────────────────────
tt = arrow::read_parquet(paste0(export, "/healthy/healthy_lab_location.parquet"))

print(paste0("Number of controls is ", length(unique(tt$henkilotunnus))))

tt = tt %>%
  distinct() %>%
  dplyr::left_join(df_healthy %>% dplyr::select(henkilotunnus, group)) %>%
  dplyr::mutate(hospitalization = ifelse(str_detect(pyytava_toimipiste_selite, "(?i) OS|OSAS"), 1, 0))
ta = as.data.frame(table(tt$pyytava_toimipiste_selite))
table(tt$hospitalization)
table(tt$hospitalization)[2]/(nrow(tt))

table(tt$hospitalization, tt$group)
table(tt$hospitalization, tt$group)[2]/(nrow(tt))

result <- tt %>%
  group_by(group) %>%
  summarise(
    n = n(),
    hospitalized = sum(hospitalization == 1, na.rm = TRUE),
    percent = hospitalized / n * 100
  )

write_xlsx(result, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/hospitalization_by_group.xlsx")
