# ---------------------------------------------------------------------------
# 3. Inpatient hospitalization stats for controls and preleukemia subjects
#
# Inputs:  combined clinical data, inpatient visits and lab location parquets,
#          demographics parquet
# Outputs: hospitalization_by_group.xlsx
# ---------------------------------------------------------------------------

# Comorbidities of healthy subjects

# Libraries
source("mounts/research/src/Rfunctions/library.R")


# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# THEERIN read data of controls and preleukemia with henkilotunnus and lab date
df_healthy = readxl::read_xlsx(paste0(export, "/clinical_data_combined_all_sites_all_samples.xlsx")) %>%
  dplyr::filter(group %in% c("control", "preleukemia")) %>%
  dplyr::select(henkilotunnus, group, naytteenotto_hetki=date_of_sampling) %>%
  dplyr::filter(!is.na(henkilotunnus))

# Add mortality
asiakas = arrow::read_parquet("mounts/research/husdatalake/data/demographics/cressida_demographics.parquet")
df_healthy = df_healthy %>%
  dplyr::left_join(asiakas %>%
                     dplyr::select(henkilotunnus, kuolinaika_pvm))
tt = df_healthy %>%
  dplyr::mutate(death = ifelse(is.na(kuolinaika_pvm), 0, 1)) %>%
  distinct(henkilotunnus, group, death)
table(tt$death, tt$group)
table(tt$death); table(tt$death) / nrow(tt)

# Visits
inpatient = data.frame()
for (i in list.files("mounts/research/husdatalake/data/visits/inpatient", full.names = TRUE)) {
  inpatient = rbind(inpatient,
                    arrow::read_parquet(i, col_select = c("henkilotunnus", "ohjakso_alku_hetki", "ohjakso_loppu_hetki")))
}
## Filter only control patients
inpatient = inpatient %>%
  dplyr::filter(henkilotunnus %in% unique(df_healthy$henkilotunnus)) %>%
  distinct()

# Never hospitalized
tt = df_healthy %>%
  dplyr::filter(!henkilotunnus %in% inpatient$henkilotunnus) %>%
  distinct(henkilotunnus, group)
print(paste0("There are ", nrow(tt[tt$group=="control",]), " control subjects who have never been hospitalized"))
print(paste0("There are ", nrow(tt[tt$group=="preleukemia",]), " preleukemia subjects who have never been hospitalized"))
df_healthy = df_healthy %>%
  dplyr::filter(!henkilotunnus %in% tt$henkilotunnus)


# Collect hospital location data
dir.create(paste0(export, "/healthy/location/"), recursive = TRUE)
listfiles = list.files("mounts/research/husdatalake/data/multilab/main", full.names = TRUE)
for (i in seq_len(length(listfiles))) {
  print(i)
  tt = arrow::read_parquet(listfiles[i]) %>%
    dplyr::distinct(henkilotunnus, naytteenotto_hetki, pyytava_toimipiste_selite) %>%
    mutate(naytteenotto_hetki = as.Date(naytteenotto_hetki))
  arrow::write_parquet(tt, paste0(export, "/healthy/location/healthy_lab_location_", i, ".parquet"))
}

## Combine
tt = data.frame()
listfiles = list.files("mounts/research/husdatalake/disease/processed_data/Preleukemia/healthy/location", full.names = TRUE)
for (i in seq_len(length(listfiles))) {
  print(i)
  tt1 = arrow::read_parquet(listfiles[i]) %>%
    dplyr::distinct(henkilotunnus, naytteenotto_hetki, pyytava_toimipiste_selite)
  tt = bind_rows(tt, tt1)
}

# Filter study controls
tt = tt %>%
  dplyr::filter(henkilotunnus %in% unique(df_healthy$henkilotunnus))

# Save
arrow::write_parquet(tt, paste0(export, "/healthy/healthy_lab_location.parquet"))
unlink(paste0(export, "/healthy/location"))


# Read data
tt = arrow::read_parquet(paste0(export, "/healthy/healthy_lab_location.parquet"))

print(paste0("Number of controls is ", length(unique(tt$henkilotunnus))))

# Annotate hospitalization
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