# ---------------------------------------------------------------------------
# 6. Quantify myelocytes in peripheral blood for controls vs pre-MN subjects
#     and collect downstream diagnoses for myelocyte-positive test patients.
#
# Inputs:  xgb_all_data_{train,val,test}.parquet, clinical_data_combined_*.xlsx,
#          diagnoses parquet files
# Outputs: console summaries (counts, quantiles, Wilcoxon test, diagnosis table)
# ---------------------------------------------------------------------------

# Library
source("~/mounts/research/src/Rfunctions/library.R")

# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# Read sets
trainset <- arrow::read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_train.parquet")
valset <- arrow::read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_val.parquet")
testset <- arrow::read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_test.parquet")

# Henkilotunnus and sample date
ids = readxl::read_xlsx(paste0(export, "/clinical_data_combined_all_sites_all_samples.xlsx")) %>%
  dplyr::select(henkilotunnus, group, year, album_id, ID, naytteenotto_hetki=date_of_sampling) %>%
  dplyr::filter(!is.na(henkilotunnus)) %>%
  mutate(year = ifelse(is.na(year), "Cella", year),
         album_id = ifelse(is.na(album_id), ID, album_id))

# Myelocytes in healthy
control1 = bind_rows(
  bind_rows(trainset %>%
              dplyr::filter(true_label==0) %>%
              dplyr::filter(myelo > 0) %>%
              dplyr::distinct(year, album_id, myelo),
            valset %>%
              dplyr::filter(true_label==0) %>%
              dplyr::filter(myelo > 0) %>%
              dplyr::distinct(year, album_id, myelo)),
  testset %>%
    dplyr::filter(true_label==0) %>%
    dplyr::filter(myelo > 0) %>%
    dplyr::distinct(year, album_id, myelo)) %>%
  dplyr::left_join(ids)

control2 = bind_rows(
  bind_rows(trainset %>%
              dplyr::filter(true_label==0) %>%
              dplyr::distinct(year, album_id, myelo),
            valset %>%
              dplyr::filter(true_label==0) %>%
              dplyr::distinct(year, album_id, myelo)),
  testset %>%
    dplyr::filter(true_label==0) %>%
    dplyr::distinct(year, album_id, myelo)) %>%
  dplyr::left_join(ids)

print(paste0(
  "There are ", length(unique(control1$henkilotunnus)), " controls with myelocytes in their peripheral blood out of ",
  length(unique(control2$henkilotunnus)), " subjects."
)) # 888/8851
length(unique(control1$henkilotunnus))
length(unique(control2$henkilotunnus))
length(unique(control1$henkilotunnus)) / length(unique(control2$henkilotunnus))

# Myelocytes in pre-MN
premn1 = bind_rows(valset %>%
                 dplyr::filter(true_label==1) %>%
                 dplyr::filter(myelo > 0) %>%
                 dplyr::distinct(year, album_id, myelo),
               testset %>%
                 dplyr::filter(true_label==1) %>%
                 dplyr::filter(myelo > 0) %>%
                 dplyr::distinct(year, album_id, myelo)) %>%
  dplyr::left_join(ids)

premn2 = bind_rows(valset %>%
                 dplyr::filter(true_label==1) %>%
                 dplyr::distinct(year, album_id, myelo),
               testset %>%
                 dplyr::filter(true_label==1) %>%
                 dplyr::distinct(year, album_id, myelo)) %>%
  dplyr::left_join(ids)

print(paste0(
  "There are ", length(unique(premn1$henkilotunnus)), " pre-MN subjects with myelocytes in their peripheral blood out of ",
  length(unique(premn2$henkilotunnus)), " subjects."
)) # 23/156

length(unique(premn1$henkilotunnus))
length(unique(premn2$henkilotunnus))
length(unique(premn1$henkilotunnus)) / length(unique(premn2$henkilotunnus))
quantile(premn1$myelo)

wilcox.test(premn1$myelo, control1$myelo)
quantile(premn1$myelo)
quantile(control1$myelo)

# Test set only
aa = testset %>%
  dplyr::filter(myelo > 0) %>%
  dplyr::left_join(ids)

# Collect their diagnoses
if (exists("dg")) { rm(dg) }
filenames = list.files("mounts/research/husdatalake/data/diagnoses/diagnoses", full.names = TRUE, recursive = TRUE, all.files = TRUE)
for (i in 1:length(filenames)) {
  print(paste0(i, "/", length(filenames)))
  dg1 <- arrow::read_parquet(filenames[i], col_select = c(henkilotunnus, diagnoosi_koodi, diagnoosi_selite, kontakti_alku_hetki)) %>%
    dplyr::filter(henkilotunnus %in% unique(aa$henkilotunnus)) %>%
    dplyr::arrange(kontakti_alku_hetki) %>%
    distinct(henkilotunnus, diagnoosi_koodi, diagnoosi_selite, kontakti_alku_hetki)
  if (i == 1) {
    dg = dg1
  } else {
    dg = rbind(dg, dg1)
  }
}


# Join dates
dg1 = dg %>%
  dplyr::left_join(aa) %>%
  dplyr::filter(((as.Date(naytteenotto_hetki) - as.Date(kontakti_alku_hetki)) <= 0) &
                  ((as.Date(naytteenotto_hetki) - as.Date(kontakti_alku_hetki)) > (-20))) %>%
  dplyr::distinct(henkilotunnus, diagnoosi_koodi, .keep_all = TRUE)

tt = as.data.frame(table(dg1$diagnoosi_selite))
