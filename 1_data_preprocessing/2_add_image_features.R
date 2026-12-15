# ---------------------------------------------------------------------------
# 2. Add aggregated image features and normalize lab values
#
# Inputs:  combined per-site clinical data (xlsx)
#          aggregated peripheral-blood image features per cohort (csv)
#          healthy-population lab medians for normalization (rds)
# Outputs: clinical + image-feature dataset, with normalized lab values
#          (rds, csv)
# ---------------------------------------------------------------------------

source("mounts/research/src/Rfunctions/library.R")

source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")

# ── Clinical data ──────────────────────────────────────────────────────────
df = readxl::read_xlsx(paste0(export, "/clinical_data_combined_all_sites_all_samples.xlsx"))

# ── Image features (all cohorts) ──────────────────────────────────────────
im = fread("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/preleukemia_6_11_aggregated_results/cella_aggregated_all.csv") %>%
  dplyr::rename(ID = album_id) %>%
  mutate(ID = as.character(ID))
im1 = fread("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/preleukemia_6_11_aggregated_results/wm_aggregated_all.csv") %>%
  dplyr::rename(ID = album_id) %>%
  mutate(ID = as.character(ID))
im = bind_rows(im, im1)
im1 = fread("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/preleukemia_6_11_aggregated_results/croatia_aggregated_all.csv") %>%
  dplyr::rename(ID = album_id) %>%
  mutate(ID = as.character(ID),
         ID = ifelse(nchar(ID)==9, paste0("0", ID), ID))
im = bind_rows(im, im1)
im1 = fread("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/preleukemia_6_11_aggregated_results/MLL_aggregated_all.csv") %>%
  dplyr::rename(ID = album_id) %>%
  mutate(ID = as.character(ID))
im = bind_rows(im, im1)
im1 = fread("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/preleukemia_6_11_aggregated_results/thailand_2026_aggregated_all.csv") %>%
  dplyr::rename(ID = album_id) %>%
  mutate(ID = as.character(ID))
im = bind_rows(im, im1)
im1 = fread("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/preleukemia_6_11_aggregated_results/thailand_aggregated_all.csv") %>%
  dplyr::rename(ID = album_id) %>%
  mutate(ID = as.character(ID))
im = bind_rows(im, im1)
rm(im1)

# ── Harmonise year/ID and join ─────────────────────────────────────────────
im = im %>%
  ungroup() %>%
  dplyr::select(year=mgg_database, ID, everything()) %>%
  distinct()
df = df %>%
  mutate(ID = ifelse(is.na(ID), album_id, ID)) %>%
  distinct()

# Normalize year identifiers so Cella/MLL/Thai/Croa join on ID alone
im = im %>%
  mutate(year = ifelse(str_detect(year, "Cella|MLL|Thai|Croa"), NA, year))
df = df %>%
  mutate(year = ifelse(str_detect(year, "Cella|MLL|Thai|Croa"), NA, year))

df = df %>%
  dplyr::left_join(im)

# ── Resolve Cella duplicates (album_id == ID vs. album_id != ID) ───────────
t1 = df %>%
  dplyr::filter((sampletype == "Cella" & album_id == ID))
t2 = df %>%
  dplyr::filter((sampletype == "Cella" & album_id != ID))
t2 = bind_rows(t1, t2)
t3 = t2 %>%
  ungroup() %>%
  group_by(henkilotunnus, year, album_id) %>%
  mutate_at(.vars = vars(13:ncol(t2)), .funs = function(x) mean(x, na.rm=TRUE)) %>%
  mutate(ok = ifelse(ID == album_id, 0, 1)) %>%
  dplyr::arrange(ok) %>%
  slice(1) %>%
  ungroup()
t3 = t3 %>% mutate_all(function(x) ifelse(is.nan(x), NA, x))
df = df %>%
  dplyr::left_join(t3 %>% dplyr::select(henkilotunnus, year, album_id, ok)) %>%
  dplyr::filter(is.na(ok)) %>%
  bind_rows(t3 %>% dplyr::mutate(date_of_event = as.Date(date_of_event),
                                 date_of_sampling = as.Date(date_of_sampling))) %>%
  dplyr::select(-ok)

df1 = df %>%
  dplyr::anti_join(im)

tt = df1 %>%
  distinct(year, album_id, ID, sampletype, cohort)
table(tt$year)
table(tt$cohort)
table(tt$sampletype)
t1 = df %>% dplyr::filter(!(!is.na(year) | !is.na(ID)))
t1 = df %>%
  dplyr::group_by(year, ID) %>%
  summarise(n = n()) %>%
  dplyr::filter(n>1)
t1 = df %>%
  dplyr::group_by(year, ID, sampletype) %>%
  summarise(n = n()) %>%
  dplyr::filter(n>1)

# Remove redundant image QC columns
df = df %>%
  dplyr::select(-contains("_in_statistics"), -contains("Blasts"), -contains("Promono"), -contains("APL"))

df$sampletype = ifelse(is.na(df$sampletype), NA,
                       ifelse(!is.na(df$year) & str_detect(df$year, "Vision"), "WM", "Cella"))

# Remove erroneous Thai samples
df = df %>%
  dplyr::filter(!(ID %in% c("FN6769", "GN3859", "GN3859", "AL7167", "KI4481") & group != "preleukemia")) %>%
  dplyr::filter(!(ID == "FN6769" & round(`Living_cells-Neutrophils_proportion`, 3)==0.743))

saveRDS(df, paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds"))
fwrite(df, paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.csv"))


# ── Normalize lab values against healthy-population medians ───────────────
df = readRDS(paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds"))

healthy = readRDS(paste0(import, "/lab_healthy_median.rds")) %>%
  dplyr::select(-n) %>%
  dplyr::rename(tulos_healthy = tulos) %>%
  dplyr::filter(str_detect(tutkimus_lyhenne, "^(L|B|E) ")) %>%
  ungroup()
names1 = fread(paste0(export, "/lab_healthy_names.csv"))
healthy = healthy %>%
  dplyr::left_join(names1) %>%
  dplyr::select(-tutkimus_lyhenne) %>%
  dplyr::filter(!is.na(tutkimus_lyhenne1)) %>%
  dplyr::rename(tutkimus_lyhenne = tutkimus_lyhenne1,
                gender = sukupuoli_selite) %>%
  mutate(tulos_healthy = ifelse(tutkimus_lyhenne == "hb", tulos_healthy/10, tulos_healthy))

# Age bins for matched normalization
breaks <- c(seq(0, 100, by = 5), 200)
bin_labels <- paste0(breaks[-length(breaks)], "-", breaks[-1])
bin_labels = bin_labels[-21]
bin_labels[length(bin_labels)+1] <- "100+"
df$age_group <- cut(df$age, breaks = breaks, right = FALSE, labels = bin_labels)

df %>%
  dplyr::select(album_id, year, ID, date_of_sampling, unique(healthy$tutkimus_lyhenne)) %>%
  distinct() %>%
  nrow()

# Subtract age- and sex-matched healthy median
df1 = df %>%
  dplyr::select(album_id, year, ID, date_of_sampling, age_group, gender, unique(healthy$tutkimus_lyhenne)) %>%
  reshape2::melt(id.vars = c("album_id", "year", "ID", "date_of_sampling"), variable.name = "tutkimus_lyhenne", value.name = "tulos") %>%
  dplyr::left_join(healthy) %>%
  dplyr::mutate(tulos_norm = as.numeric(tulos) - tulos_healthy) %>%
  dplyr::select(-c(tulos_healthy, age_group, tulos)) %>%
  dplyr::distinct(album_id, year, ID, date_of_sampling, tutkimus_lyhenne, .keep_all=TRUE) %>%
  reshape2::dcast(album_id+year+ID+date_of_sampling~tutkimus_lyhenne, value.var = "tulos_norm")
df2 = df %>%
  dplyr::select(-age_group, -any_of(unique(healthy$tutkimus_lyhenne))) %>%
  dplyr::left_join(df1 %>% dplyr::select(-gender)) %>%
  dplyr::select(names(df))

saveRDS(df2, paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.rds"))
fwrite(df2, paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.csv"))


# ── SSL analysis export ────────────────────────────────────────────────────
df3 = df2 %>%
  dplyr::select(-c(which(names(df2) == "Band_neutrophils") : which(names(df2) == "age_group"))) %>%
  dplyr::mutate(album_id = ifelse(!is.na(album_id), album_id, ID),
                year = ifelse(!is.na(year) & !year=="", year,
                              ifelse(cohort == 1, "Thailand",
                                     ifelse(cohort == 2, "MLL",
                                            ifelse(cohort == 3, "Croatia",
                                                   ifelse(cohort == 4, "Cella", NA))))))
fwrite(df3, paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm_for_ssl_analyses.csv"))
