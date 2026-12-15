# ---------------------------------------------------------------------------
# 29. Link cytogenetics and genomics data to image morphology features
#
# Inputs:  xgb_cox_celltype_all_data.parquet (XGBoost-Cox predictions),
#          training/validation/test clinical CSVs (time_to_event),
#          clinical_data_combined_all_sites_with_image_data.rds (patient IDs),
#          ELN.rds (AML), IPSSR.rds (MDS)
# Outputs: mutations/cytogenetics CSVs, Wilcoxon RDS files,
#          balloon plot PNGs per disease (AML, MDS)
# ---------------------------------------------------------------------------

source("mounts/research/src/Rfunctions/library.R")

myhclust <- function(x){
  cor <- cor(as.matrix(x), method="spearman", use="pairwise.complete.obs")
  cor2 <- as.dist(1-cor)
  hclust(d=cor2, method="ward.D2")
}

source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# ── Main feature matrix (all splits combined) ──────────────────────────────
df <- read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_all_data.parquet")

# ── Join time_to_event from clinical CSVs ──────────────────────────────────
read_clin <- function(fname) {
  read.csv(file.path("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data", fname),
           colClasses = c(year = "character", album_id = "character")) |>
    mutate(year     = trimws(year),
           album_id = trimws(album_id)) |>
    dplyr::select(year, album_id, time_to_event)
}
tte <- bind_rows(
  read_clin("training_set_clinical.csv"),
  read_clin("validation_set_clinical.csv"),
  read_clin("test_set_clinical.csv")
)
df <- df |>
  left_join(tte, by = c("year", "album_id"))

write_parquet(df, "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_all_data.parquet")
df_valtest <- df |> filter(split %in% c("validation", "test"))


# ── Loop over diseases ─────────────────────────────────────────────────────
diseases = c("MDS", "AML")
for (i in diseases) {

  df = df_valtest

  id <- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds") %>%
    mutate(album_id = ifelse(is.na(album_id), ID, album_id),
           year = ifelse(cohort==4 & sampletype=="Cella", "Cella",
                         ifelse(cohort==1, "Thailand",
                                ifelse(cohort==2, "MLL",
                                       ifelse(cohort==3, "Croatia", year))))) %>%
    distinct() %>%
    dplyr::select(year, album_id, ID, date_of_sampling, henkilotunnus)
  df = df %>%
    dplyr::left_join(id)

  # ── Molecular genetics ────────────────────────────────────────────────────
  if (i %in% c("AML", "de novo AML")) {
    mut = readRDS("mounts/research/husdatalake/disease/processed_data/AML/ELN.rds") %>%
      dplyr::filter(henkilotunnus %in% df$henkilotunnus)

    chrms = mut %>%
      dplyr::select(which(names(mut) == "henkilotunnus") : ((which(names(mut) == "ABL1")-1)), translocation3, translocation11, complex_karyotype, monosomal_karyotype, karyotype_HR) %>%
      dplyr::mutate_at(.vars = c("translocation3", "translocation11", "complex_karyotype", "monosomal_karyotype", "karyotype_HR"), function(x) ifelse(is.na(x), NA,
                                                                                                                                                      ifelse(x==1, "POS", "NEG")))

  } else if (i %in% c("MDS")) {
    mut = readRDS("mounts/research/husdatalake/disease/processed_data/MDS/IPSSR.rds") %>%
      dplyr::filter(henkilotunnus %in% df$henkilotunnus)

    chrms = mut %>%
      dplyr::select(which(names(mut) == "henkilotunnus") : ((which(names(mut) == "ABL1")-1)), translocation3, translocation11, complex_karyotype, monosomal_karyotype, karyotype_HR) %>%
      dplyr::mutate_at(.vars = c("translocation3", "translocation11", "complex_karyotype", "monosomal_karyotype", "karyotype_HR"), function(x) ifelse(is.na(x), NA,
                                                                                                                                                      ifelse(x==1, "POS", "NEG")))
  }

  # ── Composite mutation groups ──────────────────────────────────────────────
  mut = mut %>%
    dplyr::mutate(None = ifelse(is.na(None) & !is.na(ASXL1), "NEG", None)) %>%
    mutate(CHIP_mutations = ifelse(DNMT3A == "POS" |
                                     TET2 == "POS" |
                                     JAK2 == "POS" |
                                     ASXL1 == "POS" |
                                     TP53 == "POS", "POS", "NEG"),
           FLT3_mutations = ifelse(FLT3_TKD == "POS" |
                                     FLT3_ITD == "POS", "POS", "NEG"),
           IDH_mutations = ifelse(IDH1 == "POS" |
                                    IDH2 == "POS", "POS", "NEG"),
           JAK_mutations = ifelse(JAK1 == "POS" |
                                    JAK2 == "POS" |
                                    JAK3 == "POS", "POS", "NEG"),
           CpG_mutations = ifelse(DNMT3A == "POS" |
                                    IDH1 == "POS" |
                                    IDH2 == "POS" |
                                    TET2 == "POS", "POS", "NEG"),
           Transcription_mutations = ifelse(CEBPA == "POS" |
                                              RUNX1 == "POS" |
                                              GATA2 == "POS" |
                                              WT1 == "POS", "POS", "NEG"),
           Spliceosome_mutations = ifelse(SRSF2 == "POS" |
                                            ZRSR2 == "POS" |
                                            SF3B1 == "POS" |
                                            U2AF1 == "POS", "POS", "NEG"),
           MDS_related_mutations = ifelse(SRSF2 == "POS" |
                                            ASXL1 == "POS" |
                                            BCOR == "POS" |
                                            EZH2 == "POS" |
                                            STAG2 == "POS" |
                                            ZRSR2 == "POS" |
                                            SF3B1 == "POS" |
                                            U2AF1 == "POS", "POS", "NEG"),
           chromatin_cohesin_mutations = ifelse(ASXL1 == "POS" |
                                                  BCOR == "POS" |
                                                  EZH2 == "POS" |
                                                  RAD21 == "POS" |
                                                  STAG2 == "POS" |
                                                  PHF6 == "POS", "POS", "NEG"),
           RTK_RAS_mutations = ifelse(FLT3_TKD == "POS" |
                                        FLT3_ITD == "POS" |
                                        NF1 == "POS" |
                                        CBL == "POS" |
                                        KIT == "POS" |
                                        KRAS == "POS" |
                                        NRAS == "POS" |
                                        PTPN11 == "POS", "POS", "NEG"),
           NPM1_FLT3_mutations = ifelse(NPM1 == "POS" & FLT3_mutations == "POS", "POS", "NEG"),
           BCOR_mutations = ifelse(BCOR == "POS" | BCORL1 == "POS", "POS", "NEG"),
           GATA_mutations = ifelse(GATA1 == "POS" |
                                     GATA2 == "POS", "POS", "NEG"),
           RAS_mutations = ifelse(KRAS == "POS" |
                                    NRAS == "POS", "POS", "NEG"))

  muts = mut %>%
    dplyr::select(henkilotunnus, which(names(mut) == "ABL1") : which(names(mut) == "ZRSR2"), contains("_mutations"))

  # ── Retain alterations with ≥ n1 POS cases ────────────────────────────────
  count_pos_per_column <- function(df) {
    sapply(df, function(x) sum(x == "POS", na.rm=TRUE))
  }

  n1 = 4

  chrm_pos_counts = count_pos_per_column(chrms)
  chrm_pos_counts = chrm_pos_counts[chrm_pos_counts>=n1]
  chrm_pos_counts = chrm_pos_counts[names(chrm_pos_counts)[grep(pattern = "der_", x = names(chrm_pos_counts), invert = TRUE)]]

  mut_pos_counts = count_pos_per_column(muts)
  mut_pos_counts = mut_pos_counts[mut_pos_counts>=n1]

  df_c = df %>%
    dplyr::inner_join(chrms %>% dplyr::select(henkilotunnus, all_of(names(chrm_pos_counts))))
  df_c = df_c %>%
    dplyr::select(-contains("t_11q_3"), -starts_with("der"))
  df_m = df %>%
    dplyr::inner_join(muts %>% dplyr::select(henkilotunnus, all_of(names(mut_pos_counts))))

  fwrite(df_m, paste0(export, "/mutations_lab_", i, ".csv"))
  fwrite(df_c, paste0(export, "/chromosomes_lab_", i, ".csv"))
}


# ── Combine across diseases ────────────────────────────────────────────────
df_m = bind_rows(fread(paste0(export, "/mutations_lab_AML.csv")),
                 fread(paste0(export, "/mutations_lab_MDS.csv")))
df_c = bind_rows(fread(paste0(export, "/chromosomes_lab_AML.csv")),
                 fread(paste0(export, "/chromosomes_lab_MDS.csv")))

fwrite(df_m %>%
         dplyr::select(year, album_id, date_of_sampling, which(names(df_m)=="henkilotunnus"):ncol(df_m)), paste0(export, "/preleukemia_mutations.csv"))
fwrite(df_c %>%
         dplyr::select(year, album_id, date_of_sampling, which(names(df_c)=="henkilotunnus"):ncol(df_c)), paste0(export, "/preleukemia_cytogenetics.csv"))

# Keep the last (most recent) sample per patient
df_m0 = fread(paste0(export, "/preleukemia_mutations.csv")) %>%
  arrange(desc(date_of_sampling)) %>%
  group_by(henkilotunnus) %>%
  dplyr::slice(1) %>%
  ungroup() %>%
  dplyr::select(-date_of_sampling)
df_c0 = fread(paste0(export, "/preleukemia_cytogenetics.csv")) %>%
  arrange(desc(date_of_sampling)) %>%
  group_by(henkilotunnus) %>%
  dplyr::slice(1) %>%
  ungroup() %>%
  dplyr::select(-date_of_sampling)

df_m0[df_m0==""] = NA
df_c0[df_c0==""] = NA


# ── Wilcoxon tests ─────────────────────────────────────────────────────────

clin = bind_rows(
  readxl::read_xlsx("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined.xlsx") %>%
    dplyr::select(cohort, ID, AML, MDS),
  readxl::read_xlsx("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_HUS_only.xlsx") %>%
    dplyr::select(cohort, year, album_id, ID, AML, MDS)) %>%
  dplyr::filter(!(is.na(AML) & is.na(MDS))) %>%
  mutate(album_id = ifelse(!is.na(album_id), album_id, ID),
         year = ifelse(!is.na(year), year,
                       ifelse(cohort==1, "MLL",
                              ifelse(cohort==2, "Thailand",
                                     ifelse(cohort==3, "Croatia", "Cella"))))) %>%
  dplyr::select(-c(ID, cohort))
labels = rbind(read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_test_predictions.csv"),
               read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/xgb_cox_celltype_validation_predictions.csv"))
labels = labels %>%
  dplyr::left_join(clin) %>%
  distinct() %>%
  dplyr::mutate(disease = ifelse(MDS==1, "MDS",
                                 ifelse(AML==1, "AML", "other")))

# Exclude rare/composite karyotype groups and highly correlated mutation composites
chrm_pos_counts = chrm_pos_counts[grep(pattern = "trisomy21|karyotype_HR", x = names(chrm_pos_counts), invert = TRUE)]
mut_pos_counts = mut_pos_counts[grep(pattern = "Transcription|JAK_mut|IDH_mu|CpG|MDS_rel|^RAS_mu|FLT3_mu", x = names(mut_pos_counts), invert = TRUE)]

# Top SHAP SSL features to test
ssl_features = fread("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost_cox/top_25_shap.csv") %>%
  dplyr::filter(str_detect(variable, "X|frac")) %>%
  pull(variable)

for (disease1 in c("AML", "MDS")) {

  labels1 = labels %>%
    dplyr::filter(disease == disease1) %>%
    dplyr::select(year, album_id)

  features1 = df_valtest %>%
    dplyr::inner_join(labels1) %>%
    dplyr::select(year, album_id, !!ssl_features)

  # ── Retain alterations present in this disease subset ─────────────────────
  df_c01 = count_pos_per_column(df_c0 %>% dplyr::inner_join(labels1))
  df_c01 = df_c01[df_c01>=3]
  chrm_pos_counts01 = chrm_pos_counts[names(chrm_pos_counts) %in% names(df_c01)]

  df_m01 = count_pos_per_column(df_m0 %>% dplyr::inner_join(labels1))
  df_m01 = df_m01[df_m01>=3]
  mut_pos_counts01 = mut_pos_counts[names(mut_pos_counts) %in% names(df_m01)]

  test_prob = features1 %>%
    mutate(sample_id = paste0(album_id, "_", year)) %>%
    left_join(
      df_valtest %>%
        mutate(sample_id = paste0(album_id, "_", year)) %>%
        dplyr::select(sample_id, true_label, time_to_event, age)
    ) %>%
    mutate(event = true_label)

  df1 = df_m0 %>%
    left_join(df_c0) %>%
    dplyr::mutate(album_id = as.character(album_id)) %>%
    dplyr::inner_join(test_prob) %>%
    distinct()

  df1 <- reshape2::melt(df1,
                        measure.vars = ssl_features, variable.name = "var", value.name = "tulos_norm")

  # ── Wilcoxon loop — karyotypes ─────────────────────────────────────────────
  pvalue_df_chrms <- data.frame()

  df_c = df1 %>%
    dplyr::select(c(year, album_id, henkilotunnus, names(chrm_pos_counts01),
                    var, tulos_norm))

  for (lab1 in 1:length(ssl_features)) {
    print(paste0(lab1, "/", length(ssl_features)))
    df_c1 = df_c %>%
      dplyr::filter(var == ssl_features[lab1]) %>%
      dplyr::mutate(tulos_norm_scaled = scales::rescale(tulos_norm, to = c(0,1)))

    # Skip alterations with no NEG or no POS observations
    ignore_variables1 <- lapply(names(chrm_pos_counts), function(x) max(df_c1$tulos_norm[df_c1[[x]] == "NEG"], na.rm=TRUE))
    ignore_variables1 <- names(chrm_pos_counts)[ignore_variables1 == "-Inf"]
    chrm_pos_counts1 <- names(chrm_pos_counts)[!names(chrm_pos_counts) %in% ignore_variables1]
    ignore_variables1 <- lapply(names(chrm_pos_counts), function(x) max(df_c1$tulos_norm[df_c1[[x]] == "POS"], na.rm=TRUE))
    ignore_variables1 <- names(chrm_pos_counts)[ignore_variables1 == "-Inf"]
    chrm_pos_counts1 <- chrm_pos_counts1[!chrm_pos_counts1 %in% ignore_variables1]

    if (length(chrm_pos_counts1) > 0) {
      ## Two-sided, unpaired Mann-Whitney U test with BH correction
      multiple_t_tests_p_value <- lapply(chrm_pos_counts1, function(x) wilcox.test(df_c1$tulos_norm ~ df_c1[[x]], na.rm=TRUE))
      pvalue <- data.frame(p.value = sapply(multiple_t_tests_p_value, getElement, name = "p.value"))
      pvalue_df1 <- pvalue %>% data.frame() %>% mutate(
        p_adjusted = p.adjust(p = as.matrix(pvalue), method = "BH"),
        median0 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm, na.rm=TRUE))),
        median2 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm[df_c1[[x]] == "POS"], na.rm=TRUE))),
        median1 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm[df_c1[[x]] == "NEG"], na.rm=TRUE))),
        median2_0 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm_scaled[df_c1[[x]] == "POS"], na.rm=TRUE))),
        median1_0 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm_scaled[df_c1[[x]] == "NEG"], na.rm=TRUE))),
        n_pos = lapply(chrm_pos_counts1, function(x) sum(df_c1[[x]] == "POS", na.rm=TRUE)),
        n_neg = lapply(chrm_pos_counts1, function(x) sum(df_c1[[x]] == "NEG", na.rm=TRUE))
      ) %>%
        rownames_to_column() %>%
        mutate(rowname = unique(df_c1$var)[1],
               gene = chrm_pos_counts1) %>%
        rename(Lab = rowname,
               pvalue = p.value) %>%
        arrange(pvalue)
      rownames(pvalue_df1) = NULL

      for (h in ignore_variables1) {
        pvalue_df2 = pvalue_df1[1,]
        pvalue_df2[1, ] <- NA
        pvalue_df2 = pvalue_df2 %>%
          dplyr::mutate(gene = h,
                        Lab = unique(df1$var)[lab1])
        pvalue_df1 <- rbind(pvalue_df1, pvalue_df2)
      }

      pvalue_df_chrms <- rbind(pvalue_df_chrms, pvalue_df1) %>%
        dplyr::filter(!is.na(pvalue))
    }
  }

  # ── Wilcoxon loop — mutations ──────────────────────────────────────────────
  pvalue_df_muts <- data.frame()

  df_m = df1 %>%
    dplyr::select(c(year, album_id, henkilotunnus, names(mut_pos_counts01),
                    var, tulos_norm))

  for (lab1 in 1:length(ssl_features)) {
    print(paste0(lab1, "/", length(ssl_features)))
    df_m1 = df_m %>%
      dplyr::filter(var == ssl_features[lab1]) %>%
      dplyr::mutate(tulos_norm_scaled = scales::rescale(tulos_norm, to = c(0,1)))

    ignore_variables1 <- lapply(names(mut_pos_counts), function(x) max(df_m1$tulos_norm[df_m1[[x]] == "NEG"], na.rm=TRUE))
    ignore_variables1 <- names(mut_pos_counts)[ignore_variables1 == "-Inf"]
    mut_pos_counts1 <- names(mut_pos_counts)[!names(mut_pos_counts) %in% ignore_variables1]
    ignore_variables1 <- lapply(names(mut_pos_counts), function(x) max(df_m1$tulos_norm[df_m1[[x]] == "POS"], na.rm=TRUE))
    ignore_variables1 <- names(mut_pos_counts)[ignore_variables1 == "-Inf"]
    mut_pos_counts1 <- mut_pos_counts1[!mut_pos_counts1 %in% ignore_variables1]

    if (length(mut_pos_counts1) > 0) {
      multiple_t_tests_p_value <- lapply(mut_pos_counts1, function(x) wilcox.test(df_m1$tulos_norm ~ df_m1[[x]], na.rm=TRUE))
      pvalue <- data.frame(p.value = sapply(multiple_t_tests_p_value, getElement, name = "p.value"))
      pvalue_df1 <- pvalue %>% data.frame() %>% mutate(
        p_adjusted = p.adjust(p = as.matrix(pvalue), method = "BH"),
        median0 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm, na.rm=TRUE))),
        median2 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm[df_m1[[x]] == "POS"], na.rm=TRUE))),
        median1 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm[df_m1[[x]] == "NEG"], na.rm=TRUE))),
        median2_0 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm_scaled[df_m1[[x]] == "POS"], na.rm=TRUE))),
        median1_0 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm_scaled[df_m1[[x]] == "NEG"], na.rm=TRUE))),
        n_pos = lapply(mut_pos_counts1, function(x) sum(df_m1[[x]] == "POS", na.rm=TRUE)),
        n_neg = lapply(mut_pos_counts1, function(x) sum(df_m1[[x]] == "NEG", na.rm=TRUE))
      ) %>%
        rownames_to_column() %>%
        mutate(rowname = unique(df_m1$var)[1],
               gene = mut_pos_counts1,
               gene = gsub("chroma", "Chroma", gene),
               gene = gsub("_", " ", gene)) %>%
        rename(Lab = rowname,
               pvalue = p.value) %>%
        arrange(pvalue)
      rownames(pvalue_df1) = NULL

      for (h in ignore_variables1) {
        pvalue_df2 = pvalue_df1[1,]
        pvalue_df2[1, ] <- NA
        pvalue_df2 = pvalue_df2 %>%
          dplyr::mutate(gene = h,
                        Lab = unique(df1$var)[lab1])
        pvalue_df1 <- rbind(pvalue_df1, pvalue_df2)
      }

      pvalue_df_muts <- rbind(pvalue_df_muts, pvalue_df1) %>%
        dplyr::filter(!is.na(pvalue))
    }
  }

  saveRDS(pvalue_df_chrms, paste0(export, "/wilcoxon_chromosomes_", disease1, ".rds"))
  saveRDS(pvalue_df_muts, paste0(export, "/wilcoxon_mutations_", disease1, ".rds"))


  # ── Balloon plots ──────────────────────────────────────────────────────────

  pvalue_df_chrms = readRDS(paste0(export, "/wilcoxon_chromosomes_", disease1, ".rds")) %>%
    dplyr::mutate(
      gene = gsub("trisomy", "+",
                  gsub("_", ",",
                       gsub("-y", "-Y",
                            gsub("(monosomy|monosomy_)", "-",
                                 gsub("_kar", " kar",
                                      gsub("karyotype_HR", "High-risk karyotype",
                                           gsub("translocation", "t(",
                                                gsub("t_", "t(",
                                                     gsub("inv_", "inv(",
                                                          gsub("none", "Normal karyotype",
                                                               gsub("del_", "del(", gene))))))))))),
      gene = ifelse(str_detect(gene, "(^(t\\(|inv|del))"), paste0(gene, ")"), gene),
      gene = gsub("mono", "Mono",
                  gsub("com", "Com",
                       gsub("t\\(3\\)", "t(3,)",
                            gsub("t\\(11\\)", "t(11,)", gene))))
    )

  pvalue_df_muts = readRDS(paste0(export, "/wilcoxon_mutations_", disease1, ".rds")) %>%
    dplyr::mutate(gene = ifelse(gene == "None", "No mutation", gsub("FLT3_", "FLT3-", gene)))
  pvalue_df_chrms = rbind(pvalue_df_chrms, pvalue_df_muts)

  # ── Compute fold-change and -log10 P ──────────────────────────────────────
  pvalue_df_chrm3 <- pvalue_df_chrms %>%
    mutate(FC = ifelse(median1_0 == 0 & median2_0 == 0, 1,
                       ifelse(median2_0 == 0, 1/median1_0+1,
                              ifelse(median1_0 == 0, median2_0+1, median2_0/median1_0)))) %>%
    mutate(
      neg_log10_p = -log10(pvalue),
      neg_log10_p_adj = -log10(pvalue),
      p_adjusted_cat = ifelse(p_adjusted<0.001, 0.001,
                              ifelse(p_adjusted<0.01, 0.01,
                                     ifelse(p_adjusted<0.05, 0.05,
                                            ifelse(p_adjusted<0.1, 0.1, "ns")))),
      pvalue_cat = ifelse(pvalue<0.001, 0.001,
                          ifelse(pvalue<0.01, 0.01,
                                 ifelse(pvalue<0.05, 0.05,
                                        ifelse(pvalue<0.1, 0.1, "ns")))),
      FC_log = ifelse(FC == 0, NA,
                      ifelse(FC<0, log(-FC), log(FC))),
      neg_log10_p_adj = ifelse(is.na(FC_log), 0, neg_log10_p_adj))

  # Rename features for display
  pvalue_df_chrm3 = pvalue_df_chrm3 %>%
    dplyr::mutate(Lab = ifelse(Lab=="frac_band_neutrophil", "Bands (%)",
                               ifelse(Lab=="frac_segmented_neutrophil", "Segmented neutrophils (%, image)",
                                      ifelse(Lab=="frac_monocyte", "Monocytes (%)",
                                             ifelse(Lab=="frac_giant_platelet", "Giant platelets (%, image)", as.character(Lab))))))

  # ── Hierarchical clustering of alterations ────────────────────────────────
  pvalue_df_chrm1 = dcast(pvalue_df_chrm3 %>%
                            dplyr::mutate(
                              FC_log = ifelse(FC_log < -2, -2, ifelse(FC_log > 2, 2, FC_log)),
                              neg_log10_p_adj = ifelse(neg_log10_p_adj > 5, 5, neg_log10_p_adj),
                              FC = neg_log10_p_adj*FC_log) %>%
                            dplyr::distinct(Lab, gene, FC), gene~Lab, value.var = "FC")
  dist_matrix <- dist(pvalue_df_chrm1[,2:ncol(pvalue_df_chrm1)], method = "euclidean")
  hclust_result <- myhclust(dist_matrix)
  ordered_columns1 <- hclust_result$order
  cols1 = ifelse(pvalue_df_chrm1$gene[ordered_columns1] %in% unique(pvalue_df_muts$gene), "black", "#a6761d")

  if (length(ordered_columns1) > 2) {
    png(filename = paste0(results, "/Balloonplot_chromosomes_clusters_", disease1, ".png"), width = 6, height = 6, units = "in", res = 600)
    plot(hclust_result)
    dev.off()
  }

  # ── Hierarchical clustering of features ───────────────────────────────────
  pvalue_df_chrm2 = dcast(pvalue_df_chrm3 %>%
                            dplyr::mutate(
                              FC_log = ifelse(FC_log < -2, -2, ifelse(FC_log > 2, 2, FC_log)),
                              neg_log10_p_adj = ifelse(neg_log10_p_adj > 5, 5, neg_log10_p_adj),
                              FC = neg_log10_p_adj*FC_log) %>%
                            dplyr::distinct(Lab, gene, FC), Lab~gene, value.var = "FC")
  dist_matrix <- dist(pvalue_df_chrm2[,2:ncol(pvalue_df_chrm2)], method = "euclidean")
  hclust_result <- myhclust(dist_matrix)
  ordered_columns2 <- hclust_result$order

  # Cap FC_log to ±1.5 for display
  pvalue_df_chrm3 = pvalue_df_chrm3 %>%
    dplyr::mutate(
      FC_log = ifelse(FC_log < -1.5, -1.5, ifelse(FC_log > 1.5, 1.5, FC_log)))

  # ── Balloon plot ───────────────────────────────────────────────────────────
  p <- ggballoonplot(pvalue_df_chrm3, x = "Lab", y = "gene",
                     fill = "FC_log",
                     size = "neg_log10_p_adj",
                     ggtheme = theme_bw()) +
    scale_size(breaks = c(-log10(0.05), -log10(0.01), -log10(0.001)),
               labels = c("<0.05", "<0.01", "<0.001"),
               range = c(2, 10),
               limits = c(-log10(0.05), max(pvalue_df_chrm3$neg_log10_p_adj, na.rm = TRUE))) +
    scale_x_discrete(limits = names(pvalue_df_chrm1)[2:ncol(pvalue_df_chrm1)][ordered_columns2]) +
    scale_y_discrete(limits = names(pvalue_df_chrm2)[2:ncol(pvalue_df_chrm2)][ordered_columns1]) +
    ylab("") +
    xlab("Cell embeddings") +
    scale_fill_gradient2(low = "blue", mid = "white", high = "red",
                         breaks = c(-1, -0.5, 0, 0.5, 1),
                         midpoint = 0) +
    guides(size = guide_legend(title="LOG10 P", nrow = 1, title.vjust = 0.5),
           fill = guide_colorbar(title="LOG10 FC", title.vjust = 0.75)) +
    theme(axis.title.y = element_text(size=12, colour="black", face="bold", angle = 90),
          axis.text.x = element_text(colour="black", angle=45, hjust=1),
          axis.title.x = element_text(size=12, colour="black", face="bold"),
          axis.text.y = element_text(colour=cols1),
          panel.background = element_rect(fill='transparent', color = NA),
          rect = element_rect(fill = "transparent"),
          legend.position = "bottom", legend.box="horizontal", legend.margin=margin()); p
  ggsave(plot = p, bg = "white", filename = paste0(results, "/Balloonplot_chromosomes_", disease1, ".png"), width = 8, height = (floor(length(unique(pvalue_df_chrm3$gene))/5)+3.5), units = "in", dpi = 600)
}
