# ---------------------------------------------------------------------------
# 22. Link cytogenetics and mutation data to image morphology features
#
# Inputs:  XGBoost predictions, cytogenetics/mutation tables (ELN, IPSSR)
#          image feature parquet and train/val/test CSVs
# Outputs: per-disease Wilcoxon RDS files and balloon plot PNGs
# ---------------------------------------------------------------------------

# Link cytogenetics and genomics data to prediction accuracy
## The idea is to estimate how much any given mutation affects pre-leukemia lab values

# Libraries
source("mounts/research/src/Rfunctions/library.R")

myhclust <- function(x){
  cor <- cor(as.matrix(x), method="spearman", use="pairwise.complete.obs")
  cor2 <- as.dist(1-cor)
  hclust(d=cor2, method="ward.D2")
}

# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# Loop over diseases
diseases = c("MDS", "AML")
for (i in diseases) {
  
  # Collect data for disease
  df = arrow::read_parquet("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_test.parquet")
  df1 = arrow::read_parquet("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_val.parquet")
  df = bind_rows(df, df1)
  rm(df1)
  
  id = readxl::read_xlsx("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/clinical_data_combined_all_sites_all_samples.xlsx") %>%
    mutate(year = ifelse(is.na(year), "Cella", year),
           album_id = ifelse(!is.na(album_id), album_id, ID)) %>%
    dplyr::select(year, album_id, ID, date_of_sampling, henkilotunnus)
  df = df %>%
    dplyr::left_join(id)
  
  # Molecular genetics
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
  
  
  # Edit none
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
  
  # Mutation data
  muts = mut %>%
    dplyr::select(henkilotunnus, which(names(mut) == "ABL1") : which(names(mut) == "ZRSR2"), contains("_mutations"),
    )
  
  
  ## Keep columns with ≥10 POS
  # Function to count POS per column
  count_pos_per_column <- function(df) {
    sapply(df, function(x) sum(x == "POS", na.rm=TRUE))
  }
  
  # Minimum number of POS observations required to keep an alteration
  n1 = 4
  
  
  ## Chromosomes
  chrm_pos_counts = count_pos_per_column(chrms)
  chrm_pos_counts = chrm_pos_counts[chrm_pos_counts>=n1]
  chrm_pos_counts = chrm_pos_counts[names(chrm_pos_counts)[grep(pattern = "der_", x = names(chrm_pos_counts), invert = TRUE)]]
  ## Mutations
  mut_pos_counts = count_pos_per_column(muts)
  mut_pos_counts = mut_pos_counts[mut_pos_counts>=n1]
  
  # Combine
  df_c = df %>%
    dplyr::inner_join(chrms %>% dplyr::select(henkilotunnus, all_of(names(chrm_pos_counts))))
  
  df_c = df_c %>%
    dplyr::select(-contains("t_11q_3"), -starts_with("der"))
  df_m = df %>%
    dplyr::inner_join(muts %>% dplyr::select(henkilotunnus, all_of(names(mut_pos_counts))))

  # Save
  fwrite(df_m, paste0(export, "/mutations_lab_", i, ".csv"))
  fwrite(df_c, paste0(export, "/chromosomes_lab_", i, ".csv"))
  
}


# Combine
df_m = bind_rows(fread(paste0(export, "/mutations_lab_AML.csv")),
                 fread(paste0(export, "/mutations_lab_MDS.csv")))
df_c = bind_rows(fread(paste0(export, "/chromosomes_lab_AML.csv")),
                 fread(paste0(export, "/chromosomes_lab_MDS.csv")))


# Save
fwrite(df_m %>%
         dplyr::select(year, album_id, date_of_sampling, which(names(df_m)=="henkilotunnus"):ncol(df_m)), paste0(export, "/preleukemia_mutations.csv"))
fwrite(df_c %>%
         dplyr::select(year, album_id, date_of_sampling, which(names(df_c)=="henkilotunnus"):ncol(df_c)), paste0(export, "/preleukemia_cytogenetics.csv"))

# Read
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

# "" to NA
df_m0[df_m0==""] = NA
df_c0[df_c0==""] = NA


############## WILCOXON TESTS ##############


# Data
data = read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
labels = read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/val&test_with_disease.csv")
features = arrow::read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/image_features_celltype.parquet")
test_prob0 = read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgboost_predictions.csv")

chrm_pos_counts = chrm_pos_counts[grep(pattern = "trisomy21|karyotype_HR", x = names(chrm_pos_counts), invert = TRUE)]
mut_pos_counts = mut_pos_counts[grep(pattern = "Transcription|JAK_mut|IDH_mu|CpG|MDS_rel|^RAS_mu|FLT3_mu", x = names(mut_pos_counts), invert = TRUE)]


# Loop
for (disease1 in c("AML", "MDS")) {
  
  # Select disease
  labels1 = labels %>%
    dplyr::filter(disease == disease1) %>%
    dplyr::select(year, album_id)
  
  features1 = features %>%
    dplyr::inner_join(labels1) %>%
    dplyr::select(year, album_id, X17_MONOCYTE_mean, X29_SEGMENTED_NEUTROPHIL_p95, X138_MONOCYTE_mean,
                  X295_SEGMENTED_NEUTROPHIL_p95, X138_MONOCYTE_mean, X138_MONOCYTE_p95,
                  X101_LYMPHOCYTE_p05, X372_EOSINOPHIL_mean, X347_SEGMENTED_NEUTROPHIL_p05, X139_SEGMENTED_NEUTROPHIL_p95,
                  X87_MONOCYTE_p05) %>%
    dplyr::inner_join(test_prob0 %>% dplyr::select(year, album_id, split))
  
  
  # Keep only common alterations
  ## Chr
  df_c01 = count_pos_per_column(df_c0 %>%
                                  dplyr::inner_join(labels1))
  df_c01 = df_c01[df_c01>=3]
  chrm_pos_counts01 = chrm_pos_counts[names(chrm_pos_counts) %in% names(df_c01)]
  ## Mut
  df_m01 = count_pos_per_column(df_m0 %>%
                                  dplyr::inner_join(labels1))
  df_m01 = df_m01[df_m01>=3]
  mut_pos_counts01 = mut_pos_counts[names(mut_pos_counts) %in% names(df_m01)]
  
  
  ## Only test set
  test_prob = features1 %>%
    mutate(sample_id = paste0(album_id, "_", year)) %>%
    left_join(
      data %>% select(sample_id, time, time_to_event, group, age)
    ) %>%
    mutate(event = ifelse(time > 0, 1, 0))


  # Process
  df1 = df_m0 %>%
    left_join(df_c0) %>%
    dplyr::mutate(album_id = as.character(album_id)) %>%
    dplyr::inner_join(test_prob) %>%
    distinct()
  
  
  # Reshape
  ssl_features = c("X17_MONOCYTE_mean", "X29_SEGMENTED_NEUTROPHIL_p95", "X138_MONOCYTE_mean",
                   "X295_SEGMENTED_NEUTROPHIL_p95", "X138_MONOCYTE_mean", "X138_MONOCYTE_p95",
                   "X101_LYMPHOCYTE_p05", "X372_EOSINOPHIL_mean", "X347_SEGMENTED_NEUTROPHIL_p05", "X139_SEGMENTED_NEUTROPHIL_p95",
                   "X87_MONOCYTE_p05")
  
  df1 <- reshape2::melt(df1, 
                        measure.vars = ssl_features, variable.name = "var", value.name = "tulos_norm")
  
  
  # Loop karyotypes
  pvalue_df_chrms <- data.frame()
  
  df_c = df1 %>%
    dplyr::select(c(year, album_id, henkilotunnus, names(chrm_pos_counts01),
                    var, tulos_norm))
  
  for (lab1 in 1:length(ssl_features)) {
    print(paste0(lab1, "/", length(ssl_features)))
    df_c1 = df_c %>%
      dplyr::filter(var == ssl_features[lab1]) %>%
      dplyr::mutate(tulos_norm_scaled = scales::rescale(tulos_norm, to = c(0,1)))
    
    # Ignore variables with all NEGs
    ignore_variables1 <- lapply(names(chrm_pos_counts), function(x) max(df_c1$tulos_norm[df_c1[[x]] == "NEG"], na.rm=TRUE))
    ignore_variables1 <- names(chrm_pos_counts)[ignore_variables1 == "-Inf"]
    chrm_pos_counts1 <- names(chrm_pos_counts)[!names(chrm_pos_counts) %in% ignore_variables1]
    ignore_variables1 <- lapply(names(chrm_pos_counts), function(x) max(df_c1$tulos_norm[df_c1[[x]] == "POS"], na.rm=TRUE))
    ignore_variables1 <- names(chrm_pos_counts)[ignore_variables1 == "-Inf"]
    chrm_pos_counts1 <- chrm_pos_counts1[!chrm_pos_counts1 %in% ignore_variables1]
    
    
    if (length(chrm_pos_counts1) > 0) {
      ## Multiple comparison (two-sided, unpaired, Mann-Whitney U test)
      multiple_t_tests_p_value <- NULL
      multiple_t_tests_p_value <- lapply(chrm_pos_counts1, function(x) wilcox.test(df_c1$tulos_norm ~ df_c1[[x]], na.rm=TRUE))
      ### P-values can be extracted from the result object
      pvalue <- data.frame(p.value = sapply(multiple_t_tests_p_value, getElement, name = "p.value"))
      ### Create a matrix and dataframe of the p-values
      pvalue_df1 <- pvalue %>% data.frame() %>% mutate(
        #### Add the p values to a new dataframe
        p_adjusted = p.adjust(p = as.matrix(pvalue), method = "BH"),
        #### Add also the t values, 95%CI to the same dataframe
        median0 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm, na.rm=TRUE))),
        median2 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm[df_c1[[x]] == "POS"], na.rm=TRUE))),
        median1 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm[df_c1[[x]] == "NEG"], na.rm=TRUE))),
        median2_0 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm_scaled[df_c1[[x]] == "POS"], na.rm=TRUE))),
        median1_0 = unlist(lapply(chrm_pos_counts1, function(x) median(df_c1$tulos_norm_scaled[df_c1[[x]] == "NEG"], na.rm=TRUE))),
        n_pos = lapply(chrm_pos_counts1, function(x) sum(df_c1[[x]] == "POS", na.rm=TRUE) ),
        n_neg = lapply(chrm_pos_counts1, function(x) sum(df_c1[[x]] == "NEG", na.rm=TRUE) )
      ) %>%
        ### Rownames to column
        rownames_to_column() %>%
        mutate(rowname = unique(df_c1$var)[1],
               gene = chrm_pos_counts1) %>%
        rename(Lab = rowname,
               pvalue = p.value) %>%
        arrange(pvalue)
      rownames(pvalue_df1) = NULL
      
      # Add ignored variables as NA
      for (h in ignore_variables1) {
        pvalue_df2 = pvalue_df1[1,]
        pvalue_df2[1, ] <- NA
        pvalue_df2 = pvalue_df2 %>%
          dplyr::mutate(gene = h,
                        Lab = unique(df1$var)[lab1])
        pvalue_df1 <- rbind(pvalue_df1, pvalue_df2)
      }
      
      # Save data
      pvalue_df_chrms <- rbind(pvalue_df_chrms, pvalue_df1) %>%
        dplyr::filter(!is.na(pvalue))
    }
    
  }
  
  
  # Loop mutations
  pvalue_df_muts <- data.frame()
  
  df_m = df1 %>%
    dplyr::select(c(year, album_id, henkilotunnus, names(mut_pos_counts01),
                    var, tulos_norm))
  
  for (lab1 in 1:length(ssl_features)) {
    print(paste0(lab1, "/", length(ssl_features)))
    df_m1 = df_m %>%
      dplyr::filter(var == ssl_features[lab1]) %>%
      dplyr::mutate(tulos_norm_scaled = scales::rescale(tulos_norm, to = c(0,1)))
    
    # Ignore variables with all NEGs
    ignore_variables1 <- lapply(names(mut_pos_counts), function(x) max(df_m1$tulos_norm[df_m1[[x]] == "NEG"], na.rm=TRUE))
    ignore_variables1 <- names(mut_pos_counts)[ignore_variables1 == "-Inf"]
    mut_pos_counts1 <- names(mut_pos_counts)[!names(mut_pos_counts) %in% ignore_variables1]
    ignore_variables1 <- lapply(names(mut_pos_counts), function(x) max(df_m1$tulos_norm[df_m1[[x]] == "POS"], na.rm=TRUE))
    ignore_variables1 <- names(mut_pos_counts)[ignore_variables1 == "-Inf"]
    mut_pos_counts1 <- mut_pos_counts1[!mut_pos_counts1 %in% ignore_variables1]
    
    if (length(mut_pos_counts1) > 0) {
      ## Multiple comparison (two-sided, unpaired, Mann-Whitney U test)
      multiple_t_tests_p_value <- NULL
      multiple_t_tests_p_value <- lapply(mut_pos_counts1, function(x) wilcox.test(df_m1$tulos_norm ~ df_m1[[x]], na.rm=TRUE))
      ### P-values can be extracted from the result object
      pvalue <- data.frame(p.value = sapply(multiple_t_tests_p_value, getElement, name = "p.value"))
      ### Create a matrix and dataframe of the p-values
      pvalue_df1 <- pvalue %>% data.frame() %>% mutate(
        #### Add the p values to a new dataframe
        p_adjusted = p.adjust(p = as.matrix(pvalue), method = "BH"),
        #### Add also the t values, 95%CI to the same dataframe
        median0 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm, na.rm=TRUE))),
        median2 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm[df_m1[[x]] == "POS"], na.rm=TRUE))),
        median1 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm[df_m1[[x]] == "NEG"], na.rm=TRUE))),
        median2_0 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm_scaled[df_m1[[x]] == "POS"], na.rm=TRUE))),
        median1_0 = unlist(lapply(mut_pos_counts1, function(x) median(df_m1$tulos_norm_scaled[df_m1[[x]] == "NEG"], na.rm=TRUE))),
        n_pos = lapply(mut_pos_counts1, function(x) sum(df_m1[[x]] == "POS", na.rm=TRUE) ),
        n_neg = lapply(mut_pos_counts1, function(x) sum(df_m1[[x]] == "NEG", na.rm=TRUE) )
      ) %>%
        ### Rownames to column
        rownames_to_column() %>%
        mutate(rowname = unique(df_m1$var)[1],
               gene = mut_pos_counts1,
               gene = gsub("chroma", "Chroma", gene),
               gene = gsub("_", " ", gene)) %>%
        rename(Lab = rowname,
               pvalue = p.value) %>%
        arrange(pvalue)
      rownames(pvalue_df1) = NULL
      
      # Add ignored variables as NA
      for (h in ignore_variables1) {
        pvalue_df2 = pvalue_df1[1,]
        pvalue_df2[1, ] <- NA
        pvalue_df2 = pvalue_df2 %>%
          dplyr::mutate(gene = h,
                        Lab = unique(df1$var)[lab1])
        pvalue_df1 <- rbind(pvalue_df1, pvalue_df2)
      }
      
      # Save data
      pvalue_df_muts <- rbind(pvalue_df_muts, pvalue_df1) %>%
        dplyr::filter(!is.na(pvalue))
    }
    
  }
  
  # Save
  saveRDS(pvalue_df_chrms, paste0(export, "/wilcoxon_chromosomes_", disease1, ".rds"))
  saveRDS(pvalue_df_muts, paste0(export, "/wilcoxon_mutations_", disease1, ".rds"))
  
  
  ############## PLOTS ##############


  # Read data
  pvalue_df_chrms = readRDS(paste0(export, "/wilcoxon_chromosomes_", disease1, ".rds")) %>%
    # Rename alterations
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
  
  
  # CHROMOSOMES
  # Prepare data for balloonplot
  ## Calculate FC and -log10 P value
  pvalue_df_chrm3 <- pvalue_df_chrms %>%
    mutate(FC = ifelse(median1_0 == 0 & median2_0 == 0, 1,
                       ifelse(median2_0 == 0, 1/median1_0+1,
                              ifelse(median1_0 == 0, median2_0+1, median2_0/median1_0)))) %>%
    mutate(
      neg_log10_p = -log10(pvalue),
      # neg_log10_p_adj = -log10(p_adjusted),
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
  
  
  ### WO
  
  # Hclusters
  ## CHROMOSOMES
  # Calculate the distance matrix using Euclidean distance
  pvalue_df_chrm1 = dcast(pvalue_df_chrm3 %>%
                            dplyr::mutate(
                              FC_log = ifelse(FC_log < -2, -2, ifelse(FC_log > 2, 2, FC_log)),
                              neg_log10_p_adj = ifelse(neg_log10_p_adj > 5, 5, neg_log10_p_adj),
                              FC = neg_log10_p_adj*FC_log) %>%
                            dplyr::distinct(Lab, gene, FC), gene~Lab, value.var = "FC")
  dist_matrix <- dist(pvalue_df_chrm1[,2:ncol(pvalue_df_chrm1)], method = "euclidean")
  # Perform hierarchical clustering using the ward.D2 method
  hclust_result <- myhclust(dist_matrix)
  # Get the order of columns based on the hierarchical clustering
  ordered_columns1 <- hclust_result$order
  cols1 = ifelse(pvalue_df_chrm1$gene[ordered_columns1] %in% unique(pvalue_df_muts$gene), "black", "#a6761d")

  if (length(ordered_columns1) > 2) {
    # Plot clusters
    png(filename = paste0(results, "/Balloonplot_chromosomes_clusters_", disease1, ".png"), width = 6, height = 6, units = "in", res = 300)
    plot(hclust_result)
    dev.off()
  }
  
  ### WO
  
  ## LABS
  # Compute the Euclidean distance between columns
  pvalue_df_chrm2 = dcast(pvalue_df_chrm3 %>%
                            dplyr::mutate(
                              FC_log = ifelse(FC_log < -2, -2, ifelse(FC_log > 2, 2, FC_log)),
                              neg_log10_p_adj = ifelse(neg_log10_p_adj > 5, 5, neg_log10_p_adj),
                              FC = neg_log10_p_adj*FC_log) %>%
                            dplyr::distinct(Lab, gene, FC), Lab~gene, value.var = "FC")
  dist_matrix <- dist(pvalue_df_chrm2[,2:ncol(pvalue_df_chrm2)], method = "euclidean")
  # Perform hierarchical clustering using the ward.D2 method
  hclust_result <- myhclust(dist_matrix)
  # Get the order of columns based on the hierarchical clustering
  ordered_columns2 <- hclust_result$order

  # Replace values lower than -3 with -3 and higher than 3 with 3
  pvalue_df_chrm3 = pvalue_df_chrm3 %>%
    dplyr::mutate(
      FC_log = ifelse(FC_log < -1.5, -1.5, ifelse(FC_log > 1.5, 1.5, FC_log)))
  
  # Balloonplot
  p <- ggballoonplot(pvalue_df_chrm3, x = "Lab", y = "gene",
                     fill = "FC_log",
                     size = "neg_log10_p_adj",
                     # size.range = c(1, 10),
                     ggtheme = theme_bw()) +
    scale_size(breaks = c(-log10(0.05), -log10(0.01), -log10(0.001)), #c(1, 2, 3),
               labels = c("<0.05", "<0.01", "<0.001"),
               range = c(2, 10),
               limits = c(-log10(0.05), max(pvalue_df_chrm3$neg_log10_p_adj, na.rm = TRUE))) +
    scale_x_discrete(limits = names(pvalue_df_chrm1)[2:ncol(pvalue_df_chrm1)][ordered_columns2]) +
    scale_y_discrete(limits = names(pvalue_df_chrm2)[2:ncol(pvalue_df_chrm2)][ordered_columns1]) +
    #ylab("Alteration") +
    ylab("") +
    xlab("Cell embeddings") +
    scale_fill_gradient2(low = "blue", mid = "white", high = "red",
                         breaks = c(-1, -0.5, 0, 0.5, 1),
                         midpoint = 0) +
    guides(size = guide_legend(title="LOG10 P", nrow = 1, title.vjust = 0.5),
           fill = guide_colorbar(title="LOG10 FC", title.vjust = 0.75)) +
    # font("xy.text", size = 10, color = "black", face="plain") +
    theme(axis.title.y = element_text(size=12, colour="black", face="bold", angle = 90),
          axis.text.x = element_text(colour="black", angle=45, hjust=1),
          axis.title.x = element_text(size=12, colour="black", face="bold"),
          # axis.text.y = element_text(colour="black"),
          axis.text.y = element_text(colour=cols1),
          panel.background = element_rect(fill='transparent', color = NA),
          rect = element_rect(fill = "transparent"),
          legend.position = "bottom", legend.box="horizontal", legend.margin=margin()); p
  ggsave(plot = p, bg = "white", filename = paste0(results, "/Balloonplot_chromosomes_", disease1, ".png"), width = 8, height = (floor(length(unique(pvalue_df_chrm3$gene))/5)+3.5), units = "in", dpi = 300)
  
}
