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

###################Whole set data processing#################################
# train_df <- read_parquet("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/train.parquet")
# val_df   <- read_parquet("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/val.parquet")
# test_df  <- read_parquet("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/test.parquet")


train <-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv")
sum(duplicated(train$subject_id))
val <-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv")
sum(duplicated(val$subject_id))
test <-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv")
sum(duplicated(test$subject_id))
df <- bind_rows(train, val, test)
df = df %>% mutate(event = ifelse(time > 0, 1, 0))



df$male <- ifelse(df$gender == "male", 1, 0)
# unique_samples<-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unique_samples.csv")
# df<- df %>%
#   filter(sample_id %in% unique_samples$sample_id)
#################### Test set data processin###############################
# test_df  <- read_parquet("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/test_with_all_data.parquet")
# 
# test_df <- test_df %>%
#   mutate(sample_id = paste0(album_id, "_", year))
# 
# test_df <- test_df %>%
#   left_join(df %>% select(sample_id, group),
#             by = "sample_id")

#test_prob<- read.csv("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/test_df_sample_with_prob.csv")
test_prob<-read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgboost_predictions.csv")
test_prob<- test_prob%>%
  mutate(sample_id = paste0(album_id, "_", year))
test_prob<- test_prob%>%
  filter(split=="test")
test_prob <- test_prob %>% select(-year, -album_id)



test<- test %>%
  inner_join(test_prob, by =  "sample_id")

# test<- test%>%
#   left_join(
#     test_prob %>%
#       select(sample_id, true_label, pred_class),
#     by = c("sample_ids" = "sample_id")
#   )


test <- test %>%
  mutate(
    result = case_when(
      true_label == 1 & pred_all == 1 ~ "TP",
      true_label == 0 & pred_all == 0 ~ "TN",
      true_label == 0 & pred_all == 1 ~ "FP",
      true_label == 1 & pred_all == 0 ~ "FN",
      TRUE ~ NA_character_  # for any missing values
    )
  )


test$group_p <- ifelse(test$pred_all == 1,
                          "predicted_pos",
                          "predicted_neg")
test$male <- ifelse(test$gender == "male", 1, 0)



###################################################
# whole data set#
###################################################

features <- c(
  age = "Age",
  male = "Sex (male)",
  hb = "Hemoglobin",
  wbc = "WBC",
  plt = "Platelet",
  mch = "MCH",
  mchc = "MCHC",
  mcv = "MCV",
  rdw = "RDW",
  ne = "Neutrophils",
  band = "Band Neutrophil",
  lym = "Lymphocytes",
  mo = "Monocytes",
  eo = "Eosinophils",
  ba = "Basophils"
)
my_order <- c("Age","Sex (male)","Hemoglobin","WBC","Platelet","MCH","MCHC", "MCV","RDW","Neutrophils", 
              "Band Neutrophil","Lymphocytes","Monocytes","Eosinophils", "Basophils")


# -----------------------------
# 1️⃣ Prepare long data using your feature vector
# -----------------------------
df_long <- df %>%
  select(group, all_of(names(features))) %>%   # select only defined features
  pivot_longer(cols = -group,
               names_to = "feature",
               values_to = "value") %>%
  filter(!is.na(value)) %>%
  mutate(
    feature = recode(feature, !!!features)    # rename using your named vector
  )

df_longs <- test %>%
  select(group_p, all_of(names(features))) %>%   # select only defined features
  pivot_longer(cols = -group_p,
               names_to = "feature",
               values_to = "value") %>%
  filter(!is.na(value)) %>%
  mutate(
    feature = recode(feature, !!!features)    # rename using your named vector
  )


# -----------------------------
# 2️⃣ Statistical function
# -----------------------------
compute_stats <- function(data, group1, group2, comparison_name) {
  
  df <- data %>%
    filter(group %in% c(group1, group2)) %>%
    group_by(feature) %>%
    summarise(
      p_value = if(n_distinct(group) == 2)
        wilcox.test(value ~ group)$p.value
      else NA_real_,
      mean_g1 = mean(value[group == group1], na.rm = TRUE),
      mean_g2 = mean(value[group == group2], na.rm = TRUE),
      .groups = "drop"
    )
  
  df %>%
    mutate(
      p_adj = p.adjust(p_value, method = "BH"),   # ✅ adjusted p-values
      diff = mean_g1 - mean_g2,
      size = -log10(p_adj),                       # use adjusted p-value
      size = ifelse(is.na(size), 0, size),
      
      p_label = case_when(
        is.na(p_adj) ~ "",
        p_adj < 0.001 ~ "<0.001",
        TRUE ~ as.character(signif(p_adj, 2))
      ),
      
      significant = ifelse(!is.na(p_adj) & p_adj < 0.05, TRUE, FALSE),
      comparison = comparison_name
    )
}

compute_stats2 <- function(data, group1, group2, comparison_name) {
  
  df <- data %>%
    filter(group_p %in% c(group1, group2)) %>%
    group_by(feature) %>%
    summarise(
      p_value = if(n_distinct(group_p) == 2)
        wilcox.test(value ~ group_p)$p.value
      else NA_real_,
      mean_g1 = mean(value[group_p == group1], na.rm = TRUE),
      mean_g2 = mean(value[group_p == group2], na.rm = TRUE),
      .groups = "drop"
    )
  
  df %>%
    mutate(
      p_adj = p.adjust(p_value, method = "BH"),   # ✅ adjusted p-values
      diff = mean_g1 - mean_g2,
      size = -log10(p_adj),                       # use adjusted p-value
      size = ifelse(is.na(size), 0, size),
      
      p_label = case_when(
        is.na(p_adj) ~ "",
        p_adj < 0.001 ~ "<0.001",
        TRUE ~ as.character(signif(p_adj, 2))
      ),
      
      significant = ifelse(!is.na(p_adj) & p_adj < 0.05, TRUE, FALSE),
      comparison = comparison_name
    )
}


# -----------------------------
# 3️⃣ Compute comparisons
# -----------------------------
stats_pc <- compute_stats(df_long,
                          "preleukemia",
                          "control",
                          "Preleukemia vs Control")

stats_pm <- compute_stats2(df_longs,
                          "predicted_pos",
                          "predicted_neg",
                          "Predicted Preleukemia vs Predicted Control")

df_stats_all <- bind_rows(stats_pc, stats_pm)
df_stats_all$comparison <- factor(df_stats_all$comparison,
                                  levels = c("Preleukemia vs Control", 
                                             "Predicted Preleukemia vs Predicted Control"))
# -----------------------------
# 4️⃣ Apply your manual order
# -----------------------------
df_stats_all$feature <- factor(df_stats_all$feature,
                               levels = my_order)

# -----------------------------
# 5️⃣ Fixed color scale
# -----------------------------
fixed_max <- 0.1

# -----------------------------
# 6️⃣ Plot
# -----------------------------
p_top<-ggplot(df_stats_all,
       aes(x = comparison,
           y = feature,
           size = size,
           fill = diff)) +
  
  geom_point(shape = 21,
             color = "black",
             stroke = ifelse(df_stats_all$significant, 1.5, 0.5)) +
  
  geom_text(aes(label = p_label),
            hjust = -0.6,
            size = 3.5) +
  
  scale_fill_gradient2(
    low = "#2166AC",
    mid = "white",
    high = "#B2182B",
    midpoint = 0,
    limits = c(-fixed_max, fixed_max),
    oob = scales::squish,
    name = "Deviation\n(Preleukemia - Comparator)"
  ) +
  
  scale_size_continuous(
    range = c(4, 14),
    name = "-log10(adjusted p-value)"
  ) +
  scale_y_discrete(limits = rev(my_order))+
  theme_bw() +
  labs(
    title = "Preleukemia Comparisons",
    x = "",
    y = "Feature"
  ) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold",color = "black"),
    axis.text.x = element_text(face = "bold",color = "black"),
    #legend.position = "none",
    text = element_text(color = "black"),
    axis.text = element_text(color = "black"),
    axis.title = element_text(color = "black"),
    strip.text = element_text(color = "black"),
    panel.grid = element_blank()
  )
p_top

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinicla_Labvalues_balloon_whole_test_23032026.png",
  plot = p_top,
  width = 10,
  height = 8,
  dpi = 600
)

###################################################
# SSL Test data set#
###################################################

features <- c(
  age = "Age",
  male = "Sex (male)",
  hb = "Hemoglobin",
  wbc = "WBC",
  plt = "Platelet",
  mch = "MCH",
  mchc = "MCHC",
  mcv = "MCV",
  rdw = "RDW",
  ne = "Neutrophils",
  band = "Band Neutrophil",
  lym = "Lymphocytes",
  mo = "Monocytes",
  eo = "Eosinophils",
  ba = "Basophils"
)
my_order <- c("Age","Sex (male)","Hemoglobin","WBC","Platelet","MCH","MCHC", "MCV","RDW","Neutrophils", 
              "Band Neutrophil","Lymphocytes","Monocytes","Eosinophils", "Basophils")


test_df  <- read_parquet("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/test_with_all_data.parquet")

test_df <- test_df %>%
  mutate(sample_id = paste0(album_id, "_", year))

test_df <- test_df %>%
  left_join(df %>% select(sample_id, group),
            by = "sample_id")

# test_prob<-read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgboost_predictions.csv")

# test_df <- test_df %>%
#   mutate(sample_ids = paste0(year, "_", album_id))


test_df <- test_df  %>%
  inner_join(test_prob, by = "sample_id")


test_df <- test_df %>%
  mutate(
    result = case_when(
      true_label == 1 & pred_all == 1 ~ "TP",
      true_label == 0 & pred_all== 0 ~ "TN",
      true_label == 0 & pred_all == 1 ~ "FP",
      true_label == 1 & pred_all == 0 ~ "FN",
      TRUE ~ NA_character_  # for any missing values
    )
  )
# test_df <- test_df %>%
#   left_join(
#     df_giant_platelet %>% 
#       select(sample_id, n_of_giant_plt),
#     by = "sample_id"
#   ) %>%
#   mutate(n_of_giant_plt = ifelse(is.na(n_of_giant_plt), 0, n_of_giant_plt))

test_df$group_p <- ifelse(test_df$pred_all == 1,
                          "predicted_pos",
                          "predicted_neg")
test_df$male <- ifelse(test_df$gender == "male", 1, 0)

overview_df <- test_df %>%
  head(50) %>%
  collect()


######################################################


# -----------------------------
# 1️⃣ Prepare long data
# -----------------------------
test_long <- test_df %>%
  select(group, result, all_of(names(features))) %>%   # only numeric features
  pivot_longer(
    cols = -c(group, result),
    names_to = "feature",
    values_to = "value"
  ) %>%
  filter(!is.na(value)) %>%
  mutate(
    feature = recode(feature, !!!features)
  )

# -----------------------------
# 2️⃣ Define comparisons
# -----------------------------
comparisons_list <- list(
  list(type = "group", levels = c("control", "preleukemia"), name = "Preleukemia vs Control"),
  list(type = "result", levels = c("TN", "TP"), name = "TP vs TN"),
  list(type = "result", levels = c("FP", "TP"), name = "FP vs TP"),
  list(type = "result", levels = c("FN", "TP"), name = "FN vs TP")
)

# -----------------------------
# 3️⃣ Compute balloon stats
# -----------------------------
# -----------------------------
# -----------------------------
compute_balloon <- function(df, comparison, size_cap = 10) {
  
  type_col <- comparison$type
  levels <- comparison$levels
  comp_name <- comparison$name
  
  df_subset <- df %>% filter(.data[[type_col]] %in% levels)
  
  df_subset %>%
    group_by(feature) %>%
    summarise(
      p_value = if(n_distinct(.data[[type_col]]) == 2) {
        wilcox.test(value ~ .data[[type_col]])$p.value
      } else NA_real_,
      mean_1 = mean(value[.data[[type_col]] == levels[2]], na.rm = TRUE),
      mean_2 = mean(value[.data[[type_col]] == levels[1]], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      # Adjust p-values
      p_adj = p.adjust(p_value, method = "BH"),
      
      diff = mean_1 - mean_2,
      
      # 🔹 original size
      size_orig = -log10(p_adj),
      
      # 🔹 cap size
      size = ifelse(is.na(size_orig), 0, pmin(size_orig, size_cap)),
      
      # Labels (still true p-values)
      p_label = case_when(
        is.na(p_adj) ~ "",
        p_adj < 0.001 ~ "<0.001",
        TRUE ~ as.character(signif(p_adj, 2))
      ),
      
      significant = ifelse(!is.na(p_adj) & p_adj < 0.05, TRUE, FALSE),
      
      comparison = comp_name
    )
}


# -----------------------------
# 4️⃣ Apply to all comparisons
# -----------------------------
balloon_df <- map_dfr(comparisons_list, ~compute_balloon(test_long, .x))

# -----------------------------
# 5️⃣ Set feature and comparison order
# -----------------------------
balloon_df$feature <- factor(balloon_df$feature, levels = rev(my_order))
balloon_df$comparison <- factor(balloon_df$comparison,
                                levels = c("Preleukemia vs Control",
                                           "TP vs TN",
                                           "FP vs TP",
                                           "FN vs TP"))

# -----------------------------
# 6️⃣ Fixed color scale
# -----------------------------
fixed_max <- 5

# -----------------------------
# 7️⃣ Plot
# -----------------------------
test<-ggplot(balloon_df,
       aes(x = comparison, y = feature, size = size, fill = diff)) +
  
  # Balloons
  geom_point(shape = 21,
             color = "black",
             stroke = ifelse(balloon_df$significant, 1.5, 0.5)) +
  
  # P-value labels
  geom_text(aes(label = p_label),
            hjust = -0.5,
            size = 3.5) +
  
  # Fixed color gradient
  scale_fill_gradient2(
    low = "#2166AC",
    mid = "white",
    high = "#B2182B",
    midpoint = 0,
    limits = c(-fixed_max, fixed_max),
    oob = scales::squish,
    name = "Difference"
  ) +
  
  # Balloon size scale
  scale_size_continuous(range = c(4, 10), name = "-log10(adjusted p-value)") +
  
  theme_bw() +
  labs(
    title = "Test set",
    x = "",
    y = "Feature"
  ) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    axis.text.x = element_text(face = "bold"),
    #legend.position = "none",
    text = element_text(color = "black"),
    axis.text = element_text(color = "black"),
    axis.title = element_text(color = "black"),
    strip.text = element_text(color = "black"),
    panel.grid = element_blank()
  )

test
ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/test_set_23032026.png",
  plot = test,
  width = 8,
  height = 8,
  dpi = 600
)


########################


