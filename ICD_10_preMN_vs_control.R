source("~/mounts/research/src/Rfunctions/library.R")
library(ggpubr)
library(scales)
library(ggsignif)
library(scales)
#setwd("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results")
# diagnoses_healthy<- readRDS("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/diagnoses_healthy.rds")

df<- readRDS("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/diagnoses_healthy_at_sampling.rds")
df$icd_group <- substr(df$diagnoosi_koodi, 1, 1)
unique(df$henkilotunnus)

icd_chapters <- c(
  A = "Certain infectious and parasitic diseases",
  B = "Certain infectious and parasitic diseases",
  C = "Neoplasms",
  D = "Diseases of the blood and blood-forming organs",
  E = "Endocrine, nutritional and metabolic diseases",
  F = "Mental and behavioural disorders",
  G = "Diseases of the nervous system",
  H = "Diseases of the eye and adnexa / ear and mastoid",
  I = "Diseases of the circulatory system",
  J = "Diseases of the respiratory system",
  K = "Diseases of the digestive system",
  L = "Diseases of the skin and subcutaneous tissue",
  M = "Diseases of the musculoskeletal system and connective tissue",
  N = "Diseases of the genitourinary system",
  O = "Pregnancy, childbirth and the puerperium",
  P = "Certain conditions originating in the perinatal period",
  Q = "Congenital malformations, deformations and chromosomal abnormalities",
  R = "Symptoms, signs and abnormal clinical and laboratory findings",
  S = "Injury, poisoning and certain other consequences of external causes",
  T = "Injury, poisoning and certain other consequences of external causes",
  V = "External causes of morbidity and mortality",
  W = "External causes of morbidity and mortality",
  X = "External causes of morbidity and mortality",
  Y = "External causes of morbidity and mortality",
  Z = "Factors influencing health status and contact with health services"
)

df$icd_chapter <- icd_chapters[df$icd_group]

df$diagnoosi_koodi <- sub("\\..*", "", df$diagnoosi_koodi)

# Count frequency
freq <- table(df$diagnoosi_koodi)

# Sort decreasing
freq <- sort(freq, decreasing = TRUE)

# Top 10
top10 <- head(freq, 10)

# Add percentages
top10_percent <- round(100 * top10 / sum(freq), 2)

# Combine in a data.frame
top10_df <- data.frame(
  diagnoosi_koodi = names(top10),
  count = as.vector(top10),
  percent = top10_percent
)

top10_df



df$sample_id2 <- paste(df$henkilotunnus, df$date_of_sampling, sep = "_")
df1<-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
df1$sample_id2 <- paste(df1$henkilotunnus, df1$date_of_sampling, sep = "_")
df1 %>%
  dplyr::filter(!henkilotunnus %in% df$henkilotunnus) %>%
  group_by(group) %>%
  summarise(n=n()) %>%
  ungroup()
df1 %>%
  # dplyr::filter(!henkilotunnus %in% df$henkilotunnus) %>%
  group_by(group) %>%
  summarise(n=n()) %>%
  ungroup()

# 1. Identify conflicting sample_id2
conflict_ids <- df1 %>%
  group_by(sample_id2) %>%
  summarise(n_group = n_distinct(group), .groups = "drop") %>%
  filter(n_group > 1) %>%
  pull(sample_id2)

# 2. Remove them from df1
df1_clean <- df1 %>%
  filter(!sample_id2 %in% conflict_ids)

df_new <- df %>%
  # join group from df1_clean
  left_join(df1_clean %>% select(sample_id2, group), by = "sample_id2") %>%
  
  # keep only rows where group is not NA
  filter(!is.na(group))

##############################

# ---- Step 1: Filter groups ----
df_plot <- df_new %>%
  filter(group %in% c("control", "preleukemia"))
top5_diag <- df_plot %>%
  count(diagnoosi_koodi, sort = TRUE) %>%
  slice_head(n = 10) %>%
  pull(diagnoosi_koodi)

df_plot <- df_plot %>%
  filter(diagnoosi_koodi %in% top5_diag)

# # ---- Step 2: Keep only diagnoses present in BOTH groups ----
# diag_both_groups <- df_plot %>%
#   group_by(diagnoosi_koodi) %>%
#   summarise(n_groups = n_distinct(group), .groups = "drop") %>%
#   filter(n_groups == 2) %>%
#   pull(diagnoosi_koodi)
# 
# df_plot <- df_plot %>%
#   filter(diagnoosi_koodi %in% diag_both_groups)

# ---- Step 3: Rename diagnoses for plotting ----
unique(df_plot$diagnoosi_koodi)
df_plot <- df_plot %>%
  mutate(diagnosis_label = recode(diagnoosi_koodi,
                                  "D64" = "Other anemias",
                                  "D69" = "Purpura and other hemorrhagic condition",
                                  "D70" = "Neutropenia",
                                  "B23" = "HIV disease resulting in other conditions",
                                  "Z01" = "Encounter for other special examination without complaint",
                                  "D50" = "Iron deficiency anemia",
                                  "R50" = "Fever",
                                  "D59" = "Acquired hemolytic anemia",
                                  "K51" = "Ulcerative colitis",
                                  "N17" = "Renal failure",
                                  "D72" = "Other disorders of white blood cells",
                                  "Z03" = "Encounter for medical observation for suspected diseases and conditions ruled out",
                                  "D75" = "Other and unspecified diseases of blood and blood-forming organs"))


# Total patients per group
# total_counts <- df_plot %>%
#   group_by(group) %>%
#   summarise(N = n(), .groups = "drop")
total_counts <- df1 %>%
  dplyr::filter(!is.na(henkilotunnus)) %>%
  dplyr::filter(!group %in% c("aml", "mds")) %>%
  group_by(group) %>%
  summarise(N = n(), .groups = "drop")

# Counts per diagnosis
counts_df <- df_plot %>%
  group_by(diagnosis_label, group) %>%
  summarise(n = n(), .groups = "drop") %>%
  pivot_wider(names_from = group, values_from = n, values_fill = 0)

# Merge with total counts
counts_df <- counts_df %>%
  mutate(
    N_control = total_counts$N[total_counts$group == "control"],
    N_preleukemia = total_counts$N[total_counts$group == "preleukemia"]
  )

fisher_df <- counts_df %>%
  rowwise() %>%
  mutate(
    p_value = fisher.test(matrix(c(control, N_control - control,
                                   preleukemia, N_preleukemia - preleukemia),
                                 nrow = 2))$p.value,
    p_label = case_when(
      p_value < 0.001 ~ "***",
      p_value < 0.01  ~ "**",
      p_value < 0.05  ~ "*",
      TRUE            ~ "ns"
    )
  ) %>%
  ungroup()

# ---- Step 4: Calculate proportions per group ----
prop_df <- df_plot %>%
  group_by(group, diagnosis_label) %>%
  summarise(n = n(), .groups = "drop") %>%
  dplyr::left_join(data.frame(group = c("preleukemia", "control"),
                              n_sum = c(297, 15470))) %>%
  group_by(group) %>%
  mutate(prop = n / n_sum) %>%
  ungroup()

# Add missing dgs
## Missing in preleukemia
if (length(setdiff(prop_df[prop_df$group=="control",]$diagnosis_label,
                 prop_df[prop_df$group=="preleukemia",]$diagnosis_label)) > 0) {
  prop_df = bind_rows(prop_df,
                      prop_df %>%
                        dplyr::filter(group == "control") %>%
                        dplyr::filter(diagnosis_label %in% setdiff(prop_df[prop_df$group=="control",]$diagnosis_label,
                                                                   prop_df[prop_df$group=="preleukemia",]$diagnosis_label)) %>%
                        mutate(group = "preleukemia",
                               n = 0,
                               prop = 0,
                               n_sum = prop_df %>%
                                 dplyr::filter(group == "preleukemia") %>%
                                 slice(1) %>%
                                 pull(n_sum)))
  
}
# calculate total proportion per diagnosis across groups
prop_df <- prop_df %>%
  group_by(diagnosis_label) %>%
  mutate(total_prop = sum(prop)) %>%
  ungroup() %>%
  mutate(diagnosis_label = fct_reorder(diagnosis_label, total_prop))



# ---- Step 5: Plot bar chart with percentages & stats ----
# Assuming your data is named 'df'
results <- prop_df %>%
  group_by(diagnosis_label) %>%
  do(tidy(chisq.test(matrix(c(
    # Successes (Diagnosis present)
    .$n, 
    # Failures (Total minus present)
    .$n_sum - .$n
  ), nrow = 2)))) %>%
  select(diagnosis_label, p.value, statistic)
prop_df = prop_df %>%
  dplyr::left_join(results)

i<-ggplot(prop_df, aes(x = diagnosis_label, y = prop, fill = group)) +
  geom_col(position = position_dodge(width = 0.8, reverse = TRUE), width = 0.8) +
  # Add percentages on top
  geom_text(aes(label = scales::percent(prop, accuracy = 0.1)),
            position = position_dodge(width = 0.75, reverse = TRUE),
            vjust = 0.25, size = 3, hjust = -0.2, color = "black") +
  # ---- Manually add bracket ----
# Adjust xmin/xmax = x positions of the two bars (control vs preleukemia)
# y = height of bracket
# geom_segment(aes(x = 0.7, xend = 1.3, y = 0.3, yend = 0.3), inherit.aes = FALSE, size = 0.5) +  # top horizontal
#   geom_segment(aes(x = 1.3, xend = 1.3, y = 0.27, yend = 0.3), inherit.aes = FALSE, size = 0.5) + # left vertical
#   geom_segment(aes(x = 0.7, xend = 0.7, y = 0.27, yend = 0.3), inherit.aes = FALSE, size = 0.5) + # right vertical
#   geom_text(aes(x = 1, y = 0.32), label = "*", inherit.aes = FALSE, size = 5) +              # star in middle
#   
#   geom_segment(aes(x = 4.7, xend = 5.3, y = 0.6, yend = 0.6), inherit.aes = FALSE, size = 0.5) +  # top horizontal
#   geom_segment(aes(x = 5.3, xend = 5.3, y = 0.57, yend = 0.6), inherit.aes = FALSE, size = 0.5) + # left vertical
#   geom_segment(aes(x = 4.7, xend = 4.7, y = 0.57, yend = 0.6), inherit.aes = FALSE, size = 0.5) + # right vertical
  # geom_text(aes(x = 5, y = 0.62), label = "*", inherit.aes = FALSE, size = 5) +              # star in middle

  geom_text(data = prop_df %>%
              dplyr::filter(group=="control") %>%
              dplyr::filter(p.value < 0.05) %>%
              ungroup(), aes(x = diagnosis_label, y=0.15, group=group), label = "*",
            position = position_dodge(width = 1, reverse = TRUE),
            vjust = 0.8, size = 5, color = "black"
            # hjust = -8
  ) +
  # Custom colors
  scale_fill_manual(values = c("control" = "#018571", "preleukemia" = "#80cdc1"), labels = c("Control", "Pre-MN")) +
  # Y-axis as percent
  scale_y_continuous(labels = scales::percent_format(accuracy = 1), limits = c(0, 0.15)) + # , limits = c(0, 1.1)
  
  labs(
    #title = "Diagnoses",
    x = "Diagnosis",
    y = "Proportion of Patients",
    fill = "Group"
  ) +
  theme_minimal() +
  coord_flip() +
  theme(
    axis.title.x = element_text(color = "black", size = 12),  # X-axis label
    axis.title.y = element_text(color = "black", size = 12),  # Y-axis label
    axis.text.x = element_text(color = "black", size = 10),   # X-axis tick labels
    axis.text.y = element_text(color = "black", size = 10)    # Y-axis tick labels
    
  )
i
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/TheerinICD10_plot.png", plot = i, width = 10, height = 6, dpi = 600)


