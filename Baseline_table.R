source("~/mounts/research/src/Rfunctions/library.R")
#library(readxl)
#library(writexl)
library(gt)
library(xgboost)
library(survival)
library(Hmisc)
library(survivalROC)
library(caret)
library(survminer)
library(pROC)
library(MLmetrics)
library(SHAPforxgboost)
library(arrow)
library(officer)
library(gtsummary)
# setwd("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results")

data<-read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
data2<- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")

# make album_id and yearfrom ID if album_id or year is NA
data2 <- data2 %>%
  mutate(
    album_id = as.character(album_id),
    ID = as.character(ID),
    year = as.character(year),
    
    album_id = case_when(
      cohort %in% c(1, 2, 3) ~ ID,
      cohort == 4 & is.na(year)~ ID,
      TRUE ~ album_id
    ),
    
    year = case_when(
      cohort == 1 ~ "Thailand",
      cohort == 2 ~ "MLL",
      cohort == 3 ~ "Croatia",
      cohort == 4 & is.na(album_id) ~ "Cella",
      TRUE ~ year
    )
  )
data2$year[is.na(data2$year)] <- "Cella"




#Add unique subject ID from album_id and year
data2 <- data2 %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))

clinical_features <- c("age","gender","hb","wbc","plt","mch","mchc","rdw","ba","eo","lym",
                       "metamyelo","mo","myelo","ne","band")

 data<- data %>%
   select(-all_of(clinical_features)) %>%   # remove old columns
   left_join(
     data2 %>% select(sample_id, all_of(clinical_features)),
     by = "sample_id"
   )
##########################

clinical_data<-read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
train_df <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv")
train_df <- train_df %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))

val_df   <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv")
val_df <- val_df %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))
test_df  <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv")
test_df  <- test_df  %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))

df <- bind_rows(train_df, val_df, test_df)
df = df %>% mutate(event = ifelse(time > 0, 1, 0))

# unique_samples <- bind_rows(
#   train_df %>% select(sample_id) %>% mutate(set = "train"),
#   val_df %>% select(sample_id) %>% mutate(set = "validation"),
#   test_df %>% select(sample_id) %>% mutate(set = "test")
# ) %>%
#   distinct(sample_id, .keep_all = TRUE)

#write.csv(unique_samples, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unique_samples.csv", row.names = FALSE)

# sum(grepl("^0", unique_samples$sample_id))
# missing_df <- clinical_data[!(clinical_data$sample_id %in% unique_samples$sample_id), ]
# table(missing_df$cohort)
# missing_df_cohort3 <- missing_df[missing_df$cohort == 3, ]



# data <- data %>%
#   filter(sample_id %in% unique_samples$sample_id)
# data$set <- unique_samples$set[
#   match(data$sample_id, unique_samples$sample_id)
# ]

# Suppose feature_cols is a character vector of column names
clinical_features <- c("age","gender","hb","wbc","plt","mch","mchc","rdw","ba","eo","lym",
                       "metamyelo","mo","myelo","ne","band")
morpho_features <- grep("^V", names(train_df), value = TRUE)
feature_cols <- clinical_features
selected_data <- data %>%
  select(album_id, year, set, all_of(feature_cols))

# Save to CSV
# write.csv(selected_data, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/selected_data.csv", row.names = FALSE)
unique(data$set)
######################
# data <- data %>%
#   mutate(
#     # Define diagnosis group
#     diagnosis = case_when(
#       MDS == 1 ~ "MDS",
#       AML == 1 ~ "AML",
#       TRUE ~ "Control"   # if neither AML nor MDS
#     ),
#     gender = factor(gender),
#     group = factor(group)
#   )

data$cohort <- factor(data$cohort,
                      levels = c(1, 2, 3, 4),
                      labels = c("Thailand", "MLL", "Croatia", "HUS"))
table(data$cohort)
#Median follow up
data <- data %>%
  mutate(time_years = time_to_event / 365.25)
median_fu <- function(time, event) {
  
  # Reverse event
  event_rev <- 1 - event
  
  # KM fit
  fit <- survfit(Surv(time, event_rev) ~ 1)
  
  # Median follow-up
  median <- summary(fit)$table["median"]
  
  # Range (min–max of follow-up time)
  min_time <- min(time, na.rm = TRUE)
  max_time <- max(time, na.rm = TRUE)
  
  return(c(median = median,
           min = min_time,
           max = max_time))
}
result <- data %>%
  group_by(group) %>%
  summarise(
    median_fu = median_fu(time_years, event)["median"],
    min_fu    = median_fu(time_years, event)["min"],
    max_fu    = median_fu(time_years, event)["max"]
  )

control_data <- data %>%
  filter(group == "control")
range(control_data$time_to_event)

control_data <- control_data %>%
  filter(time_to_event > 1825)
range(control_data$time_to_event)

hist(
  control_data$time_to_event,
  breaks = 30,
  main = "Distribution of Time to Event",
  xlab = "Time to Event (days)",
  ylab = "Frequency"
)

###make unique rows from henkilotunnus###
# data_with_id <- data %>%
#   filter(!is.na(henkilotunnus)) %>%
#   group_by(henkilotunnus) %>%
#   arrange(desc(date_of_sampling)) %>%
#   slice_head(n = 1) %>%
#   ungroup()
# 
# data_na <- data %>%
#   filter(is.na(henkilotunnus))
# 
# data_unique <- bind_rows(data_with_id, data_na)



### make table1 ####
data %>%
  group_by(cohort) %>%
  summarise(n_subjects = n_distinct(subject_id))

tab_all <- data %>%
  select(cohort,group, age, gender, hb, wbc, plt,ne,lym,mo,eo,ba) %>%
  tbl_summary(
    by = cohort,
    statistic = list(
      all_continuous() ~ "{median} ({p25}, {p75})",
      all_categorical() ~ "{n} ({p}%)"
    ),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%   # ✅ add “Overall” column after cohorts
  add_p(test = list(
    all_continuous() ~ "kruskal.test",
    all_categorical() ~ "chisq.test"
  )) %>%
  add_n() %>%
  bold_labels()
tab_all %>%
  as_gt() %>%
  tab_header(
    title = md("**Baseline characteristics of All patients**"),
    subtitle = md("Comparison across cohorts: Thailand, MLL, Croatia, HUS")
  )

# Convert to gt object
gt_table <- as_gt(tab_all)

# Save to PNG
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_09032026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_09032026.docx")

#onlycontrol
data_subset <- data[data$group == "control", ]

tab_all <- data_subset %>%
  select(cohort,group, age, gender, hb, wbc, plt,ne,lym,mo,eo,ba) %>%
  tbl_summary(
    by = cohort,
    statistic = list(
      all_continuous() ~ "{median} ({p25}, {p75})",
      all_categorical() ~ "{n} ({p}%)"
    ),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%   # ✅ add “Overall” column after cohorts
  add_p(test = list(
    all_continuous() ~ "kruskal.test",
    all_categorical() ~ "chisq.test"
  )) %>%
  add_n() %>%
  bold_labels()
tab_all %>%
  as_gt() %>%
  tab_header(
    title = md("**Baseline characteristics of Control Group**"),
    subtitle = md("Comparison across cohorts: Thailand, MLL, Croatia, HUS")
  )

# Convert to gt object
gt_table <- as_gt(tab_all)

# Save to PNG
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_control29042026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_tab_all_control29042026.docx")


################### by group#######


by_group<- data %>%
  mutate(
    gender = factor(gender),
    cohort = factor(cohort, 
                    levels = c(1, 2, 3, 4),
                    labels = c("Thailand", "MLL", "Croatia", "HUS") ),
    group = factor(group, 
                   levels = c(1, 2, 3, 4),
                   labels = c("mds", "aml", "control", "preleukemia") )
  )

by_group <- data %>%
  select(group, age, gender, hb, wbc, plt,ne,lym,mo,eo,ba) %>%
  tbl_summary(
    by = group,
    statistic = list(
      all_continuous() ~ "{median} ({p25}, {p75})",
      all_categorical() ~ "{n} ({p}%)"
    ),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%   # ✅ add “Overall” column after cohorts
  add_p(test = list(
    all_continuous() ~ "kruskal.test",
    all_categorical() ~ "chisq.test"
  )) %>%
  add_n() %>%
  bold_labels()
by_group %>%
  as_gt() %>%
  tab_header(
    title = md("**Baseline characteristics of All patients**"),
    subtitle = md("Comparison across cohorts: Thailand, MLL, Croatia, HUS")
  )


# Convert to gt object
gt_table <- as_gt(by_group)

# Save to PNG
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_group_20032026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_group_20032026.docx")

#####
#Summary counts
summary_table <- data %>%
  group_by(group,set) %>%
  summarise(n=n(),.groups="drop") %>%
  tidyr::pivot_wider(names_from=set, values_from=n, values_fill=0)

print(summary_table)
print(table(data$set))



by_set<- data %>%
  mutate(
    gender = factor(gender),
    group = factor(group),
    group = factor(set)
  )

by_set <- data %>%
  select(set, age, gender, hb, wbc, plt,ne,lym,mo,eo,ba) %>%
  tbl_summary(
    by = set,
    statistic = list(
      all_continuous() ~ "{median} ({p25}, {p75})",
      all_categorical() ~ "{n} ({p}%)"
    ),
    missing = "no"
  ) %>%
  add_overall(last = TRUE) %>%   # ✅ add “Overall” column after cohorts
  add_p(test = list(
    all_continuous() ~ "kruskal.test",
    all_categorical() ~ "chisq.test"
  )) %>%
  add_n() %>%
  bold_labels()
by_set %>%
  as_gt() %>%
  tab_header(
    title = md("**Baseline characteristics of All patients**"),
    subtitle = md("Comparison across set")
  )


# Convert to gt object
gt_table <- as_gt(by_set)

# Save to PNG
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_set_20032026.png")
gtsave(gt_table, "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/unnorm_by_set_20032026.docx")


