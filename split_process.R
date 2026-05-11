source("~/mounts/research/src/Rfunctions/library.R")
library(xgboost)
library(survival)
library(Hmisc)
library(survivalROC)
library(caret)
library(survminer)
library(pROC)
library(MLmetrics)
library(MatchIt)

#setwd("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results")
df<- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.rds")
unnorm<-read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")
# write_csv(unnorm,"~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.csv")
# saveRDS(unnorm, file = "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")
# unnorm<-read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")
# sum(unnorm$ba > 50, na.rm = TRUE)
# sum(unnorm$eo > 75, na.rm = TRUE)

#clean
df <- df %>% filter(age >= 18)

# Step 1: Identify subjects that have BOTH preleukemia AND aml/mds (ignore NAs)
subjects_to_clean <- df %>%
  filter(!is.na(henkilotunnus)) %>%
  group_by(henkilotunnus) %>%
  summarise(groups = list(unique(group))) %>%
  rowwise() %>%
  filter(
    "preleukemia" %in% groups & any(c("mds", "aml") %in% groups)
  ) %>%
  pull(henkilotunnus)

# Step 2: Remove aml/mds samples for those subjects, keep NA subjects
df_clean <- df %>%
  filter(
    is.na(henkilotunnus) |  # keep rows with NA
      !(henkilotunnus %in% subjects_to_clean & group %in% c("aml", "mds"))
  )


#Exclude unavailable time-to-event column
df_clean = df_clean %>%
  dplyr::filter(!is.na(time_to_event)) %>%
  mutate(time = ifelse(event==1, time_to_event, -time_to_event))

# clinical_features <- c("age","gender","hb","wbc","plt","mch","mchc","rdw","ba","eo","lym",
#                        "metamyelo","mo","myelo","ne","band")
# cell_stats <- colnames(df_clean)[32:440]
# n_all_na_clinical <- df_clean %>%
#   summarise(n = sum(if_all(all_of(clinical_features), is.na))) %>%
#   pull(n)
# n_all_na_clinical 
# n_all_na_cell <- df_clean %>%
#   summarise(n = sum(if_all(all_of(cell_stats), is.na))) %>%
#   pull(n)
# n_all_na_cell

# Remove unnecessary variables
df_clean = df_clean %>%
  dplyr::select(-c(which(names(df_clean) == "Band_neutrophils") : which(names(df_clean) == "age_group"))) 
# %>%
#   dplyr::select(-c("Myelocytes-HYPERGRANULATED_proportion",
#                    "Myelocytes-BILOBED_proportion",
#                    "Myelocytes-AUER_proportion"))

# make album_id and yearfrom ID if album_id or year is NA
df_clean <- df_clean %>%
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
df_clean$year[is.na(df_clean$year)] <- "Cella"




#Add unique sample_id from album_id and year
df_clean <- df_clean %>%
  mutate(sample_id = paste(album_id, year, sep = "_"))


#How many duplicated rows from sample_id?
sum(duplicated(df_clean $sample_id))

write.csv(df_clean,
          file = "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/df_clean.csv",
          row.names = FALSE)

#remove the duplicated rows
df_clean <- df_clean[!duplicated(df_clean$sample_id), ]
sum(duplicated(df_clean $sample_id))

# Create subject-level ID
df_clean <- df_clean %>%
  mutate(subject_id = ifelse(cohort %in% c(1,2,3),
                             as.character(sample_id),
                             as.character(henkilotunnus)))

# Check discordant group per subject
discordant_subjects <- df_clean %>%
  group_by(subject_id) %>%
  summarise(
    n_groups = n_distinct(group),
    groups = paste(unique(group), collapse = ", ")
  ) %>%
  filter(n_groups > 1)  # only subjects with multiple group labels
discordant_df <- df_clean %>%
  filter(subject_id %in% discordant_subjects$subject_id) %>%
  arrange(subject_id) %>%
  as.data.frame()
#remove the discordant sample again
# Step 1: Get the discordant subject IDs
discordant_ids <- discordant_subjects$subject_id

# Step 2: Filter df_clean
df_clean <- df_clean %>%
  filter(
    # Keep subjects not discordant OR keep only preleukemia samples for discordant subjects
    !(subject_id %in% discordant_ids & !(group == "preleukemia"))
  )



#Reassign group
# df_clean <- df_clean %>%
#   mutate(new_group = case_when(
#     group == "preleukemia" & time_to_event < 60 ~ "early",
#     group == "preleukemia" & time_to_event <= 1825  ~ "preleukemia",
#     group == "preleukemia" & time_to_event > 1825  ~ "late",
#     group == "mds" ~ "mds",
#     group == "aml" ~ "aml",
#     TRUE ~ as.character(group)
#   ))
# 
# df_clean$new_group <- factor(df_clean$new_group,
#                        levels = c("control","preleukemia","early","late","mds","aml"))
#table(df_clean$new_group)

clinical_features <- c("age","gender","hb","wbc","plt","mch","mchc","rdw","ba","eo","lym",
                       "metamyelo","mo","myelo","ne","band")


cell_stats <- colnames(df_clean)[32:680]

n_all_na_clinical <- df_clean %>%
  summarise(n = sum(if_all(all_of(clinical_features), is.na))) %>%
  pull(n)
n_all_na_clinical 
n_all_na_cell <- df_clean %>%
  summarise(n = sum(if_all(all_of(cell_stats), is.na))) %>%
  pull(n)
n_all_na_cell

df_clean<- df_clean %>%
  filter(
    !if_all(all_of(clinical_features), is.na),
    !if_all(all_of(cell_stats), is.na)
  )
n_all_na_cell <- df_clean %>%
  summarise(n = sum(if_all(all_of(cell_stats), is.na))) %>%
  pull(n)
n_all_na_cell

#########################################################################################################

######splits########

set.seed(123)  # for reproducibility


# Get unique subjects with their group
subjects <- df_clean %>%
  distinct(subject_id, group) %>%
  mutate(group = str_trim(tolower(group)))


# Initialize set column
subjects$set <- NA

### 1️⃣ CONTROL → 50/25/25 split
control_ids <- subjects %>%
  filter(group == "control") %>%
  pull(subject_id)

n_control <- length(control_ids)

control_ids <- sample(control_ids)

subjects$set[subjects$subject_id %in% control_ids[1:floor(0.5*n_control)]] <- "train"
subjects$set[subjects$subject_id %in% control_ids[(floor(0.5*n_control)+1):floor(0.75*n_control)]] <- "validation"
subjects$set[subjects$subject_id %in% control_ids[(floor(0.75*n_control)+1):n_control]] <- "test"


### 2️⃣ MDS & AML → TRAIN ONLY
subjects$set[subjects$group %in% c("mds", "aml")] <- "train"


### 3️⃣ PRELEUKEMIA → 50/50 validation/test
pre_ids <- subjects %>%
  filter(group == "preleukemia") %>%
  pull(subject_id)

n_pre <- length(pre_ids)

pre_ids <- sample(pre_ids)

subjects$set[subjects$subject_id %in% pre_ids[1:floor(n_pre/2)]] <- "validation"
subjects$set[subjects$subject_id %in% pre_ids[(floor(n_pre/2)+1):n_pre]] <- "test"

#Summary counts
table(subjects$group, subjects$set)


### 4️⃣ Merge back to sample-level df_clean
df_clean <- df_clean %>%
  left_join(subjects %>% select(subject_id, set),
            by = "subject_id")




#Summary counts
summary_table_1 <- df_clean %>%
  group_by(cohort,set) %>%
  summarise(n=n(),.groups="drop") %>%
  tidyr::pivot_wider(names_from=set, values_from=n, values_fill=0)

print(summary_table_1)
print(table(df_clean$set))

summary_table_2 <- df_clean %>%
  group_by(cohort,group) %>%
  summarise(n=n(),.groups="drop") %>%
  tidyr::pivot_wider(names_from=group, values_from=n, values_fill=0)
print(summary_table_2)

#Summary counts
summary_table_3 <- df_clean %>%
  group_by(group,set) %>%
  summarise(n=n(),.groups="drop") %>%
  tidyr::pivot_wider(names_from=set, values_from=n, values_fill=0)
print(summary_table_3)



########### save the files ###########
# Subset by set label
training_set   <- df_clean[df_clean$set == "train", ]
validation_set <- df_clean[df_clean$set == "validation", ]
test_set       <- df_clean[df_clean$set == "test", ]
df_all <- bind_rows(training_set, validation_set, test_set )


#Summary counts
summary_table_4 <- df_all %>%
  group_by(group,set) %>%
  summarise(n=n(),.groups="drop") %>%
  tidyr::pivot_wider(names_from=set, values_from=n, values_fill=0)
print(summary_table_4)


write.csv(training_set,   "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv",   row.names = FALSE)
write.csv(validation_set, "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv", row.names = FALSE)
write.csv(test_set,       "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv",       row.names = FALSE)
write.csv(df_all ,   "~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv",   row.names = FALSE)


#### preleukemia rows #######

ds<-read_xlsx("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_04022026.xlsx")
ds <- ds %>%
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

ds <- ds[ds$cohort %in% c(2, 4), ]
ds_selected <- ds %>%
  filter(MDS == 1 | AML == 1)
MLL_preleukemia_rows <- ds_selected %>%
  filter(group == "preleukemia")

dh<-read_xlsx("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_HUS_only.xlsx")
dh <- dh %>%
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

dh_selected <- dh %>%
  filter(MDS == 1 | AML == 1)
HUS_preleukemia_rows <- dh_selected %>%
  filter(group == "preleukemia")


preleukemia_rows <- bind_rows(HUS_preleukemia_rows, MLL_preleukemia_rows)

sum(test_df$group == "preleukemia", na.rm = TRUE)

preleukemia_rows <- preleukemia_rows %>%
  mutate(year = if_else(is.na(year), "Cella", year))
write.csv(preleukemia_rows, "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/preleukemia_rows.csv", row.names = FALSE)

