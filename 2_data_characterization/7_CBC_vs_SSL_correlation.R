# ---------------------------------------------------------------------------
# 7. Correlation between CBC differential and SSL image-derived proportions
#
# Inputs:  parquet datasets of cell-level image features, combined clinical RDS
# Outputs: correlation scatter PNGs (overall and per cohort)
# ---------------------------------------------------------------------------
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
library(PRROC)
library(rBayesianOptimization)
library(arrow)

###### open SLL dataset #####

ds <- open_dataset(c(
  "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/train_with_all_data.parquet",
  "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/val_with_all_data.parquet",
  "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data/test_with_all_data.parquet"
))
schema(ds)
class(ds)
ds %>%
  count(celltype) %>%
  arrange(desc(n)) %>%
  collect()

schema(ds)

# Define your list of cell types (must be character vector)
cell_list <- c("SEGMENTED_NEUTROPHIL", "BAND_NEUTROPHIL", "LYMPHOCYTE","MONOCYTE",
               "EOSINOPHIL","BASOPHIL","BLAST","METAMYELOCYTE","PLASMA_CELL","MYELOCYTE")

# Create filtered dataframe
df_new <- ds %>%
  select(year, album_id, celltype) %>%
  filter(celltype %in% cell_list) %>%
  collect()

df_new <- df_new %>%
  mutate(sample_id = paste0(album_id, "_", year))


df_prop <- df_new %>%
  count(sample_id, celltype)

df_prop <- df_prop %>%
  group_by(sample_id) %>%
  mutate(prop = n / sum(n)) %>%
  ungroup()

df_sample_level <- df_prop %>%
  select(sample_id, celltype, prop) %>%
  pivot_wider(
    names_from = celltype,
    values_from = prop,
    values_fill = 0
  )

#####################################################################################################################

unnorm<- readRDS("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data.rds")
# make album_id and yearfrom ID if album_id or year is NA
unnorm <- unnorm %>%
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
unnorm$year[is.na(unnorm$year)] <- "Cella"
unnorm <- unnorm %>%
  mutate(sample_id = paste0(album_id, "_", year))

unique_samples<-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unique_samples.csv")
unnorm<- unnorm %>%
  filter(sample_id %in% unique_samples$sample_id)


data <- merge(unnorm, df_sample_level, by = "sample_id")

##################################################################################################################

data_all <- data

colnames(data_all)
celltype_cbc<-c("ne","lym","mo","eo", "ba")                                                         
celltype_ssl<-c("SEGMENTED_NEUTROPHIL","LYMPHOCYTE","MONOCYTE","EOSINOPHIL","BASOPHIL")   

celltype_names <- c("Neutrophil",
                    "Lymphocyte",
                    "Monocyte",
                    "Eosinophil",
                    "Basophil")

# Create long-format data
plot_data <- data.frame()

for (i in seq_along(celltype_cbc)) {
  
  temp <- data.frame(
    CBC = data_all[[celltype_cbc[i]]],
    SSL = data_all[[celltype_ssl[i]]],
    CellType = celltype_names[i]
  )
  
  plot_data <- rbind(plot_data, temp)
}

# Set correct biological order
plot_data$CellType <- factor(plot_data$CellType,
                             levels = celltype_names)

# Compute correlations
cor_stats <- plot_data %>%
  group_by(CellType) %>%
  summarise(
    r = cor(CBC, SSL, use = "complete.obs"),
    p = cor.test(CBC, SSL,method = "spearman")$p.value
  ) %>%
  mutate(
    r = round(r, 3),
    p_label = ifelse(p < 0.001,
                     "p < 0.001",
                     paste0("p = ", signif(p, 3))),
    label = paste0("R = ", r, "\n", p_label)
  )

# Plot
all<-ggplot(plot_data, aes(x = CBC, y = SSL)) +
  geom_point(size = 0.2,alpha = 0.4) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_wrap(~ CellType, scales = "free") +
  geom_label(
    data = cor_stats,
    aes(x = -Inf, y = Inf, label = label),
    hjust = -0.1,
    vjust = 1.2,
    inherit.aes = FALSE,
    fill = "white",   # The color of the background box
    alpha = 0.5,      # Transparency of the box
    label.size = NA   # Optional: removes the border around the box
  ) +
  theme_classic() +
  labs(
    x = "CBC-based cell proportion (%)",
    y = "PBS-based cell proportion (%)",
    title = "Correlation of Differential Cell Proportions"
  )
all
ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/correlation_ALL_24032026.png",
  plot = all,
  width = 7,
  height = 5,
  dpi = 600
)


############

# Cohort labels
cohort_labels <- c("1" = "Thailand", "2" = "Germany", "3" = "Croatia", "4" = "Finland")

# Create long format data
plot_data <- data.frame()

for (i in seq_along(celltype_cbc)) {
  temp <- data.frame(
    CBC = data_all[[celltype_cbc[i]]],
    SSL = data_all[[celltype_ssl[i]]],
    CellType = celltype_names[i],
    Cohort = factor(data_all$cohort, levels = 1:4, labels = cohort_labels)
  )
  
  plot_data <- rbind(plot_data, temp)
}

# Keep correct order for cell types
plot_data$CellType <- factor(plot_data$CellType, levels = celltype_names)

# Compute correlations per CellType per Cohort
cor_stats <- plot_data %>%
  group_by(Cohort, CellType) %>%
  summarise(
    r = cor(CBC, SSL, use = "complete.obs"),
    p = cor.test(CBC, SSL)$p.value,
    .groups = "drop"
  ) %>%
  mutate(
    r = round(r, 3),
    p_label = ifelse(p < 0.001, "p < 0.001", paste0("p = ", signif(p, 3))),
    label = paste0("R = ", r, "\n", p_label)
  )

# Plot
co<-ggplot(plot_data, aes(x = CBC, y = SSL)) +
  geom_point(size = 0.2,alpha = 0.4) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_grid(CellType ~ Cohort, scales = "free") +  # rows = CellType, cols = Cohort
  theme_bw() +
  theme(axis.line = element_line(colour = "black"),
        axis.text = element_text(size = 10, colour = "black"),
        strip.background =element_rect(fill="white"),
        strip.text = element_text(size = 10, face = "bold", colour = 'black'),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.border = element_blank(),
        panel.background = element_blank()) +
  geom_label(
    data = cor_stats,
    aes(x = -Inf, y = Inf, label = label),
    hjust = -0.1,
    vjust = 1.2,
    inherit.aes = FALSE,
    size = 4,
    fill = "white",   # The color of the background box
    alpha = 0.8,      # Transparency of the box
    label.size = NA   # Optional: removes the border around the box
  ) +
  labs(
    x = "CBC-based cell proportion (%)",
    y = "PBS-based cell proportion (%)"
    #,title = "Correlation of Differential Cell Proportions by Cohort"
  )
# co
ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/correlation_bycohort_24032026.png",
  plot = co,
  width = 8,
  height = 6,
  dpi = 600
)



