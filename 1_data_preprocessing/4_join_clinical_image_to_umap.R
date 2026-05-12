# ---------------------------------------------------------------------------
# 4. Train a UMAP model on cell image features and project train/val/test
#
# Inputs:  per-sample parquet files of cell image features
#          train/validation/test set CSVs (sample IDs)
# Outputs: trained UMAP model and projected parquet files per split
# ---------------------------------------------------------------------------

# Library
library(uwot)
library(data.table)
library(tidyverse)
library(arrow)


# Output
dir1 = "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/reduced_data"
dir.create(paste0(dir1, "/train"), recursive = TRUE)
dir.create(paste0(dir1, "/val"), recursive = TRUE)
dir.create(paste0(dir1, "/test"), recursive = TRUE)

# Ids
train0 <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv")


# Loop
listfiles1 = c("/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_wm_1.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_wm_1001.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_wm_2001.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_cella_1.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_cella_1001.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_cella_2001.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_Croatia_1.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_MLL_1.parquet",
               "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_Thailand_1.parquet")

train1 = data.frame()
for (i in listfiles1) {
  
  print(i)
  
  # Read data
  a = arrow::read_parquet(i) %>%
    dplyr::select(year, album_id, imagepath, starts_with("X")) %>%
    mutate(year = ifelse(str_detect(year, "Cella"), "Cella", year))
  
  ## Train
  train = train0 %>%
    dplyr::inner_join(a) %>%
    dplyr::select(year, album_id, imagepath, starts_with("X"))
  train1 = bind_rows(train1, train)
  rm(train, a)
  gc()
}

# 1. Load a manageable sample to train the model (~1.5 GB)
# Adjust 'nrows' based on how much RAM you have free
rm(train0)
set.seed(123)
train1 = train1 %>% slice_sample(n = 200000)
# Remove sample metadata
train1 = train1[,c(4:ncol(train1))]
# As matrix
train1 <- as.matrix(train1)
gc()

# 2. Train the UMAP model
# 'ret_model = TRUE' is critical here so we can project new data later
umap_model <- umap(
  train1,
  n_components = 32,
  ret_model = TRUE,
  n_threads = parallel::detectCores() - 2,
  verbose = TRUE
)
save_uwot(umap_model, "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/umap_model")
rm(train0, train1)
gc()

# Load model
umap_model <- load_uwot(file = "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/umap_model")


# Sets
train0 <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv")
val0 <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv")
test0 <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv")


# Loop over each file
listfiles1 = list.files("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet", full.names = TRUE)
for (i in listfiles1) {
  
  print(i)
  
  # Store filename
  filename1 = gsub("[[:print:]]*\\/", "", i)
  
  # Divide the data by sets
  ## TRAIN
  df0 <- arrow::read_parquet(i) %>%
    mutate(year = ifelse(str_detect(year, "Cella"), "Cella", year))
  
  if (i == "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_Croatia_1.parquet") {
    df0 = df0 %>%
      mutate(album_id = ifelse(nchar(album_id)==9, paste0("0", album_id), album_id))
  }
  
  df <- arrow::read_parquet(i) %>%
    dplyr::select(year, album_id, imagepath, starts_with("X")) %>%
    mutate(year = ifelse(str_detect(year, "Cella"), "Cella", year))
  
  
  if (i == "/home/HUSTIETOALLAS/hus54047847/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet/preleukemia_pb_Croatia_1.parquet") {
    df = df %>%
      mutate(album_id = ifelse(nchar(album_id)==9, paste0("0", album_id), album_id))
  }
  
  df_train = train0 %>%
    dplyr::inner_join(df0) %>%
    dplyr::select(names(df0))
  ### Metadata
  select1 = which(names(df_train)=="year") : which(names(df_train)=="nuc_solidity")
  df_train1 = df_train %>%
    dplyr::select(select1)
  ### Features
  df_train = df_train %>%
    dplyr::select(-select1)

  ## VAL
  df_val = val0 %>%
    dplyr::inner_join(df0) %>%
    dplyr::select(names(df0))
  ### Metadata
  df_val1 = df_val %>%
    dplyr::select(select1)
  ### Features
  df_val = df_val %>%
    dplyr::select(-select1)
  
  ## TEST
  df_test = test0 %>%
    dplyr::inner_join(df0) %>%
    dplyr::select(names(df0))
  ### Metadata
  df_test1 = df_test %>%
    dplyr::select(select1)
  ### Features
  df_test = df_test %>%
    dplyr::select(-select1)
  
  # As matrix
  df_train <- as.matrix(df_train)
  df_val <- as.matrix(df_val)
  df_test <- as.matrix(df_test)
  
  # Project into 32D
  df_train <- umap_transform(df_train, umap_model, n_threads = parallel::detectCores() - 2)
  df_val <- umap_transform(df_val, umap_model, n_threads = parallel::detectCores() - 2)
  df_test <- umap_transform(df_test, umap_model, n_threads = parallel::detectCores() - 2)
  
  # Export
  ## TRAIN
  df_train = as.data.frame(df_train)
  df_train = cbind(df_train1, df_train)
  arrow::write_parquet(df_train, paste0(dir1, "/train/", filename1))

  ## VAL
  df_val = as.data.frame(df_val)
  df_val = cbind(df_val1, df_val)
  arrow::write_parquet(df_val, paste0(dir1, "/val/", filename1))
  
  ## TEST
  df_test = as.data.frame(df_test)
  df_test = cbind(df_test1, df_test)
  arrow::write_parquet(df_test, paste0(dir1, "/test/", filename1))
  
  # Clean
  rm(df_train, df_train1, df_val, df_val1, df_test, df_test1)
  
  gc()
}

rm(umap_model, train0, test0, val0, df0)
gc()

# Join into one file
## Train
listfiles1 = list.files(paste0(dir1, "/train"), full.names = TRUE)
df = data.frame()
for (i in listfiles1) {
  df = rbind(df, arrow::read_parquet(i))
}
### Add time
train0 <-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/training_set.csv") %>%
  dplyr::select(year, album_id, time, event, age, gender, hb, hct, wbc, plt, mch, mchc, mcv, rdw, ba, eo, lym, metamyelo, mo, myelo, ne, band)
df = train0 %>%
  dplyr::inner_join(df) %>%
  dplyr::filter(age >= 18) %>%
  dplyr::select(year, album_id, imagepath, everything())
arrow::write_parquet(df, paste0(dir1, "/train_with_all_data.parquet"))
df = df %>%
  dplyr::select(-c(celltype, macropolycyte, vacuoli, segmentation, granulation, cell_area, nuc_area, cyt_area,
                   cell_compactness, nuc_compactness, cell_eccentricity, nuc_eccentricity, cell_solidity, nuc_solidity))
arrow::write_parquet(df, paste0(dir1, "/train.parquet"))


## Val
listfiles1 = list.files(paste0(dir1, "/val"), full.names = TRUE)
df = data.frame()
for (i in listfiles1) {
  df = rbind(df, arrow::read_parquet(i))
}
### Add time
val0 <-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/validation_set.csv") %>%
  dplyr::select(year, album_id, time, age, gender, hb, hct, wbc, plt, mch, mchc, mcv, rdw, ba, eo, lym, metamyelo, mo, myelo, ne, band)
df = val0 %>%
  dplyr::inner_join(df) %>%
  dplyr::filter(age >= 18) %>%
  dplyr::select(year, album_id, imagepath, everything())
arrow::write_parquet(df, paste0(dir1, "/val_with_all_data.parquet"))
df = df %>%
  dplyr::select(-c(celltype, macropolycyte, vacuoli, segmentation, granulation, cell_area, nuc_area, cyt_area,
                   cell_compactness, nuc_compactness, cell_eccentricity, nuc_eccentricity, cell_solidity, nuc_solidity))
arrow::write_parquet(df, paste0(dir1, "/val.parquet"))


## Test
listfiles1 = list.files(paste0(dir1, "/test"), full.names = TRUE)
df = data.frame()
for (i in listfiles1) {
  df = rbind(df, arrow::read_parquet(i))
}
### Add time
test0 <-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv") %>%
  dplyr::select(year, album_id, time, age, gender, hb, hct, wbc, plt, mch, mchc, mcv, rdw, ba, eo, lym, metamyelo, mo, myelo, ne, band)
df = test0 %>%
  dplyr::inner_join(df) %>%
  dplyr::filter(age >= 18) %>%
  dplyr::select(year, album_id, imagepath, everything())
arrow::write_parquet(df, paste0(dir1, "/test_with_all_data.parquet"))
df2 = df %>%
  dplyr::select(-c(celltype, macropolycyte, vacuoli, segmentation, granulation, cell_area, nuc_area, cyt_area,
                   cell_compactness, nuc_compactness, cell_eccentricity, nuc_eccentricity, cell_solidity, nuc_solidity))
arrow::write_parquet(df, paste0(dir1, "/test.parquet"))

