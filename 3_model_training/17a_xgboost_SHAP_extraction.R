# ---------------------------------------------------------------------------
# 17a. SHAP extraction for the celltype XGBoost "all" model (duplicate of 15).
#
# Inputs:  xgb_all_data_train.parquet, xgb_celltype_all.json
# Outputs: top_25_shap.csv (top features), SHAP_score.csv (per-patient SHAP)
# ---------------------------------------------------------------------------

# Library
source("~/mounts/research/src/Rfunctions/library.R")
library(xgboost)
library(SHAPforxgboost)


# Read sets
trainset <- arrow::read_parquet("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/parquet/xgb_all_data_train.parquet")

# Load the model from the JSON file
model <- xgb.load("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgb_celltype_all.json")

# Prepare SHAP values in long form (top-25 features) for plotting / export
shap_long <- shap.prep(xgb_model = model, X_train = trainset[,5:ncol(trainset)], top_n = 25)
fwrite(shap_long %>% distinct(variable), "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/top_25_shap.csv")
shap_long1 = shap_long %>%
  dplyr::select(1:3) %>%
  reshape2::dcast(ID~variable) %>%
  dplyr::select(-ID)
names(shap_long1) = paste0("SHAP_", names(shap_long1))
shap_long1 = trainset %>%
  cbind(shap_long1)

write_csv(shap_long1,"~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/SHAP_score.csv")
