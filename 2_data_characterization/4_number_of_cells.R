# ---------------------------------------------------------------------------
# 4. Count cells per center from cell image feature parquet files
#
# Inputs:  per-sample parquet files of cell image features
# Outputs: summary of cell counts per center (printed)
# ---------------------------------------------------------------------------

# Library
source("mounts/research/src/Rfunctions/library.R")

listfiles1 = list.files("mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/mgg_data/parquet", full.names = TRUE)

df = data.frame()
for (i in listfiles1) {
  
  print(i)
  
  df1 = arrow::read_parquet(i, col_select = "year") %>%
    nrow()
  df = rbind(df, data.frame("id" = gsub("[[:print:]]*\\/", "", i),
                            cells = df1))
}

df$center = ifelse(str_detect(df$id, "Thailand"), "Thailand",
                   ifelse(str_detect(df$id, "Croatia"), "Croatia",
                          ifelse(str_detect(df$id, "MLL"), "MLL", "HUS")))

# Summarise
df %>%
  dplyr::group_by(center) %>%
  summarise(cells = sum(cells)) %>%
  ungroup()
