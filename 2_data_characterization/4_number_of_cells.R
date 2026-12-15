# ---------------------------------------------------------------------------
# 4. Count samples and cells per center from cell image feature parquet files
#
# Inputs:  per-sample parquet files of cell image features
# Outputs: sample counts and cell counts per center (printed)
# ---------------------------------------------------------------------------

source("mounts/research/src/Rfunctions/library.R")

listfiles1 = list.files("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/data/parquet", full.names = TRUE)

# ── Sample counts (distinct year / album_id) ───────────────────────────────
df = data.frame()
for (i in listfiles1) {

  print(i)

  df1 = arrow::read_parquet(i, col_select = c("year", "album_id")) %>%
    distinct(year, album_id)
  if (str_detect(i, "thailand_6_11")) {
    df1 = df1 %>%
      filter(!(year == "Thailand" &
                 album_id == "FN6769"))
  }
  df = rbind(df, df1 %>% mutate("id" = gsub("[[:print:]]*\\/", "", i)))
}

df$center = ifelse(str_detect(df$id, "(?i)(thailand)"), "Thailand",
                   ifelse(str_detect(df$id, "(?i)(croatia)"), "Croatia",
                          ifelse(str_detect(df$id, "(?i)(MLL)"), "MLL", "HUS")))

table(df$center)
nrow(df)


# ── Cell counts (rows per parquet) ─────────────────────────────────────────
df = data.frame()
for (i in listfiles1) {

  print(i)

  if (str_detect(i, "thailand_6_11")) {
    df1 = df1 = arrow::read_parquet(i, col_select = c("year", "album_id")) %>%
      filter(!(year == "Thailand" &
                 album_id == "FN6769")) %>%
      dplyr::select(year) %>%
      nrow()
  } else {
    df1 = arrow::read_parquet(i, col_select = "year") %>%
      nrow()
  }

  df = rbind(df, data.frame("id" = gsub("[[:print:]]*\\/", "", i),
                            cells = df1))
}

df$center = ifelse(str_detect(df$id, "(?i)(thailand)"), "Thailand",
                   ifelse(str_detect(df$id, "(?i)(croatia)"), "Croatia",
                          ifelse(str_detect(df$id, "(?i)(MLL)"), "MLL", "HUS")))

df %>%
  dplyr::group_by(center) %>%
  summarise(cells = sum(cells)) %>%
  ungroup()
df %>%
  dplyr::group_by(center) %>%
  summarise(cells = sum(cells)) %>%
  ungroup()
