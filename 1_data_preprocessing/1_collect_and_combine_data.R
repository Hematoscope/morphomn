# ---------------------------------------------------------------------------
# 1. Collect and combine clinical and lab data across cohorts
#
# Inputs:  HUS preprocessed samples (Preleukemia_samples1.csv)
#          external cohort clinical data (Thailand, MLL, Croatia xlsx)
#          Theerin corrections (clinical_data_combined_05032026.xlsx)
# Outputs: combined per-sample clinical + lab dataset for all sites (xlsx)
# ---------------------------------------------------------------------------

source("~/mounts/research/src/Rfunctions/library.R")

source("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


# ── External cohort data ───────────────────────────────────────────────────

## Preleukemia
preleukemia = readxl::read_xlsx(paste0(import, "/clinical_data/Theerin/clinical_data_combined.xlsx"), sheet = "preleukemia_group")
preleukemia$group = "preleukemia"
preleukemia$event = 1
numeric_vars = which(names(preleukemia)=="hb") : which(names(preleukemia)=="band")
numeric_vars = names(preleukemia)[numeric_vars]
preleukemia[,c(numeric_vars)] = sapply(preleukemia[,c(numeric_vars)], as.numeric)
preleukemia$date_of_event = as.Date(preleukemia$date_of_event)

## Control
control = readxl::read_xlsx(paste0(import, "/clinical_data/Theerin/clinical_data_combined.xlsx"), sheet = "Control_group")
control$group = "control"
control[,c(numeric_vars)] = sapply(control[,c(numeric_vars)], as.numeric)
control$date_of_event = as.Date(control$date_of_event)
control$event = 1

# Croatian samples to remove (active cancer at sampling)
samples_to_remove = c("1006010263", "1006010194", "2306010286", "2306010377", "2306010103",
                      "2306010317", "2306010453", "2406010056", "2406010383", "2506010020",
                      "2304010719", "2804010653", "0107010231", "2304010769", "2506010064",
                      "2506010323", "2406010048", "2306010434")

## AML
aml = readxl::read_xlsx(paste0(import, "/clinical_data/Theerin/clinical_data_combined.xlsx"), sheet = "AML_Diagnosis")
aml$group = "aml"
aml[,c(numeric_vars)] = sapply(aml[,c(numeric_vars)], as.numeric)
aml[,c("date_of_event")] = NA
aml$event = 1

## MDS
mds = readxl::read_xlsx(paste0(import, "/clinical_data/Theerin/clinical_data_combined.xlsx"), sheet = "MDS_Diagnosis")
mds$group = "mds"
mds[,c(numeric_vars)] = sapply(mds[,c(numeric_vars)], as.numeric)
mds[,c("date_of_event")] = NA
mds$event = 1

# Join
control$cohort = as.integer(control$cohort)
preleukemia$cohort = as.integer(preleukemia$cohort)
preleukemia$age = round(as.numeric(preleukemia$age), 2)
control$age = round(as.numeric(control$age), 2)
preleukemia$date_of_sampling = as.Date(preleukemia$date_of_sampling)
control$date_of_sampling = as.Date(control$date_of_sampling)
preleukemia$MDS = as.integer(preleukemia$MDS)
control$MDS = as.integer(control$MDS)
preleukemia$AML = as.integer(preleukemia$AML)
control$AML = as.integer(control$AML)
preleukemia$event = as.integer(preleukemia$event)
control$event = as.integer(control$event)
preleukemia$time_to_event = as.integer(preleukemia$time_to_event)
control$time_to_event = as.integer(control$time_to_event)
target = bind_rows(bind_rows(bind_rows(preleukemia, control), aml), mds)

# Edit
target = target %>%
  mutate(event = ifelse(is.na(event) & group %in% c("preleukemia", "aml", "mds"), 1, event),
         AML = ifelse(is.na(AML) & group == "aml", 1,
                      ifelse(is.na(AML) & group == "mds", 0, AML)),
         MDS = ifelse(is.na(MDS) & group == "mds", 1,
                      ifelse(is.na(MDS) & group == "aml", 0, MDS)),
         time_to_event = ifelse(is.na(time_to_event) & (AML == 1 | MDS == 1), 1, time_to_event),
         sampletype = "Cella") %>%
  dplyr::select(-c(nrbc, atypical_ly, blast, promyelo))


# ── HUS data ───────────────────────────────────────────────────────────────

### cohort1 Thailand | cohort2 MLL | cohort3 Croatia | cohort4 HUS

df = fread(paste0(export, "/Preleukemia_samples1.csv")) %>%
  distinct() %>%
  mutate(album_id = ifelse(album_id=="", NA, album_id),
         year = ifelse(year=="", NA, year),
         SlideId = ifelse(SlideId=="", NA, SlideId))

# Filter relevant CBC tests
df1 = df %>%
  dplyr::filter(str_detect(tutkimus_lyhenne, "L -|E -|Baso|Hb|HKR|Eryt|Eos|Neut|Monos|Ly|Leuk|Retik|Trom")) %>%
  dplyr::filter(!str_detect(tutkimus_lyhenne, "Hb-F|Mik|DALA|Frag|G6P|Ret-He|TromHT|Bm|LeukVT|Hb-A2|Kpor|Reti-ma|Erytrobl|Tb|Ly-|Li-|Leuko|CD|Oks|La|Akan|Dysm")) %>%
  dplyr::mutate(cohort = 4,
                AML = ifelse(disease %in% c("PreAML", "AML"), 1, 0),
                MDS = ifelse(disease %in% c("PreMDS", "MDS"), 1, 0),
                group = ifelse(disease %in% c("PreAML", "PreMDS"), "preleukemia",
                               ifelse(disease == "AML", "aml",
                                      ifelse(disease == "MDS", "mds",
                                             ifelse(disease == "Control", "control", disease))))) %>%
  dplyr::rename(gender = sukupuoli_selite,
                date_of_sampling = naytteenotto_hetki,
                time_to_event = time_to_dg,
                date_of_event = dg_date_combined) %>%
  dplyr::select(-c(syntymaaika_pvm, age_group, yksikko, viitearvot, disease))

# Select first sample per slide
df2 = df1 %>%
  arrange(henkilotunnus, date_of_sampling) %>%
  dplyr::group_by(year, album_id, SlideId) %>%
  dplyr::slice(1) %>%
  ungroup() %>%
  dplyr::select(year, album_id, SlideId, date_of_sampling)
df1 = df1 %>%
  dplyr::inner_join(df2)

# Wide format
df2 = df1 %>%
  group_by(henkilotunnus, date_of_sampling, album_id, year, SlideId, date_of_event, sampletype, time_to_event, gender, age, cohort, group, tutkimus_lyhenne) %>%
  dplyr::slice(1) %>%
  ungroup() %>%
  reshape2::dcast(henkilotunnus+date_of_sampling+album_id+year+SlideId+date_of_event+sampletype+time_to_event+gender+age+cohort+group~tutkimus_lyhenne, value.var = "tulos") %>%
  dplyr::select(album_id, year, SlideId, cohort, group, sampletype, henkilotunnus, date_of_sampling, age, gender, date_of_event, everything())

# Rename to standardised variable names
df2 = df2 %>%
  dplyr::rename(ID = SlideId,
                hb = `B -Hb`,
                hct = `B -HKR`,
                mcv = `E -MCV`,
                mch = `E -MCH`,
                mchc = `E -MCHC`,
                rdw = `E -RDW`,
                wbc = `B -Leuk`,
                ne = `L -Neut`,
                lym = `L -Lymf`,
                mo = `L -Mono`,
                eo = `L -Eos`,
                ba = `L -Baso`,
                myelo = `L -Myelos`,
                metamyelo = `L -Metam`,
                band = `L -Sauvat`,
                plt = `B -Trom`)

# Correct differential — impute from absolute counts when relative is missing
nums = which(names(df2) %in% c('`L -Blast`', "eo", "ba", "mo", "lym", "ne"))
df2[nums] = sapply(df2[nums], as.numeric)
df2[nums] = sapply(df2[nums], function(x) ifelse(is.na(x), 0, x))
df2$`L -Blast` = ifelse(is.na(df2$`L -Blast`), 0, df2$`L -Blast` )
df2$tt = df2$`L -Blast` + df2$eo + df2$ba + df2$mo + df2$lym + df2$ne
df2 = df2 %>%
  dplyr::mutate(tt = ifelse(tt<50, 1, 0),
                eo = ifelse((tt == 1 & is.na(eo)) & !is.na(`B -Eos`), round(100*`B -Eos`/wbc, 2), eo),
                ba = ifelse((tt == 1 & is.na(ba)) & !is.na(`B -Baso`), round(100*`B -Baso`/wbc, 2), ba),
                ne = ifelse((tt == 1 & is.na(ne)) & !is.na(`B -Neut`), round(100*`B -Neut`/wbc, 2), ne),
                mo = ifelse((tt == 1 & is.na(mo)) & !is.na(`B -Monos`), round(100*`B -Monos`/wbc, 2), mo),
                lym = ifelse((tt == 1 & is.na(lym)) & !is.na(`B -Ly`), round(100*`B -Ly`/wbc, 2), lym),
                tt1 = `L -Blast` + eo + ba + mo + lym + ne,
                eo = ifelse(tt1<100, eo/(tt1/100), eo),
                ba = ifelse(tt1<100, ba/(tt1/100), ba),
                ne = ifelse(tt1<100, ne/(tt1/100), ne),
                mo = ifelse(tt1<100, mo/(tt1/100), mo),
                lym = ifelse(tt1<100, lym/(tt1/100), lym))

# NaN to NA
df2 = df2 %>% mutate_all(function(x) ifelse(is.nan(x), NA, x))
df2$date_of_sampling = as.POSIXct(df2$date_of_sampling)

df2 = df2 %>%
  dplyr::mutate(hb = hb/10,
                date_of_event = as.Date(date_of_event)) %>%
  dplyr::select(-c(`B -Retik`, `E -Retik`, `B -Baso`, `B -Eos`, `B -Eryt`, `B -Ly`, `B -Monos`, `B -Neut`, `L -Blast`, `L -Liuskat`, tt, tt1))

# Remove entries missing both ID and album_id
df2 = df2 %>%
  dplyr::filter(!(is.na(ID) & is.na(album_id)))

# Assign event and disease flags from registry
df2$event = ifelse(df2$group=="control", 0, 1)
mds_pts = readRDS("mounts/research/husdatalake/disease/processed_data/MDS/demographics.rds")
aml_pts = readRDS("mounts/research/husdatalake/disease/processed_data/AML/demographics.rds") %>%
  dplyr::filter(!henkilotunnus %in% mds_pts$henkilotunnus)
df2$AML = ifelse(df2$henkilotunnus %in% aml_pts$henkilotunnus | df2$group=="aml", 1, 0)
df2$MDS = ifelse(df2$henkilotunnus %in% mds_pts$henkilotunnus | df2$group=="mds", 1, 0)

df2$gender = ifelse(df2$gender == "Mies", "male",
                    ifelse(df2$gender == "Nainen", "female", NA))


# ── Join HUS and external cohorts ─────────────────────────────────────────
df2$date_of_sampling = as.Date(df2$date_of_sampling)
df3 = bind_rows(df2, target)

# QC
df3 %>%
  group_by(cohort) %>%
  summarise_at(.vars = 12:27, function(x) median(x, na.rm = TRUE))
df3 %>% group_by(cohort, group) %>% summarise(n = n())

# Apply Theerin's corrections for the Croatian cohort
theerin = readxl::read_xlsx(paste0(import, "/clinical_data/Theerin/clinical_data_combined_05032026.xlsx"))

tt = df3 %>%
  dplyr::filter(cohort %in% c(3)) %>%
  dplyr::select(-ID) %>%
  mutate(album_id = as.character(album_id)) %>%
  dplyr::full_join(theerin %>%
                     dplyr::filter(cohort %in% c(3))) %>%
  dplyr::filter(!is.na(ID))
df3 = df3 %>%
  mutate(album_id = as.character(album_id)) %>%
  dplyr::filter(!cohort %in% c(3)) %>%
  bind_rows(tt)

# Compute time_to_event and define preleukemia status
df3$last_date = as.Date(gsub("_", "-", gsub("-[[:print:]]*", "", read_file("mounts/research/foldername"))), format="%Y-%m-%d")
df3$date_of_event = as.Date(df3$date_of_event)
df3$date_of_sampling = as.Date(df3$date_of_sampling)
df3$date_of_event = ifelse(is.na(df3$date_of_event) & df3$group %in% c("mds", "aml"), df3$date_of_sampling, df3$date_of_event)
df3$date_of_event = as.Date(df3$date_of_event)
df3$date_of_event = ifelse(df3$cohort %in% c(2,3) & df3$group %in% c("control"), df3$last_date, df3$date_of_event)
df3$date_of_event = as.Date(df3$date_of_event)
df3$date_of_sampling = as.Date(df3$date_of_sampling)
df3$time_to_event = ifelse(!is.na(df3$date_of_event), df3$date_of_event - df3$date_of_sampling, df3$last_date - df3$date_of_sampling)
df3$last_date <- NULL
# Reclassify preleukemia samples >5 years before diagnosis as controls
df3$group = ifelse(df3$group=="preleukemia" & df3$time_to_event > 1825, "control", df3$group)
diseases = df %>%
  dplyr::mutate(album_id = ifelse(is.na(album_id), SlideId, album_id)) %>%
  dplyr::filter(!is.na(album_id)) %>%
  dplyr::distinct(year, album_id, disease)
df3 = df3 %>%
  mutate(album_id = as.character(album_id)) %>%
  dplyr::left_join(diseases)
df3$disease = ifelse(is.na(df3$disease) & df3$AML==1 & df3$event==1 & df3$time_to_event<60, "AML",
                     ifelse(is.na(df3$disease) & df3$MDS==1 & df3$event==1 & df3$time_to_event<60, "MDS", df3$disease))
df3$disease = ifelse(is.na(df3$disease) & df3$group=="aml" & df3$event==1 & df3$time_to_event<60, "AML",
                     ifelse(is.na(df3$disease) & df3$group=="mds" & df3$event==1 & df3$time_to_event<60, "MDS", df3$disease))
df3$disease = ifelse(is.na(df3$disease) & df3$group=="control", "Control", df3$disease)
df3$disease = ifelse(is.na(df3$disease) & df3$MDS==1 & df3$group=="preleukemia", "PreMDS",
                     ifelse(is.na(df3$disease) & df3$AML==1 & df3$group=="preleukemia", "PreAML", df3$disease))
df3$AML = ifelse(!is.na(df3$AML), df3$AML,
                 ifelse(df3$disease == "AML", 1,
                        ifelse(df3$disease == "MDS", 0,
                               ifelse(df3$disease == "Control", 0, df3$AML))))
df3$MDS = ifelse(!is.na(df3$MDS), df3$MDS,
                 ifelse(df3$disease == "MDS", 1,
                        ifelse(df3$disease == "AML", 0,
                               ifelse(df3$disease == "Control", 0, df3$MDS))))
df3$group = ifelse(df3$group=="preleukemia" & df3$disease == "PreAML" & df3$time_to_event < 60, "aml",
                   ifelse(df3$group=="preleukemia" & df3$disease == "PreMDS" & df3$time_to_event < 60, "mds", df3$group))
df3$event = ifelse(df3$group=="control", 0, df3$event)

df3$group = ifelse(is.na(df3$group) & df3$AML==1 & df3$time_to_event < 60, "aml",
                   ifelse(is.na(df3$group) & df3$MDS==1 & df3$time_to_event < 60, "mds", df3$group))
df3 = df3 %>%
  dplyr::select(-c(AML, MDS, disease))

if (is.na(max(df3$group))) {
  stop()
}

# Remove acute infections and active cancers from the Croatian cohort
df3 = df3 %>%
  dplyr::filter(!ID %in% samples_to_remove)

# One sample per timepoint
df2_1 = df2 %>%
  dplyr::group_by(henkilotunnus, ID, date_of_sampling) %>%
  dplyr::slice(1) %>%
  ungroup()
df3_1 = df3 %>%
  dplyr::group_by(henkilotunnus, ID, date_of_sampling) %>%
  dplyr::slice(1) %>%
  ungroup()


# ── Export ─────────────────────────────────────────────────────────────────
writexl::write_xlsx(df2_1, paste0(import, "/clinical_data/Theerin/clinical_data_combined_HUS_only.xlsx"))
writexl::write_xlsx(df3_1, paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites.xlsx"))
writexl::write_xlsx(df3_1, paste0(export, "/clinical_data_combined_all_sites.xlsx"))
writexl::write_xlsx(df3, paste0(export, "/clinical_data_combined_all_sites_all_samples.xlsx"))
df3 = readxl::read_xlsx(paste0(export, "/clinical_data_combined_all_sites_all_samples.xlsx"))
