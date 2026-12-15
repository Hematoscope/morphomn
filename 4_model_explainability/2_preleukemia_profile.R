# ============================================================
# Script 2 — 2_preleukemia_profile.R
# ============================================================
# Description: Characterises the preleukemia cohort by disease distribution,
#   subgroup breakdown (MDS/AML/CMML subtypes), risk categories (IPSS-R,
#   IPSS-M, ELN 2022), and CBC profile changes from pre-disease to overt
#   disease using paired analyses. Produces pie charts, bar charts, and
#   paired box plots with Wilcoxon p-values.
#
# Inputs:
#   - unnormed_23112026.csv                : unnormalized clinical data
#   - add_preleukemia_status.csv           : augmented preleukemia disease labels
#   - MDS/etiology.csv, MDS/IPSSR.csv, MDS/IPSSM.csv, MDS/lab_dg.csv
#   - AML/etiology.csv, AML/ELN.csv, AML/lab_dg.csv
#
# Outputs:
#   - Preleukemia_disease2.csv
#   - P1_Disease_Distribution.png
#   - P2_Subgroup_Distribution.png
#   - P3_Risk_Distribution.png
#   - P2_P3_Disease_Subgroup_and_Risk_Distribution.png
#   - Combined_P1_P3_Disease_and_Risk_Distribution.png
#   - CBC_MDS.png, CBC_AML.png, CBC_CMML.png
#   - Combined_CBC.png, Combined_CBC_vertical.png
#   - CBC_comparison_summary.csv
#   - Combined_CBC_P2_P3.png
#
# Usage:
#   Rscript 09_preleukemia_profile.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")
library(scales)
library(forcats)
library(ggrepel)
library(patchwork)
library(ggpubr)
library(webr)

# ── Load and filter preleukemia data ─────────────────────────

data <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unnormed_23112026.csv")
add  <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/add_preleukemia_status.csv")

data_preleukemia <- data %>%
  filter(group == "preleukemia") %>%
  left_join(add %>% select(year, album_id, disease), by = c("year", "album_id"))
table(add$disease)

data_preleukemia <- data_preleukemia %>%
  filter(is.na(henkilotunnus)) %>%
  bind_rows(
    data_preleukemia %>%
      filter(!is.na(henkilotunnus)) %>%
      group_by(henkilotunnus) %>%
      slice_max(order_by = time_to_event, n = 1, with_ties = FALSE, na_rm = FALSE) %>%
      ungroup()
  ) %>%
  filter(!is.na(henkilotunnus))

length(unique(data_preleukemia$henkilotunnus))

# ── Load clinical staging data ────────────────────────────────

mds_etio    <- read_csv("~/mounts/research/husdatalake/disease/processed_data/MDS/etiology.csv")
IPSSR       <- read_csv("mounts/research/husdatalake/disease/processed_data/MDS/IPSSR.csv")
IPSSM       <- read_csv("mounts/research/husdatalake/disease/processed_data/MDS/IPSSM.csv")
mds_lab_dg  <- read_csv("mounts/research/husdatalake/disease/processed_data/MDS/lab_dg.csv")
aml_etio    <- read_csv("~/mounts/research/husdatalake/disease/processed_data/AML/etiology.csv")
ELN         <- read_csv("mounts/research/husdatalake/disease/processed_data/AML/ELN.csv")
aml_lab_dg  <- read_csv("mounts/research/husdatalake/disease/processed_data/AML/lab_dg.csv")

data_preleukemia <- data_preleukemia %>%
  left_join(mds_etio  %>% select(henkilotunnus, mds_dg, MDS_group, CMML_group), by = "henkilotunnus") %>%
  left_join(IPSSM     %>% select(henkilotunnus, IPSSMcat),                       by = "henkilotunnus") %>%
  left_join(IPSSR     %>% select(henkilotunnus, IPSSR),                           by = "henkilotunnus") %>%
  left_join(aml_etio  %>% select(henkilotunnus, WHO),                             by = "henkilotunnus") %>%
  left_join(ELN       %>% select(henkilotunnus, ELN1),                            by = "henkilotunnus") %>%
  mutate(
    disease2  = if_else(disease == "MDS", as.character(mds_dg), as.character(disease)),
    WHO       = ifelse(WHO == "Other", "NOS", WHO),
    MDS_group = ifelse(MDS_group %in% c("MDS-5q", "MDS-F", NA), "Other", MDS_group)
  )

# ── Build disease_data with subgroup labels ───────────────────

disease_data <- data_preleukemia %>%
  mutate(
    disease2 = as.character(disease2),
    disease_group = case_when(
      disease2 == "MDS"  ~ as.character(MDS_group),
      disease2 == "AML"  ~ as.character(WHO),
      disease2 == "CMML" ~ as.character(CMML_group),
      TRUE ~ "Not expanded"
    ),
    disease_group = if_else(is.na(disease_group) | disease_group == "", "Unknown", disease_group)
  ) %>%
  filter(!is.na(disease2))
table(disease_data$disease2)
write_csv(disease_data, "~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/Preleukemia_disease2.csv")

# ── P1: Disease distribution pie chart ───────────────────────

disease_summary <- disease_data %>%
  count(disease2, name = "N") %>%
  mutate(
    Total      = sum(N),
    Percentage = 100 * N / Total,
    Label      = paste0(disease2, "\nN = ", N, "\n", sprintf("%.1f", Percentage), "%")
  ) %>%
  arrange(desc(N))

disease_order <- disease_summary$disease2
disease_summary <- disease_summary %>%
  mutate(disease2 = factor(disease2, levels = disease_order)) %>%
  arrange(disease2) %>%
  mutate(
    ymax = cumsum(N / sum(N)),
    ymin = lag(ymax, default = 0),
    ymid = (ymax + ymin) / 2
  )

disease_colours <- c(
  "MDS" = "#4472C4", "AML" = "#ED7D31", "CMML" = "#70AD47",
  "MDS-MPN" = "#8064A2", "aCML" = "#FFC000", "Other" = "grey"
)
extra_diseases <- setdiff(disease_order, names(disease_colours))
if (length(extra_diseases) > 0) {
  extra_colours <- scales::hue_pal()(length(extra_diseases))
  names(extra_colours) <- extra_diseases
  disease_colours <- c(disease_colours, extra_colours)
}

inside_labels <- disease_summary %>% filter(disease2 %in% c("MDS", "AML", "CMML"))

disease_legend_labels <- setNames(
  paste0(disease_summary$disease2, " (N=", disease_summary$N,
         ", ", sprintf("%.1f", disease_summary$Percentage), "%)"),
  as.character(disease_summary$disease2)
)

p1 <- ggplot(disease_summary, aes(x = 1, y = N, fill = disease2)) +
  geom_col(width = 1, colour = "white", linewidth = 0.5, position = position_stack(reverse = TRUE)) +
  geom_text(
    data = inside_labels,
    aes(x = 1, y = ymid * sum(disease_summary$N), label = Label),
    inherit.aes = FALSE, colour = "white", fontface = "bold", size = 3.5, lineheight = 0.9
  ) +
  scale_fill_manual(values = disease_colours, breaks = disease_order,
                    labels = disease_legend_labels, drop = FALSE) +
  coord_polar(theta = "y") +
  labs(title = "a", fill = "Disease") +
  theme_void() +
  theme(
    plot.title    = element_text(size = 14, face = "bold", hjust = 0),
    legend.position = "right",
    legend.title  = element_text(face = "bold"),
    legend.text   = element_text(size = 10)
  )
print(p1)

# ── P2: Disease subgroup distribution bar chart ───────────────

P2_data <- disease_data %>%
  filter(disease2 %in% c("MDS", "AML", "CMML")) %>%
  mutate(disease_group = if_else(is.na(disease_group) | disease_group == "", "Unknown", disease_group)) %>%
  count(disease2, disease_group, name = "N") %>%
  group_by(disease2) %>%
  mutate(
    Total      = sum(N),
    Percentage = 100 * N / Total,
    Label      = paste0("N=", N, " (", sprintf("%.1f", Percentage), "%)")
  ) %>%
  ungroup() %>%
  group_by(disease2) %>%
  arrange(desc(Percentage), disease_group, .by_group = TRUE) %>%
  mutate(subgroup_plot = paste(disease2, disease_group, sep = "|")) %>%
  ungroup()

subgroup_order <- unique(P2_data$subgroup_plot)
P2_data <- P2_data %>%
  mutate(
    subgroup_plot = factor(subgroup_plot, levels = subgroup_order),
    disease2      = factor(disease2, levels = c("MDS", "AML", "CMML")),
    disease_label = factor(disease2, levels = c("MDS", "AML", "CMML"), labels = c("MDS", "AML", "CMML"))
  )

p2 <- ggplot(P2_data, aes(x = subgroup_plot, y = N)) +
  geom_col(width = 0.7, fill = "white", colour = "black", linewidth = 0.7) +
  geom_text(aes(label = Label), vjust = -0.3, size = 3.5, colour = "black") +
  facet_wrap(~ disease_label, scales = "free_x", nrow = 1) +
  scale_x_discrete(labels = function(x) sub("^[^|]+\\|", "", x)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.18))) +
  labs(title = "Disease Subgroup Distribution", x = "Disease Subgroup", y = "Number of Patients") +
  theme_classic() +
  theme(
    plot.title        = element_text(size = 14, face = "bold", hjust = 0.5),
    strip.text        = element_text(size = 12, face = "bold", colour = "black"),
    axis.title        = element_text(size = 11),
    axis.text.x       = element_text(size = 10, angle = 45, hjust = 1, vjust = 1, colour = "black"),
    axis.text.y       = element_text(size = 10, colour = "black"),
    panel.spacing     = unit(1.2, "lines"),
    panel.border      = element_rect(colour = "black", fill = NA, linewidth = 0.5),
    strip.background  = element_rect(fill = "white", colour = "black", linewidth = 0.5)
  )
p2

# ── P3: Risk category distribution ───────────────────────────

P3_MDS  <- disease_data %>% filter(disease2 == "MDS")  %>% transmute(disease2 = "MDS",  risk_category = as.character(IPSSR))
P3_AML  <- disease_data %>% filter(disease2 == "AML")  %>% transmute(disease2 = "AML",  risk_category = as.character(ELN1))
P3_CMML <- disease_data %>% filter(disease2 == "CMML") %>% transmute(disease2 = "CMML", risk_category = as.character(IPSSMcat))

P3_data <- bind_rows(P3_MDS, P3_AML, P3_CMML) %>%
  mutate(
    risk_category = trimws(risk_category),
    risk_category = if_else(is.na(risk_category) | risk_category == "" | toupper(risk_category) == "NA",
                            "Unknown", risk_category)
  ) %>%
  count(disease2, risk_category, name = "N") %>%
  group_by(disease2) %>%
  mutate(
    Total      = sum(N),
    Percentage = 100 * N / Total,
    Label      = paste0("N=", N, " (", sprintf("%.1f", Percentage), "%)")
  ) %>%
  ungroup()

risk_levels <- list(
  MDS  = c("Very low","Low","Intermediate","High","Very high","Unknown"),
  AML  = c("Favorable","Intermediate","Adverse","Unknown"),
  CMML = c("Very Low","Low","Moderate Low","Moderate High","High","Very High","Unknown")
)

P3_data <- P3_data %>%
  mutate(risk_category_plot = paste(disease2, risk_category, sep = "|"))

risk_order <- unlist(lapply(names(risk_levels), function(disease) {
  available <- risk_levels[[disease]][risk_levels[[disease]] %in% P3_data$risk_category[P3_data$disease2 == disease]]
  paste(disease, available, sep = "|")
}))

risk_colours <- c("MDS" = "#4472C4", "AML" = "#ED7D31", "CMML" = "#70AD47")

P3_data <- P3_data %>%
  mutate(
    risk_category_plot = factor(risk_category_plot, levels = risk_order),
    disease2           = factor(disease2, levels = c("MDS", "CMML", "AML")),
    disease_label      = factor(disease2, levels = c("MDS", "CMML", "AML"),
                                labels = c("MDS (IPSS-R)", "CMML (IPSS-M)", "AML (ELN 2022)")),
    bar_colour = case_when(
      risk_category == "Unknown" ~ "#BFBFBF",
      disease2 == "MDS"  ~ risk_colours["MDS"],
      disease2 == "AML"  ~ risk_colours["AML"],
      disease2 == "CMML" ~ risk_colours["CMML"]
    )
  )

p3 <- ggplot(P3_data, aes(x = risk_category_plot, y = Percentage, fill = bar_colour)) +
  geom_col(width = 0.7, colour = "black", linewidth = 0.5) +
  geom_text(aes(label = Label), vjust = -0.3, size = 3.5, colour = "black") +
  facet_wrap(~ disease_label, scales = "free_x", ncol = 1) +
  scale_x_discrete(labels = function(x) sub("^[^|]+\\|", "", x)) +
  scale_fill_identity() +
  scale_y_continuous(breaks = seq(0, 100, by = 20),
                     labels = function(x) paste0(x, "%"),
                     expand = expansion(mult = c(0, 0.18))) +
  labs(title = "Risk Category Distribution", x = "Risk Category", y = "Percentage of Patients") +
  theme_classic() +
  theme(
    plot.title        = element_text(size = 14, face = "bold", hjust = 0.5),
    strip.text        = element_text(size = 12, face = "bold", colour = "black"),
    axis.title        = element_text(size = 11),
    axis.text.x       = element_text(size = 10, angle = 45, hjust = 1, vjust = 1, colour = "black"),
    axis.text.y       = element_text(size = 10, colour = "black"),
    panel.spacing     = unit(1.2, "lines"),
    panel.border      = element_rect(colour = "black", fill = NA, linewidth = 0.5),
    strip.background  = element_rect(fill = "white", colour = "black", linewidth = 0.5),
    legend.position   = "none"
  )
p3

# ── Save P1, P2, P3 ──────────────────────────────────────────

ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/P1_Disease_Distribution.png",
       p1, width = 9, height = 7, dpi = 600, bg = "white")
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/P2_Subgroup_Distribution.png",
       p2, width = 24, height = 10, dpi = 600, bg = "white")
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/P3_Risk_Distribution.png",
       p3, width = 6, height = 10, dpi = 600, bg = "white")

combined_P2_P3 <- p2 / p3 + plot_layout(heights = c(1, 1))
combined_P2_P3
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/P2_P3_Disease_Subgroup_and_Risk_Distribution.png",
       combined_P2_P3, width = 26, height = 20, dpi = 600, bg = "white")

combined_P1_P3 <- p1 / p3 + plot_layout(heights = c(2, 1.5), widths = c(1, 1))
combined_P1_P3
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Combined_P1_P3_Disease_and_Risk_Distribution.png",
       combined_P1_P3, width = 19, height = 8, dpi = 600, bg = "white")

# ── CBC profile: pre-disease vs overt disease ─────────────────

data_preleukemia <- data_preleukemia %>%
  mutate(ANC = wbc * ne / 100, AMC = wbc * mo / 100)

prep_lab_wide <- function(lab_df) {
  lab_df %>%
    filter(tutkimus_lyhenne %in% c("B -Hb","E -MCV","E -RDW","B -Trom","B -Leuk","L -Mono","L -Neut")) %>%
    select(henkilotunnus, tutkimus_lyhenne, tulos_mean) %>%
    pivot_wider(names_from = tutkimus_lyhenne, values_from = tulos_mean) %>%
    rename(hb = `B -Hb`, mcv = `E -MCV`, rdw = `E -RDW`, plt = `B -Trom`) %>%
    select(henkilotunnus, hb, mcv, rdw, plt, `B -Leuk`, `L -Mono`, `L -Neut`) %>%
    mutate(ANC = `B -Leuk` * `L -Neut` / 100, AMC = `B -Leuk` * `L -Mono` / 100, hb = hb / 10)
}

aml_lab_dg_wide <- prep_lab_wide(aml_lab_dg)
mds_lab_dg_wide <- prep_lab_wide(mds_lab_dg) %>%
  left_join(data_preleukemia %>% distinct(henkilotunnus, disease2), by = "henkilotunnus")

cbc_vars <- c("hb", "mcv", "rdw", "ANC", "AMC", "plt")

pre_data <- data_preleukemia %>%
  filter(disease2 %in% c("MDS", "CMML", "AML")) %>%
  select(henkilotunnus, disease2, all_of(cbc_vars)) %>%
  mutate(stage = "Pre-disease")

overt_mds_cmml <- mds_lab_dg_wide %>%
  filter(disease2 %in% c("MDS", "CMML")) %>%
  select(henkilotunnus, disease2, all_of(cbc_vars)) %>%
  mutate(stage = "Overt disease")

overt_aml <- aml_lab_dg_wide %>%
  select(henkilotunnus, all_of(cbc_vars)) %>%
  mutate(disease2 = "AML", stage = "Overt disease")

overt_data <- bind_rows(overt_mds_cmml, overt_aml)

pre_data  %>% count(henkilotunnus, disease2) %>% filter(n > 1)
overt_data %>% count(henkilotunnus, disease2) %>% filter(n > 1)

paired_data <- pre_data %>%
  rename_with(~ paste0("pre_", .x), all_of(cbc_vars)) %>%
  inner_join(overt_data %>% rename_with(~ paste0("overt_", .x), all_of(cbc_vars)),
             by = c("henkilotunnus", "disease2"))
paired_data %>% count(disease2, name = "N_matched")

pre_long <- paired_data %>%
  select(henkilotunnus, disease2, starts_with("pre_")) %>%
  pivot_longer(starts_with("pre_"), names_to = "parameter", names_prefix = "pre_", values_to = "value") %>%
  mutate(stage = "Pre-disease")

overt_long <- paired_data %>%
  select(henkilotunnus, disease2, starts_with("overt_")) %>%
  pivot_longer(starts_with("overt_"), names_to = "parameter", names_prefix = "overt_", values_to = "value") %>%
  mutate(stage = "Overt disease")

plot_data <- bind_rows(pre_long, overt_long) %>%
  mutate(
    stage     = factor(stage, levels = c("Pre-disease", "Overt disease")),
    parameter = factor(parameter, levels = cbc_vars)
  )

summary_table <- plot_data %>%
  group_by(disease2, parameter, stage) %>%
  summarise(N = sum(!is.na(value)), Median = median(value, na.rm = TRUE),
            Q1 = quantile(value, 0.25, na.rm = TRUE), Q3 = quantile(value, 0.75, na.rm = TRUE),
            .groups = "drop")

pvalue_table <- plot_data %>%
  select(henkilotunnus, disease2, parameter, stage, value) %>%
  pivot_wider(names_from = stage, values_from = value) %>%
  group_by(disease2, parameter) %>%
  summarise(
    N_pairs = sum(complete.cases(`Pre-disease`, `Overt disease`)),
    p_value = {
      x <- `Pre-disease`; y <- `Overt disease`; keep <- complete.cases(x, y)
      if (sum(keep) < 2 || all(x[keep] == y[keep])) NA_real_
      else wilcox.test(x[keep], y[keep], paired = TRUE, exact = FALSE)$p.value
    },
    .groups = "drop"
  ) %>%
  mutate(p_label = case_when(is.na(p_value) ~ "p = NA", p_value < 0.001 ~ "p < 0.001",
                             TRUE ~ paste0("p = ", sprintf("%.3f", p_value))))

final_summary <- summary_table %>% left_join(pvalue_table, by = c("disease2", "parameter"))
print(final_summary)

plot_labels <- plot_data %>%
  group_by(disease2, parameter) %>%
  summarise(y_position = max(value, na.rm = TRUE) + 0.15 * diff(range(value, na.rm = TRUE)), .groups = "drop") %>%
  left_join(pvalue_table, by = c("disease2", "parameter"))

cbc_labels <- c(
  hb  = "Hemoglobin (g/dL)", mcv = "Mean corpuscular volume (fL)",
  rdw = "Red cell distribution width (%)", ANC = "Absolute neutrophil count (10^9/L)",
  AMC = "Absolute monocyte count (10^9/L)", plt = "Platelet count (10^9/L)"
)

median_labels <- plot_data %>%
  group_by(disease2, parameter, stage) %>%
  summarise(median_value = median(value, na.rm = TRUE), .groups = "drop") %>%
  mutate(median_label = sprintf("%.2f", median_value))

make_cbc_plot <- function(disease) {
  df      <- plot_data     %>% filter(disease2 == disease)
  labels  <- plot_labels   %>% filter(disease2 == disease)
  medians <- median_labels %>% filter(disease2 == disease)

  ggplot(df, aes(x = stage, y = value)) +
    geom_boxplot(aes(fill = stage), width = 0.55, alpha = 0.6, outlier.shape = NA) +
    geom_line(aes(group = henkilotunnus), color = "grey65", alpha = 0.35) +
    geom_point(aes(color = stage), position = position_jitter(width = 0.08), alpha = 0.65, size = 1.5) +
    geom_label(data = medians, aes(x = stage, y = median_value, label = median_label),
               inherit.aes = FALSE, size = 3, fontface = "bold", fill = "white", label.size = 0.2) +
    geom_text(data = labels, aes(x = 1.5, y = y_position, label = p_label),
              inherit.aes = FALSE, size = 3.5) +
    facet_wrap(~ parameter, scales = "free_y", ncol = 3, labeller = as_labeller(cbc_labels)) +
    scale_fill_manual(values  = c("Pre-disease" = "#4DBBD5", "Overt disease" = "#E64B35")) +
    scale_color_manual(values = c("Pre-disease" = "#4DBBD5", "Overt disease" = "#E64B35")) +
    labs(
      title = case_when(disease == "MDS" ~ "a", disease == "AML" ~ "c", disease == "CMML" ~ "b"),
      x = NULL, y = NULL, fill = "Disease stage", color = "Disease stage"
    ) +
    theme_classic(base_size = 12) +
    theme(
      plot.title        = element_text(face = "bold", hjust = 0, size = 14),
      strip.background  = element_rect(fill = "grey95", color = "black"),
      strip.text        = element_text(face = "bold", size = 10),
      legend.position   = "bottom",
      axis.text.x       = element_text(face = "bold", size = 10)
    )
}

p_mds  <- make_cbc_plot("MDS")
p_aml  <- make_cbc_plot("AML")
p_cmml <- make_cbc_plot("CMML")

p_mds; p_aml; p_cmml

ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/CBC_MDS.png",  p_mds,  width = 10, height = 7, dpi = 600)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/CBC_AML.png",  p_aml,  width = 10, height = 7, dpi = 600)
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/CBC_CMML.png", p_cmml, width = 10, height = 7, dpi = 600)

write.csv(final_summary,
          "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/CBC_comparison_summary.csv",
          row.names = FALSE)

cbc_row <- p_mds | p_cmml | p_aml
cbc_row
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Combined_CBC.png",
       cbc_row, width = 22, height = 10, dpi = 600)

cbc_row_vertical <- p_mds / p_cmml / p_aml + plot_layout(heights = c(1, 1, 1))
cbc_row_vertical
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Combined_CBC_vertical.png",
       cbc_row_vertical, width = 9, height = 18, dpi = 600)

combined_all <- cbc_row / combined_P1_P3 +
  plot_layout(ncol = 1, heights = c(1, 1.5), guides = "collect") &
  theme(legend.position = "bottom")
combined_all
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Combined_CBC_P2_P3.png",
       combined_all, width = 18, height = 24, dpi = 600)
