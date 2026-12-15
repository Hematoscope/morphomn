# ============================================================
# Script 4 — 4_CompareCBC.R
# ============================================================
# Description: Compares prevalence of WHO-5 cytopenia and cytosis criteria
#   between control and preleukemia groups. Computes individual flags
#   (anemia, neutropenia, thrombocytopenia, monocytosis, leukocytosis,
#   thrombocytosis) and composite any-cytopenia/cytosis flags, runs
#   Fisher's exact tests, and renders a grouped horizontal bar chart.
#
# Inputs:
#   - unnormed_23112026.csv : clinical data with CBC values and group labels
#
# Outputs:
#   - WHO5_cytopenia_cytosis_comparison.png : horizontal bar chart
#
# Usage:
#   Rscript 13_CompareCBC.R
# ============================================================

source("~/mounts/research/src/Rfunctions/library.R")

# ── Load and prepare data ────────────────────────────────────

data <- read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/unnormed_23112026.csv")

data_preleukemia <- data %>%
  filter(group %in% c("control", "preleukemia")) %>%
  mutate(
    ANC = wbc * ne / 100,
    AMC = wbc * mo / 100
  )

# ── Define cytopenia and cytosis flags ───────────────────────

df_flags <- data_preleukemia %>%
  filter(tolower(group) %in% c("control", "preleukemia")) %>%
  mutate(
    study_group = factor(
      tolower(group),
      levels = c("control", "preleukemia"),
      labels = c("Control", "Preleukemia")
    ),
    anemia = case_when(
      tolower(gender) == "male"   ~ hb < 13.0,
      tolower(gender) == "female" ~ hb < 12.0,
      TRUE ~ NA
    ),
    neutropenia      = ANC < 1.8,
    thrombocytopenia = plt < 150,
    monocytosis      = AMC >= 0.5,
    leukocytosis     = wbc >= 13.0,
    thrombocytosis   = plt >= 450,
    cytopenia = ifelse(
      rowSums(!is.na(pick(anemia, neutropenia, thrombocytopenia))) == 0,
      NA,
      rowSums(pick(anemia, neutropenia, thrombocytopenia), na.rm = TRUE) > 0
    ),
    cytosis = ifelse(
      rowSums(!is.na(pick(monocytosis, leukocytosis, thrombocytosis))) == 0,
      NA,
      rowSums(pick(monocytosis, leukocytosis, thrombocytosis), na.rm = TRUE) > 0
    )
  )

criteria_vars <- c(
  "anemia", "neutropenia", "thrombocytopenia", "cytopenia",
  "monocytosis", "leukocytosis", "thrombocytosis", "cytosis"
)

# ── Summarise prevalence by group ────────────────────────────

summary_df <- df_flags %>%
  group_by(study_group) %>%
  summarise(
    across(
      all_of(criteria_vars),
      list(
        n_met   = ~ sum(.x, na.rm = TRUE),
        n_valid = ~ sum(!is.na(.x)),
        pct     = ~ mean(.x, na.rm = TRUE) * 100
      ),
      .names = "{.col}__{.fn}"
    ),
    .groups = "drop"
  ) %>%
  pivot_longer(
    -study_group,
    names_to  = c("criterion", ".value"),
    names_sep = "__"
  ) %>%
  mutate(
    category = if_else(
      criterion %in% c("anemia", "neutropenia", "thrombocytopenia", "cytopenia"),
      "Cytopenia",
      "Cytosis"
    ),
    label = recode(
      criterion,
      anemia           = "Anemia",
      neutropenia      = "Neutropenia",
      thrombocytopenia = "Thrombocytopenia",
      cytopenia        = "Any Cytopenia",
      monocytosis      = "Monocytosis",
      leukocytosis     = "Leukocytosis",
      thrombocytosis   = "Thrombocytosis",
      cytosis          = "Any Cytosis"
    ),
    label = factor(label, levels = rev(c(
      "Any Cytopenia", "Anemia", "Neutropenia", "Thrombocytopenia",
      "Any Cytosis", "Monocytosis", "Leukocytosis", "Thrombocytosis"
    )))
  )

# ── Fisher's exact test p-values ─────────────────────────────

p_vals <- df_flags %>%
  pivot_longer(all_of(criteria_vars), names_to = "criterion", values_to = "met") %>%
  filter(!is.na(met)) %>%
  group_by(criterion) %>%
  summarise(
    p_value = fisher.test(table(study_group, met))$p.value,
    .groups = "drop"
  ) %>%
  mutate(
    sig_stars = case_when(
      p_value < 0.001 ~ "***",
      p_value < 0.01  ~ "**",
      p_value < 0.05  ~ "*",
      TRUE            ~ ""
    )
  )

summary_table <- summary_df %>%
  left_join(p_vals, by = "criterion") %>%
  group_by(criterion) %>%
  mutate(
    bar_label = if_else(
      pct == max(pct) & sig_stars != "",
      sprintf("%.1f%% %s", pct, sig_stars),
      sprintf("%.1f%%", pct)
    )
  ) %>%
  ungroup() %>%
  arrange(category, desc(label), study_group)

print(summary_table)

# ── Plot grouped horizontal bar chart ────────────────────────

p <- ggplot(summary_table, aes(x = pct, y = label, fill = study_group)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.68) +
  geom_text(
    aes(label = bar_label),
    position = position_dodge(width = 0.75),
    hjust = -0.1,
    size  = 3.5
  ) +
  facet_grid(category ~ ., scales = "free_y", space = "free_y") +
  scale_fill_manual(
    values = c("Control" = "#018571", "Preleukemia" = "#80cdc1"),
    name   = "Group"
  ) +
  scale_x_continuous(
    limits  = c(0, max(summary_table$pct, na.rm = TRUE) * 1.25),
    expand  = c(0, 0)
  ) +
  labs(x = "Percentage of Patients (%)", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position      = "top",
    strip.text           = element_text(face = "bold", size = 11),
    panel.grid.major.y   = element_blank()
  )

# ── Save ─────────────────────────────────────────────────────

ggsave(
  filename = "~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/WHO5_cytopenia_cytosis_comparison.png",
  plot     = p,
  width    = 9.5,
  height   = 6.5,
  units    = "in",
  dpi      = 600,
  bg       = "white"
)
