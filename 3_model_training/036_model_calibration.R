# ---------------------------------------------------------------------------
# 036 — 036_model_calibration.R: model calibration, test set
#
# Usage:
#   Rscript 036_model_calibration.R
#
# Calibration approach: decile-grouped Kaplan-Meier at 5 years
# X-axis: mean log-hazard score per decile (relative risk)
# Y-axis: 1 − KM survival at 5 years per decile (observed event probability)
# ---------------------------------------------------------------------------

# Libraries
source("~/mounts/research/src/Rfunctions/library.R")

# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


BASE    <- "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training"   # adjust
COX_DIR <- file.path(BASE, "results", "xgboost_cox")
DATA    <- file.path(BASE, "data")

# ── Load Cox predictions (test set) ───────────────────────────────────────
cox_preds <- read.csv(file.path(COX_DIR, "xgb_cox_celltype_test_predictions.csv"),
                      colClasses = c(year = "character", album_id = "character")) %>%
  filter(split == "test") %>%
  mutate(year     = trimws(year),
         album_id = trimws(album_id))

# ── Load clinical data for time_to_event and event ────────────────────────
clin <- read.csv(file.path(DATA, "test_set_clinical.csv"),
                 colClasses = c(year = "character", album_id = "character")) %>%
  mutate(year     = trimws(year),
         album_id = trimws(album_id)) %>%
  select(year, album_id, time_to_event, event)

df <- cox_preds %>%
  left_join(clin, by = c("year", "album_id")) %>%
  filter(!is.na(time_to_event))

for (i in 1:5) {
  print(i)
  
  # ── Time horizon ──────────────────────────────────────────────────────────
  u_time <- i * 365   # days
  
  # ── Assign deciles by log-hazard score ────────────────────────────────────
  df <- df %>%
    mutate(decile = ntile(prob, 10))
  
  # ── Per-decile: mean log-hazard + KM event probability at u_time ──────────
  cal_df <- df %>%
    group_by(decile) %>%
    summarise(
      mean_log_hazard = mean(prob, na.rm = TRUE),
      n               = n(),
      obs_event_prob  = {
        fit  <- survfit(Surv(time_to_event, event) ~ 1, data = cur_data())
        s    <- summary(fit, times = u_time, extend = TRUE)
        1 - ifelse(length(s$surv) > 0, s$surv, NA_real_)
      },
      .groups = "drop"
    ) %>%
    filter(!is.na(obs_event_prob))
  
  
  # ── Calibration plot ──────────────────────────────────────────────────────
  r2 <- round(summary(lm(obs_event_prob ~ mean_log_hazard, data = cal_df))$adj.r.squared, 3)
  g <- ggplot(cal_df, aes(x = scales::rescale(mean_log_hazard, to = c(0,1)), y = obs_event_prob)) +
    geom_smooth(method = "lm", formula = y ~ x,
                colour = "black", fill = "#3498db", alpha = 0.2, linewidth = 1.2) +
    geom_point(aes(size = n), colour = "black", alpha = 0.8) +
    annotate("text", x = -Inf, y = Inf,
             label = paste0("Adj. R² = ", r2),
             hjust = -0.1, vjust = 1.4,
             size = 4, colour = "black") +
    scale_size_continuous(name = "N per decile", range = c(2, 6)) +
    labs(x        = "Mean predicted log-hazard (decile)",
         y        = paste0("Observed event probability at ", i , " years (KM)")) +
         # title    = "Calibration — XGBoost Cox Celltype",
         # subtitle = paste0("Test set · 10 deciles · ", i, "-year horizon")) +
    theme_bw(base_size = 12) +
    theme(panel.grid.major = element_blank(),
          panel.grid.minor = element_blank(),
          axis.text        = element_text(size = 12, colour = "black"),
          legend.position = "none")
  print(g)
  ggsave(file.path(BASE, "results/xgboost_cox", paste0("model_calibration_cox_celltype_", i, "y.png")),
         plot = g, width = 6, height = 5, dpi = 600, units = "in")
  
}
