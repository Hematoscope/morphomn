# ---------------------------------------------------------------------------
# 6. Univariate Cox regression of demographic + CBC features vs. MN event
#
# Inputs:  clinical + image-feature normalized dataset (rds)
#          feature display names and groups (xlsx)
# Outputs: per-feature HR tables (xlsx) and forest plots (png)
#          for three subsets: all / HUS-only / non-HUS
# ---------------------------------------------------------------------------

source("mounts/research/src/Rfunctions/library.R")
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")

for (i in c("all", "hus", "non_hus")) {

  print(i)

  # Read data
  df = readRDS(paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.rds")) %>%
    dplyr::select(-(which(names(.)=="Band_neutrophils_cytoplasm_area_median") : which(names(.)=="age_group")))

  # Subset by site
  if (i == "hus") {
    df = df %>% dplyr::filter(cohort == 4)
  } else if (i == "non_hus") {
    df = df %>% dplyr::filter(cohort != 4)
  }

  # Exclude patients with event within 30 days (likely prevalent cases)
  df = df %>%
    dplyr::filter(!(event == 1 & time_to_event < 30)) %>%
    dplyr::mutate(time_to_event = ifelse(time_to_event == 0, 1, time_to_event),
                  gender = factor(gender, levels = c("female", "male")))

  # ── Univariate Cox regression ─────────────────────────────────────────────
  covariates <- c("age", "gender", names(df)[which(names(df) == "hb"):which(names(df) == "band")])

  cox_fun <- sapply(covariates,
                    function(x) as.formula(paste('Surv(df$time_to_event, df$event)~', x, sep="")))
  model_list <- lapply(cox_fun, function(x) coxph(x, data = df))

  univ_results <- lapply(model_list, function(x) {
    x <- summary(x)
    p.value           <- signif(x$coefficients[5], digits = 5)
    beta              <- signif(x$coef[1], digits = 5)
    HR                <- signif(x$coef[2], digits = 5)
    HR.confint.lower  <- signif(x$conf.int[1, "lower .95"], 5)
    HR.confint.upper  <- signif(x$conf.int[1, "upper .95"], 5)
    HR1               <- paste0(HR, " (", HR.confint.lower, "-", HR.confint.upper, ")")
    res               <- c(beta, HR, HR1, HR.confint.lower, HR.confint.upper, p.value)
    names(res)        <- c("beta", "HR", "HR (95% CI for HR)", "CIlow", "CIhigh", "p.value")
    return(res)
  })

  # Collect results
  res <- t(as.data.frame(univ_results)) %>%
    as.data.frame() %>%
    tibble::rownames_to_column("names") %>%
    mutate(
      beta        = as.numeric(as.character(beta)),
      HR          = as.numeric(as.character(HR)),
      p.value     = as.numeric(as.character(p.value)),
      p.value_adj = p.adjust(p.value, method = "BH", n = nrow(.)))

  writexl::write_xlsx(res, paste0(results, "/univariate_cox_results_", i, ".xlsx"))

  # ── Forest plot ───────────────────────────────────────────────────────────
  res1 <- res %>%
    mutate(
      HR              = as.numeric(HR),
      HR_log10        = log10(HR),
      CIlow1          = as.numeric(CIlow),
      CIlow1          = ifelse(CIlow1 == "Inf", 0, CIlow1),
      CIlow_log10     = log10(CIlow1),
      CIhigh1         = as.numeric(CIhigh),
      CIhigh1         = ifelse(CIhigh1 == "Inf", 2, CIhigh1),
      CIhigh_log10    = log10(CIhigh1),
      p.value_adj_miinuslog10 = -log10(p.value_adj),
      p.value_scaled  = ifelse(HR >= 1, p.value_adj_miinuslog10, -p.value_adj_miinuslog10),
      order1          = 1:nrow(.),
      names           = gsub("_", " ", names),
      sig             = ifelse(p.value_adj >= 0.05, "ns",
                               ifelse(HR >= 1, "HR≥1", "HR<1")),
      sig             = factor(sig, levels = c("HR≥1", "HR<1", "ns")),
      point_size      = ifelse(p.value_adj < 0.05, abs(HR_log10) + 1, 0.1))

  # Apply display names and group ordering
  names1 <- readxl::read_xlsx(paste0(results, "/names.xlsx"))
  res1 <- res1 %>%
    left_join(names1) %>%
    mutate(group = factor(group, levels = c("Demographic", "RBC", "PLT", "WBC"))) %>%
    dplyr::arrange(group, names) %>%
    mutate(order = 1:nrow(.))

  g <- ggplot(data = res1 %>% dplyr::filter(!names == "band"),
              aes(x = reorder(names1, -order), y = HR)) +
    geom_hline(yintercept = 1, linetype = "dashed", color = "black") +
    geom_linerange(aes(ymin = CIlow1, ymax = CIhigh1), color = "black", size = 1) +
    geom_point(aes(color = sig), size = 5, shape = 18) +
    annotate("text", y = 1 - 0.05, x = 18, label = "Risk \U2193", fontface = 2, hjust = 1) +
    annotate("text", y = 1 + 0.05, x = 18, label = "Risk \U2191", fontface = 2, hjust = 0) +
    theme_bw() +
    expand_limits(x = 18.5) +
    xlab("") +
    ylab("Hazard ratio") +
    scale_color_manual(values = c("HR≥1" = "#bd0026", "HR<1" = "#2171b5", "ns" = "#BDC3C7"),
                       name = "Significance") +
    theme(axis.text        = element_text(size = 11, colour = "black"),
          axis.title       = element_text(size = 12, colour = "black"),
          legend.position  = "bottom",
          axis.line        = element_line(colour = "black"),
          panel.grid.major = element_blank(),
          panel.grid.minor = element_blank(),
          panel.border     = element_blank(),
          plot.margin      = margin(20, 20, 40, 20),
          panel.background = element_blank()) +
    coord_flip()

  ggsave(plot = g,
         filename = paste0(results, "/Forest_plot_univariate_cox_regression_", i, ".png"),
         width = 7, height = 5, units = "in", dpi = 600)
  ggsave(plot = g,
         filename = paste0(results, "/Forest_plot_univariate_cox_regression_", i, ".svg"),
         width = 7, height = 5, units = "in")
}
