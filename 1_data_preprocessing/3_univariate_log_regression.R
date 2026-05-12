# ---------------------------------------------------------------------------
# 3. Univariate logistic regression of demographic + CBC features vs. event
#
# Inputs:  clinical + image-feature normalized dataset (rds)
#          feature display names (xlsx)
# Outputs: forest-style plots of adjusted p-values for each subset
#          (all / HUS-only / non-HUS, png)
# ---------------------------------------------------------------------------

# Libraries
source("mounts/research/src/Rfunctions/library.R")

# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


for (i in c("all", "hus", "non_hus")) {

  print(i)

  # Read data
  df = readRDS(paste0(import, "/clinical_data/Theerin/clinical_data_combined_all_sites_with_image_data_norm.rds")) %>%
    dplyr::select(-(which(names(.)=="Band_neutrophils_cytoplasm_area_median") : which(names(.)=="age_group")))
  
  # Filter
  if (i == "hus") {
    df = df %>%
      dplyr::filter(cohort == 4)
  } else if (i =="non_hus") {
    df = df %>%
      dplyr::filter(cohort != 4)
  }
  
  # Remove known AML and MDS patients
  df = df %>%
    dplyr::filter(!(event == 1 & time_to_event < 30)) %>%
    dplyr::mutate(time_to_event = ifelse(time_to_event == 0, 1, time_to_event),
                  gender = factor(gender, levels = c("female", "male")))

  # Univariate Cox regression to select features
  covariates <- c("age", "gender", names(df)[which(names(df) == "hb"):which(names(df) == "band")])
  
  
  # Logistic regression loop
  logit_list <- lapply(covariates, function(x) {
    formula <- as.formula(paste('event ~', x))
    glm(formula, data = df, family = binomial)
  })
  
  # Extract OR and CI
  # Extract OR and CI with specific column handling
  univ_results <- lapply(logit_list, function(x) {
    s <- summary(x)
    # Using confint.default to get Wald CIs
    ci <- confint.default(x) 
    
    # Extracting the second row (the covariate, not the intercept)
    or <- exp(coef(x)[2])
    or_ci <- exp(ci[2, ])
    p.val <- s$coefficients[2, 4]
    
    # Returning named vector to match your required structure
    res <- c(beta = coef(x)[2], 
             OR = or, 
             CIlow = or_ci[1], 
             CIhigh = or_ci[2], 
             p.value = p.val)
    return(res)
  })
  
  
  # Aesthetics and Plotting
  names1 = readxl::read_xlsx(paste0(results, "/names.xlsx"))
  res_plot <- as.data.frame(do.call(rbind, univ_results)) %>%
    dplyr::rename(beta = beta.age,
                  OR = OR.age,
                  CIlow = `CIlow.2.5 %`,
                  CIhigh = `CIhigh.97.5 %`) %>%
    mutate(names = covariates) %>%
    mutate(p.value_adj = p.adjust(p.value, method = "BH"),
           p.value_adj1 = -log(p.value_adj),
           p.value_adj1 = ifelse(OR > 1, p.value_adj1, -p.value_adj1)) %>%
    left_join(names1, by = "names") %>%
    mutate(group = factor(group, levels = c("Demographic", "RBC", "PLT", "WBC")),
           sig = ifelse(p.value_adj < 0.05, "Significant", "Non-significant"),
           sig1 = ifelse(OR > 1 & p.value_adj < 0.05, "High",
                         ifelse(OR < 1 & p.value_adj < 0.05, "Low", "Non-significant")))
  
  
  # Plotting
  g = ggplot(res_plot %>% dplyr::filter(!names=="band"), aes(x = reorder(names1, p.value_adj1), y = p.value_adj1)) +
    geom_hline(yintercept = 1, linetype = "dashed", color = "grey70") +
    geom_point(aes(fill = sig1), size = 4, shape = 21, color = "black", stroke = 0.5) +
    scale_fill_manual(values = c("High" = "#bd0026", "Low" = "#2171b5", "Non-significant" = "#BDC3C7")) +
    coord_flip() +
    theme_minimal(base_family = "sans") +
    labs(x = NULL, y = "BH adjP (log scale)", fill = "Risk") +
    theme(panel.grid.major.y = element_blank(),
          panel.grid.minor = element_blank(),
          axis.text = element_text(size = 12, color = "black"),
          legend.position = "bottom"); g
  
  ggsave(plot = g, filename = paste0(results, "/Forest_plot_univariate_logistic_", i, ".png"),
         width = 7, height = 5, dpi = 600)
  
  
}
