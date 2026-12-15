# ---------------------------------------------------------------------------
#
# Installs every CRAN R package used by the scripts in this repository.
#
# ---------------------------------------------------------------------------

# CRAN mirror (used only when no mirror has been configured for this session)
local({
  r <- getOption("repos")
  if (is.null(r) || identical(r["CRAN"], "@CRAN@") || is.na(r["CRAN"])) {
    r["CRAN"] <- "https://cloud.r-project.org"
    options(repos = r)
  }
})

# CRAN packages used across the pipeline (top-level final_scripts/* and
# final_scripts/model_training/*.R).
cran_packages <- c(
  # Core data wrangling
  "tidyverse",       # bundles dplyr, ggplot2, tidyr, readr, stringr, ...
  "data.table",
  "reshape2",
  "janitor",
  "rstatix",

  # I/O
  "arrow",           # parquet
  "readxl",
  "writexl",
  "jsonlite",
  "readr",

  # Modelling / statistics
  "rms",
  "uwot",
  "xgboost",
  "SHAPforxgboost",
  "scales",
  "broom",
  "caret",
  "MLmetrics",
  "MatchIt",
  "Hmisc",
  "rBayesianOptimization",

  # Survival analysis
  "survival",
  "survminer",
  "survivalROC",
  "pROC",
  "PRROC",

  # Plots, tables, reporting
  "ggpubr",
  "ggsignif",
  "patchwork",
  "pheatmap",
  "gridExtra",
  "png",
  "gt",
  "gtsummary",
  "officer"
)

# Identify missing packages and install only those
missing_pkgs <- cran_packages[!vapply(cran_packages, requireNamespace,
                                      logical(1), quietly = TRUE)]

if (length(missing_pkgs) > 0) {
  message("Installing CRAN packages: ", paste(missing_pkgs, collapse = ", "))
  install.packages(missing_pkgs, dependencies = TRUE)
} else {
  message("All required CRAN packages are already installed.")
}

# Quick sanity check — load each package and report any that failed
load_results <- vapply(cran_packages, function(pkg) {
  ok <- suppressMessages(requireNamespace(pkg, quietly = TRUE))
  ok
}, logical(1))

if (any(!load_results)) {
  warning("The following packages could not be loaded after install: ",
          paste(cran_packages[!load_results], collapse = ", "))
} else {
  message("All ", length(cran_packages), " R packages loaded successfully.")
}
