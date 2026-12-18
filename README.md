# Preleukemia — code repository

This repository contains the analysis and modelling code used in our study on
predicting future myeloid neoplasms (acute myeloid leukaemia [AML] and
myelodysplastic syndrome [MDS]) from **routinely acquired peripheral-blood
smear morphology images and electronic-health-record laboratory values**.

The pipeline links cell-morphology image features extracted by an AI-based and
CE-certified medical software designed for cytomorphological analysis
([Cellbytes](https://cellbytes.io/)) with lab values, demographics, and
diagnoses, and trains several **time-to-event (Cox)** model families:

- Multiple-instance learning (MIL) deep models: **gated ABMIL-Cox** and a
  **cell-type-aware Transformer-MIL-Cox**.
- A **MaxPool MIL-Cox** baseline.
- Gradient-boosted decision trees: **XGBoost-Cox** using per-cell-type
  p95 / p05 / mean statistics of the morphology embeddings.

Model interpretability is assessed with attention weights, gradient×input,
and SHAP.

---

## Repository layout

```
morphomn/
├── README.md                                      # this file
├── LICENSE                                        # MIT
├── 000_setup_conda_env.sh                         # create the Python conda env (same as in 3_model_training/)
├── install_packages.R                             # install all CRAN R packages
├── requirements.txt                               # Python packages (pip)
├── parameters                                     # shared path variables
│
├── 1_data_preprocessing/                          # build the modelling dataset
│   ├── 1_collect_and_combine_data.R
│   ├── 2_add_image_features.R
│   ├── 3_split_process.R
│   └── 4_univariate_cox_regression.R
│
├── 2_data_characterization/                       # cohort description, baseline stats
│   ├── 1_comorbidities_healthy.R
│   ├── 2_ICD_10_preMN_vs_control.R
│   ├── 3_healthy_inpatient_visits.R
│   ├── 4_number_of_cells.R
│   ├── 5_baseline_table.R
│   ├── 6_CBC_vs_SSL_correlation.R
│   ├── cell_proportions_per_group.py
│   └── preleukemia_vs_control_sample_level.py
│
├── 3_model_training/                              # ML training, evaluation, downstream
│   ├── 000_setup_conda_env.sh
│   ├── 001_preprocessing.R
│   ├── 002_celltype_agg.py
│   ├── 003_celltype_build_celltype_features.py
│   ├── 004_xgboost_celltype_feature_selection.py
│   ├── 005_abmil_cox.py
│   ├── 006_transformer_cox.py
│   ├── 007_maxpool_cox.py
│   ├── 008_xgboost_cox_celltype.py
│   ├── 009_xgboost_celltype_ablation_topk.py
│   ├── 010_xgboost_cox_celltype_ablation_topk.py
│   ├── 011_xgboost_celltype_model_training.py
│   ├── 012_confusion_matrices.py
│   ├── 013_time_dependent_auroc.py
│   ├── 014_xgboost_cox_celltype_predictions.py
│   ├── 015_xgboost_celltype_final_predictions.py
│   ├── 016_xgboost_cox_celltype_export_model_data.py
│   ├── 017_xgboost_celltype_export_final_model_data.py
│   ├── 018_bootstrap_ci.py
│   ├── 019_survival_analysis.py
│   ├── 020_xgboost_sensitivity_analysis.py
│   ├── 021_xgboost_cox_sensitivity_analysis.py
│   ├── 022_xgboost_celltype_SHAP_extraction.py
│   ├── 023_xgboost_SHAP_extraction.py
│   ├── 024_celltypes_in_SSL.R
│   ├── 025_cindex_table.py
│   ├── 026_model_comparison.py
│   ├── 027_decision_curve_analysis.py
│   ├── 028_cindex_by_horizon.py
│   ├── 029_genomics.R
│   ├── 030_balloon_plot_downstream_analyses.R
│   ├── 031_KM_curve.R
│   ├── 032_performance.R
│   ├── 033_performance_comparison.R
│   ├── 034_decision_curve_analysis.R
│   ├── 035_Age_subgroup.R
│   ├── 036_model_calibration.R
│   ├── cox_eval.py
│   └── run_pipeline.sh
│
└── 4_model_explainability/                        # post-hoc cell-level explainability
    ├── 1_SHAP.R
    ├── 2_preleukemia_profile.R
    ├── 3_Cell_selection.R
    ├── 4_CompareCBC.R
    ├── 5_Balloon_plot_downstream_analyses.R
    ├── cell_level_pred_vs_ctrl_analysis.py
    ├── cell_level_ssl_explainability.py
    ├── cell_proportions_analysis.py
    ├── pre_MDS_pred_ipssr.py
    ├── pre_MN_mutation_boxplots.py
    └── preleukemia_shap_heatmaps.py
```

---

## Pipeline overview

### Stage 1 — data preprocessing (`1_data_preprocessing/`)

| Script | Purpose |
|---|---|
| `1_collect_and_combine_data.R` | Harmonise lab columns across HUS, Thailand, MLL and Croatia cohorts and attach outcome labels |
| `2_add_image_features.R` | Join aggregated cell-morphology image statistics to the clinical/lab table |
| `3_split_process.R` | Train / validation / test split and post-split processing; emit the CSV inputs used by every downstream model |
| `4_univariate_cox_regression.R` | Univariate Cox regression per feature and forest plots, stratified by cohort |

### Stage 2 — data characterization (`2_data_characterization/`)

| Script | Purpose |
|---|---|
| `1_comorbidities_healthy.R` | Inventory ICD diagnoses observed before / at sampling for controls and pre-leukaemia subjects |
| `2_ICD_10_preMN_vs_control.R` | ICD-10 top-diagnosis comparison between pre-myeloid-neoplasm and control subjects |
| `3_healthy_inpatient_visits.R` | Hospitalisation patterns in controls and pre-leukaemia subjects |
| `4_number_of_cells.R` | Cell counts per cohort centre |
| `5_baseline_table.R` | Baseline characteristics tables (overall, by group, by set) |
| `6_CBC_vs_SSL_correlation.R` | Correlation between CBC differential counts and SSL image-derived cell proportions |
| `cell_proportions_per_group.py` | Cell-type proportions across control / pre-MN / MDS / AML, with age/sex KNN-matched controls; boxplots with pairwise Mann-Whitney annotation and pre-MN-vs-control line plots binned by age |
| `preleukemia_vs_control_sample_level.py` | Per-cell-type sample-level morphology comparison (preleukemia vs. control) using Mann-Whitney U + Benjamini-Hochberg FDR; emits a signed −log10 adjP scatter per cell type and per-feature boxplots for highly significant features |

### Stage 3 — modelling, evaluation, downstream analyses (`3_model_training/`)

The modelling code is mostly Python (PyTorch / XGBoost) with R scripts for
downstream summaries and visualisations. All survival models use a Cox
proportional-hazards objective.

| Script | Purpose |
|---|---|
| `000_setup_conda_env.sh` | Create the conda environment `preleukemia` |
| `001_preprocessing.R` | Build a per-patient index and an `image_features.parquet` matrix (mean/max embeddings + cell-type fractions) |
| `002_celltype_agg.py` | Stream all per-cell parquets to produce per-cell-type mean / p05 / p95 embeddings per patient |
| `003_celltype_build_celltype_features.py` | Build per-cell-type morphology features (mean, p95, p05 for each embedding dimension — 13 824 raw features) |
| `004_xgboost_celltype_feature_selection.py` | Age-adjusted Lagrange-multiplier score test; selects the top 1 000 features |
| `005_abmil_cox.py` | Train gated ABMIL with Cox loss; F10 (β² = 10) threshold on validation |
| `006_transformer_cox.py` | Cell-type-aware Transformer MIL with Cox loss (CLS token, 2-layer, 4-head) |
| `007_maxpool_cox.py` | MaxPool MIL baseline with Cox loss |
| `008_xgboost_cox_celltype.py` | XGBoost-Cox all-feature model (all / clinical / morphology feature sets); F10 threshold |
| `009_xgboost_celltype_ablation_topk.py` | Top-K (100 / 500 / 1 000) feature-budget ablation for binary XGBoost |
| `010_xgboost_cox_celltype_ablation_topk.py` | Top-K feature-budget ablation for XGBoost-Cox |
| `011_xgboost_celltype_model_training.py` | Binary XGBoost model (kept for reference comparison) |
| `012_confusion_matrices.py` | Confusion matrices and performance CSVs for all models |
| `013_time_dependent_auroc.py` | Time-dependent AUROC at 1 / 2 / 3 / 5 years |
| `014_xgboost_cox_celltype_predictions.py` | Assemble per-sample predictions from the XGBoost-Cox models |
| `015_xgboost_celltype_final_predictions.py` | Assemble per-sample predictions from the binary XGBoost models |
| `016_xgboost_cox_celltype_export_model_data.py` | Export feature matrices and model artefacts for the XGBoost-Cox model |
| `017_xgboost_celltype_export_final_model_data.py` | Export feature matrices and model artefacts for the binary XGBoost model |
| `018_bootstrap_ci.py` | Shared utility: stratified bootstrap CI computation |
| `019_survival_analysis.py` | Kaplan-Meier cumulative-incidence curves and log-rank tests (Python) |
| `020_xgboost_sensitivity_analysis.py` | Sensitivity analysis for the binary XGBoost model across cohorts and subgroups |
| `021_xgboost_cox_sensitivity_analysis.py` | Sensitivity analysis for the XGBoost-Cox model across cohorts and subgroups |
| `022_xgboost_celltype_SHAP_extraction.py` | SHAP extraction for the XGBoost-Cox all-feature model |
| `023_xgboost_SHAP_extraction.py` | SHAP extraction for the binary XGBoost all-feature model |
| `024_celltypes_in_SSL.R` | Cell-type distribution of the top-1 000 selected features |
| `025_cindex_table.py` | C-index table across all Cox models on validation and test sets |
| `026_model_comparison.py` | Pairwise model comparison with paired bootstrap permutation tests |
| `027_decision_curve_analysis.py` | Decision curve analysis for the XGBoost-Cox model |
| `028_cindex_by_horizon.py` | Harrell's C-index at 1 / 2 / 3 / 5 years with pairwise bootstrap comparisons |
| `029_genomics.R` | Wilcoxon tests linking driver mutations / cytogenetic abnormalities to morphology features |
| `030_balloon_plot_downstream_analyses.R` | Balloon plots of downstream clinical/lab comparisons (Preleukemia vs. Control, and TP/TN/FP/FN subgroups) |
| `031_KM_curve.R` | Kaplan-Meier cumulative-incidence curves stratified by predicted risk group; Cox models and C-index |
| `032_performance.R` | Final performance summary — confusion matrices, ROC / PR curves, per-cohort and per-disease metrics |
| `033_performance_comparison.R` | Test-set performance metrics with bootstrap 95% CIs for all three XGBoost-Cox feature sets; pairwise comparisons with Holm correction |
| `034_decision_curve_analysis.R` | Decision curve analysis (R, `dcurves`) for the XGBoost-Cox model at a 5-year horizon; the raw hazard score is calibrated to a probability with a Cox model fitted on the training set |
| `035_Age_subgroup.R` | Age-stratified performance analysis (<50 vs ≥50 years): confusion matrices, C-index, AUROC, PRAUC per age group |
| `036_model_calibration.R` | Test-set calibration of the XGBoost-Cox model at 1–5 years: decile-grouped observed Kaplan-Meier event probability vs. mean log-hazard score |
| `cox_eval.py` | Shared evaluation helper: concordance index, time-stratified metrics, calibration |
| `run_pipeline.sh` | Shell script running scripts 001–036 in order; accepts an optional range (e.g. `bash run_pipeline.sh 005 015`) |

### Stage 4 — model explainability (`4_model_explainability/`)

Post-hoc cell-level analyses that interpret the final XGBoost-Cox classifier by
asking *which morphological properties differ between the cells the model
treats as informative,* and how model predictions relate to clinical risk
scores and driver mutations. The two cell-level scripts compute Mann-Whitney U
tests with Cliff's delta effect sizes and Benjamini-Hochberg FDR adjustment.

| Script | Purpose |
|---|---|
| `1_SHAP.R` | SHAP value visualisation: per-feature SHAP-vs-value PNGs and a top-feature panel |
| `2_preleukemia_profile.R` | Morphological profile of pre-MN subjects vs. controls based on top SHAP features |
| `3_Cell_selection.R` | Select and characterise cells with high model-assigned importance |
| `4_CompareCBC.R` | Compare CBC parameters between predicted risk groups |
| `5_Balloon_plot_downstream_analyses.R` | Balloon plots of morphological comparisons across model-predicted subgroups |
| `cell_level_pred_vs_ctrl_analysis.py` | Per-cell-type morphology comparison between samples *predicted* as preleukemia and samples *predicted* as control; produces per-cell-type and pooled volcano plots, a diverging Cliff's-delta plot of significant features, and an overlay against the observed-label comparison |
| `cell_level_ssl_explainability.py` | For top-SHAP SSL features, splits samples into high vs. low groups at the training-set median and compares cell morphology between the two groups; emits diverging Cliff's-delta plots plus continuous / binary distribution plots |
| `cell_proportions_analysis.py` | Age- and sex-matched (KNN) control selection and cell-type proportion comparison across Control / Pre-MN / MDS (incl. MDS/MPN) / AML |
| `pre_MDS_pred_ipssr.py` | Correctness of XGBoost-Cox predictions in pre-MDS test samples stratified by IPSS-R risk class (all samples, and MDS subtype only) |
| `pre_MN_mutation_boxplots.py` | Top SHAP features in pre-AML patients stratified by TET2 and SRSF2 mutation status (boxplots with statistical annotation) |
| `preleukemia_shap_heatmaps.py` | Hierarchically clustered heatmaps (Ward linkage, z-scored, median-imputed) of the top SHAP features in the pre-AML and pre-MDS cohorts |

### Numbering convention

Scripts inside each stage folder are numbered in their intended execution
order. The folders themselves are numbered (`1_data_preprocessing`,
`2_data_characterization`, `3_model_training`, `4_model_explainability`) to
suggest the order in which they should be run. The explainability scripts
in stage 4 depend on outputs of stage 3 (final XGBoost-Cox predictions and
SHAP-ranked feature lists) and on the per-cell parquet store produced in
stage 1.

---

## Setup

### R

R 4.2 or newer is recommended.

```bash
Rscript install_packages.R
```

The script installs every CRAN package referenced by the R code in this
repository (`tidyverse`, `data.table`, `arrow`, `xgboost`, `SHAPforxgboost`,
`survival`, `survminer`, `survivalROC`, `pROC`, `PRROC`, `MLmetrics`, `gt`,
`gtsummary`, `officer`, `ggpubr`, `ggsignif`, `patchwork`, `pheatmap`,
`Hmisc`, `MatchIt`, `caret`, `rBayesianOptimization`, `rms`, `uwot`, and
others). It is safe to re-run — already-installed packages are skipped.

Several R scripts also `source()` two project-internal helpers:

- `mounts/research/src/Rfunctions/library.R` — loads commonly used libraries
  in our cluster environment.
- `parameters` — short text file with shared base paths.

When running outside our environment you may either replace those `source()`
calls with explicit `library()` calls (everything they pull in is installed
by `install_packages.R`) or recreate `library.R` locally.

### Python

A conda environment is provided. From the repository root (an identical copy
of the script is also in `3_model_training/`):

```bash
bash 000_setup_conda_env.sh
conda activate preleukemia
```

The environment uses Python 3.10 and CPU-only PyTorch, plus XGBoost, polars,
scikit-learn, lifelines, SHAP, and the usual scientific stack. No CUDA is
required. It also installs `statannotations` and `adjustText` (via pip),
which are used by the cell-proportion and explainability scripts.

If you prefer not to use conda, an equivalent `requirements.txt` is provided
at the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note that pip will not pin a CPU-only PyTorch build — install the wheel
appropriate for your platform from <https://pytorch.org/get-started/locally/>
if you need a specific variant.

### Paths

All scripts use paths rooted at `mounts/research/.../Preleukemia_mgg/` — the
on-cluster project layout. To run elsewhere, search-and-replace the root path
to your local equivalent, or edit `parameters`.

---

## How to run the pipeline

Run the four stages in folder order, and run scripts inside each folder in
numeric order.

```bash
# Stage 1 — data preprocessing
Rscript 1_data_preprocessing/1_collect_and_combine_data.R
Rscript 1_data_preprocessing/2_add_image_features.R
Rscript 1_data_preprocessing/3_split_process.R
Rscript 1_data_preprocessing/4_univariate_cox_regression.R

# Stage 2 — data characterization
for f in 2_data_characterization/*.R; do Rscript "$f"; done
python 2_data_characterization/cell_proportions_per_group.py
python 2_data_characterization/preleukemia_vs_control_sample_level.py

# Stage 3 — modelling (Python)
cd 3_model_training
Rscript 001_preprocessing.R
python 002_celltype_agg.py
python 003_celltype_build_celltype_features.py
python 004_xgboost_celltype_feature_selection.py

# MIL-Cox models
python 005_abmil_cox.py
python 006_transformer_cox.py
python 007_maxpool_cox.py

# XGBoost-Cox model
python 008_xgboost_cox_celltype.py
python 009_xgboost_celltype_ablation_topk.py
python 010_xgboost_cox_celltype_ablation_topk.py
python 011_xgboost_celltype_model_training.py   # binary reference model

# Evaluation
python 012_confusion_matrices.py
python 013_time_dependent_auroc.py
python 014_xgboost_cox_celltype_predictions.py
python 015_xgboost_celltype_final_predictions.py
python 016_xgboost_cox_celltype_export_model_data.py
python 017_xgboost_celltype_export_final_model_data.py
python 018_bootstrap_ci.py
python 019_survival_analysis.py
python 020_xgboost_sensitivity_analysis.py
python 021_xgboost_cox_sensitivity_analysis.py
python 022_xgboost_celltype_SHAP_extraction.py
python 023_xgboost_SHAP_extraction.py
Rscript 024_celltypes_in_SSL.R
python 025_cindex_table.py
python 026_model_comparison.py
python 027_decision_curve_analysis.py
python 028_cindex_by_horizon.py

# Downstream R analyses
Rscript 029_genomics.R
Rscript 030_balloon_plot_downstream_analyses.R
Rscript 031_KM_curve.R
Rscript 032_performance.R
Rscript 033_performance_comparison.R
Rscript 034_decision_curve_analysis.R
Rscript 035_Age_subgroup.R
Rscript 036_model_calibration.R

# Stage 4 — model explainability
cd ../4_model_explainability
Rscript 1_SHAP.R
Rscript 2_preleukemia_profile.R
Rscript 3_Cell_selection.R
Rscript 4_CompareCBC.R
Rscript 5_Balloon_plot_downstream_analyses.R
python cell_level_pred_vs_ctrl_analysis.py
python cell_level_ssl_explainability.py
python cell_proportions_analysis.py
python pre_MDS_pred_ipssr.py
python pre_MN_mutation_boxplots.py
python preleukemia_shap_heatmaps.py
```

Alternatively, all of stage 3 (scripts 001–036) can be run in one go with the
orchestration script:

```bash
cd 3_model_training
bash run_pipeline.sh            # all of 001–036
bash run_pipeline.sh 005 015    # only 005–015 (inclusive)
```

---

## Data availability

The raw electronic-health-record and laboratory data used here are subject to
institutional data-protection agreements and are not redistributable. The
processed feature tables and trained model checkpoints can be made available
to qualified researchers on request — see the corresponding manuscript for
contact details.

---

## Citation

If you use this code, please cite:

> TODO — manuscript reference will be added on publication.

A BibTeX entry will be provided here once the paper is accepted.

---

## License

This code is released under the **MIT License**. See the [`LICENSE`](LICENSE)
file at the repository root for the full text.

---

## Contact

Questions about the code can be addressed to the corresponding author of the
manuscript or filed as an issue on this repository.
