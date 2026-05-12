# Preleukemia — code repository

This repository contains the analysis and modeling code used in our study on
predicting future haematological malignancy (acute myeloid leukaemia [AML],
myelodysplastic syndrome [MDS], and myelofibrosis [MF]) from **routinely
acquired peripheral-blood smear and bone-marrow morphology images**.

The pipeline links cell-morphology image features (extracted by a
self-supervised cell encoder) with electronic-health-record laboratory values,
demographics, and diagnoses, and trains several classifier families:

- Multiple-instance learning (MIL) deep models: **gated ABMIL** and a
  **cell-type-aware Transformer-MIL**.
- A **MaxPool MIL** baseline.
- Gradient-boosted decision trees: **XGBoost** (with mean/max embedding
  pooling and a per-celltype p95/p05 feature variant).

Model interpretability is assessed with attention weights, gradient×input,
and SHAP.

---

## Repository layout

```
final_scripts/
├── README.md                                 # this file
├── LICENSE                                   # MIT
├── install_packages.R                        # install all CRAN R packages
├── parameters                                # shared path variables
│
├── 1_data_preprocessing/                     # build the modelling dataset
│   ├── 1_collect_and_combine_data.R
│   ├── 2_add_image_features.R
│   ├── 3_univariate_log_regression.R
│   ├── 4_join_clinical_image_to_umap.R
│   └── 5_split_process.R
│
├── 2_data_characterization/                  # cohort description, baseline stats
│   ├── 1_comorbidities_healthy.R
│   ├── 2_ICD_10_preMN_vs_control.R
│   ├── 3_healthy_inpatient_visits.R
│   ├── 4_number_of_cells.R
│   ├── 5_baseline_table.R
│   ├── 6_myelocytes.R
│   └── 7_CBC_vs_SSL_correlation.R
│
└── 3_model_training/                         # ML training, evaluation, downstream
    ├── 00a_setup_conda_env.sh
    ├── 00b_preprocessing.R
    ├── 01_celltype_agg.py
    ├── 02_abmil.py
    ├── 03_transformer_mil.py
    ├── 04a_lgbm_maxpool.py
    ├── 04b_maxpool_mil_ablation.py
    ├── 05_maxpool_cell_importance.py
    ├── 06_maxpool_predictions.py
    ├── 07_confusion_matrices.py
    ├── 08_feature_importance.py
    ├── 09_xgboost_meanmax_ablation.py
    ├── 10_xgboost_meanmax_predictions.py
    ├── 11_xgboost_meanmax_export_model_data.py
    ├── 12_xgboost_celltype_build_celltype_features.py
    ├── 13_xgboost_celltype_ablation_topk.py
    ├── 14_xgboost_celltype_feature_selection.py
    ├── 15_xgboost_celltype_SHAP_extraction.R
    ├── 16_xgboost_celltype_model_training.py
    ├── 17a_xgboost_SHAP_extraction.R
    ├── 17b_SHAP.R
    ├── 18_xgboost_celltype_final_predictions.py
    ├── 19_xgboost_celltype_export_final_model_data.py
    ├── 20_model_calibration.R
    ├── 21_celltypes_in_SSL.R
    ├── 22_genomics.R
    ├── 23_Balloon_plot_downstream_analyses.R
    ├── 24_KM_curve.R
    └── 25_performance.R
```

---

## Pipeline overview

### Stage 1 — data preprocessing (`1_data_preprocessing/`)

| Script | Purpose |
|---|---|
| `1_collect_and_combine_data.R` | Harmonise lab columns across HUS, Thailand, MLL and Croatia cohorts and attach outcome labels |
| `2_add_image_features.R` | Join aggregated cell-morphology image statistics to the clinical/lab table |
| `3_univariate_log_regression.R` | Univariate logistic regression per feature and forest plots, stratified by cohort |
| `4_join_clinical_image_to_umap.R` | Train a 32-dimensional UMAP embedding from per-cell features and create the train/val/test parquet splits |
| `5_split_process.R` | Train / validation / test split and post-split processing; emit the CSV inputs used by every downstream model |

### Stage 2 — data characterization (`2_data_characterization/`)

| Script | Purpose |
|---|---|
| `1_comorbidities_healthy.R` | Inventory ICD diagnoses observed before / at sampling for controls and pre-leukaemia subjects |
| `2_ICD_10_preMN_vs_control.R` | ICD-10 top-diagnosis comparison between pre-myeloid-neoplasm and control subjects |
| `3_healthy_inpatient_visits.R` | Hospitalisation patterns in controls and pre-leukaemia subjects |
| `4_number_of_cells.R` | Cell counts per cohort centre |
| `5_baseline_table.R` | Baseline characteristics tables (overall, by group, by set) |
| `6_myelocytes.R` | Myelocyte prevalence in controls vs. pre-myeloid-neoplasm subjects |
| `7_CBC_vs_SSL_correlation.R` | Correlation between CBC differential counts and SSL image-derived cell proportions |

### Stage 3 — modelling, evaluation, downstream analyses (`3_model_training/`)

The modelling code is mostly Python (PyTorch / XGBoost) with R helpers for
SHAP extraction and downstream summaries.

| Script | Purpose |
|---|---|
| `00a_setup_conda_env.sh` | Create the conda environment `preleukemia` |
| `00b_preprocessing.R` | Build a per-patient index and an `image_features.parquet` matrix (mean/max embeddings + cell-type fractions) |
| `01_celltype_agg.py` | Stream all per-cell parquets once to produce per-celltype mean embeddings per patient and a reservoir-sampled cell set for MIL |
| `02_abmil.py` | Train gated ABMIL with cell-type embeddings; F10 (β² = 10) metric |
| `03_transformer_mil.py` | Cell-type-aware Transformer MIL (CLS token, 2-layer, 4-head) |
| `04a_lgbm_maxpool.py` | MaxPool MIL baseline (mean / max embedding pooling with a clinical branch) |
| `04b_maxpool_mil_ablation.py` | Clinical-only / morphology-only MaxPool ablations |
| `05_maxpool_cell_importance.py` | Per-cell attribution scores for MaxPool MIL |
| `06_maxpool_predictions.py` | MaxPool predictions on validation / test |
| `07_confusion_matrices.py` | Confusion matrices and a model-performance CSV for the MIL models |
| `08_feature_importance.py` | Feature importance for the MIL models (MaxPool gradient×input, ABMIL gradient + attention, Transformer gradient + CLS attention) |
| `09_xgboost_meanmax_ablation.py` | Three XGBoost variants (all / clinical-only / morphology-only) using mean+max pooled embeddings + fractions; SHAP |
| `10_xgboost_meanmax_predictions.py` | Assemble per-sample predictions across the three XGBoost variants |
| `11_xgboost_meanmax_export_model_data.py` | Export the feature matrices used by the mean/max XGBoost models |
| `12_xgboost_celltype_build_celltype_features.py` | Build per-celltype morphology features (mean, p95, p05 for each embedding dim per cell type — 13 824 features) |
| `13_xgboost_celltype_ablation_topk.py` | Top-K (100 / 500 / 1 000) feature-budget ablation |
| `14_xgboost_celltype_feature_selection.py` | Age-adjusted Lagrange-multiplier score test; selects the top 1 000 features |
| `15_xgboost_celltype_SHAP_extraction.R` | SHAP values for the celltype "all" XGBoost model (top 25 features) |
| `16_xgboost_celltype_model_training.py` | Final XGBoost models trained on the top-1 000 per-celltype features |
| `17a_xgboost_SHAP_extraction.R` | SHAP extraction for the celltype "all" model |
| `17b_SHAP.R` | SHAP value visualisation: per-feature SHAP-vs-value PNGs and a top-10 panel |
| `18_xgboost_celltype_final_predictions.py` | Assemble per-sample predictions from the three celltype XGBoost models |
| `19_xgboost_celltype_export_final_model_data.py` | Export the feature matrices used by the celltype XGBoost models |
| `20_model_calibration.R` | Calibration plot of final XGBoost predictions using `rms::val.prob` |
| `21_celltypes_in_SSL.R` | Cell-type distribution of the top-1 000 selected features |
| `22_genomics.R` | Wilcoxon tests linking driver mutations / cytogenetic abnormalities to morphology features |
| `23_Balloon_plot_downstream_analyses.R` | Balloon plots of downstream clinical/lab comparisons (Preleukemia vs. Control, and TP/TN/FP/FN subgroups) |
| `24_KM_curve.R` | Kaplan-Meier cumulative-incidence curves stratified by predicted risk group; Cox models and C-index |
| `25_performance.R` | Final performance summary — confusion matrices, ROC / PR curves, per-cohort and per-disease metrics |

### Numbering convention

Scripts inside each stage folder are numbered in their intended execution
order. The folders themselves are numbered (`1_data_preprocessing`,
`2_data_characterization`, `3_model_training`) to suggest the order in which
they should be run.

---

## Setup

### R

R 4.2 or newer is recommended.

```bash
Rscript final_scripts/install_packages.R
```

The script installs every CRAN package referenced by the R code in this
repository (`tidyverse`, `data.table`, `arrow`, `xgboost`, `SHAPforxgboost`,
`survival`, `survminer`, `pROC`, `PRROC`, `MLmetrics`, `gt`, `gtsummary`,
`officer`, `ggpubr`, `ggsignif`, `patchwork`, `pheatmap`, `Hmisc`, `MatchIt`,
`caret`, `rBayesianOptimization`, `rms`, `uwot`, and others). It is safe to
re-run — already-installed packages are skipped.

Several R scripts also `source()` two project-internal helpers:

- `mounts/research/src/Rfunctions/library.R` — loads commonly used libraries
  in our cluster environment.
- `final_scripts/parameters` — short text file with shared base paths.

When running outside our environment you may either replace those `source()`
calls with explicit `library()` calls (everything they pull in is installed
by `install_packages.R`) or recreate `library.R` locally.

### Python

A conda environment is provided. From `3_model_training/`:

```bash
bash 00a_setup_conda_env.sh
conda activate preleukemia
```

The environment uses Python 3.10 and CPU-only PyTorch, plus XGBoost, polars,
scikit-learn, SHAP, and the usual scientific stack. No CUDA is required.

### Paths

All scripts use paths rooted at `mounts/research/.../Preleukemia_mgg/` — the
on-cluster project layout. To run elsewhere, search-and-replace the root path
to your local equivalent, or edit `final_scripts/parameters`.

---

## How to run the pipeline

Run the three stages in folder order, and run scripts inside each folder in
numeric order.

```bash
# Stage 1 — data preprocessing
Rscript final_scripts/1_data_preprocessing/1_collect_and_combine_data.R
Rscript final_scripts/1_data_preprocessing/2_add_image_features.R
Rscript final_scripts/1_data_preprocessing/3_univariate_log_regression.R
Rscript final_scripts/1_data_preprocessing/4_join_clinical_image_to_umap.R
Rscript final_scripts/1_data_preprocessing/5_split_process.R

# Stage 2 — data characterization
for f in final_scripts/2_data_characterization/*.R; do Rscript "$f"; done

# Stage 3 — modelling
cd final_scripts/3_model_training
Rscript 00b_preprocessing.R
python 01_celltype_agg.py
python 02_abmil.py
python 03_transformer_mil.py
python 04a_lgbm_maxpool.py
python 04b_maxpool_mil_ablation.py
python 05_maxpool_cell_importance.py
python 06_maxpool_predictions.py
python 07_confusion_matrices.py
python 08_feature_importance.py

# XGBoost — mean/max
python 09_xgboost_meanmax_ablation.py
python 10_xgboost_meanmax_predictions.py
python 11_xgboost_meanmax_export_model_data.py

# XGBoost — per-celltype
python 12_xgboost_celltype_build_celltype_features.py
python 14_xgboost_celltype_feature_selection.py
python 13_xgboost_celltype_ablation_topk.py
python 16_xgboost_celltype_model_training.py
python 18_xgboost_celltype_final_predictions.py
python 19_xgboost_celltype_export_final_model_data.py
Rscript 15_xgboost_celltype_SHAP_extraction.R
Rscript 17a_xgboost_SHAP_extraction.R
Rscript 17b_SHAP.R

# Downstream R analyses
Rscript 20_model_calibration.R
Rscript 21_celltypes_in_SSL.R
Rscript 22_genomics.R
Rscript 23_Balloon_plot_downstream_analyses.R
Rscript 24_KM_curve.R
Rscript 25_performance.R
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
