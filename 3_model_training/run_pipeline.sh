#!/usr/bin/env bash
# run_pipeline.sh
# Run the full preleukemia ML pipeline in sequential order.
# Usage:
#   bash run_pipeline.sh            # run all scripts
#   bash run_pipeline.sh 005 015    # run only scripts 005–015 (inclusive)
#
# Each script prints its name and command before execution.
# Exit on first failure (set -e); override with: bash run_pipeline.sh || true

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Optional range filter ─────────────────────────────────────────────────────
FROM="${1:-001}"
TO="${2:-036}"

# ── Helpers ───────────────────────────────────────────────────────────────────
run_py() {
    local num="$1" script="$2"
    [[ "${num}" < "${FROM}" || "${num}" > "${TO}" ]] && return 0
    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "  [${num}] ${script}"
    echo "  CMD: python3 ${SCRIPT_DIR}/${script}"
    echo "════════════════════════════════════════════════════════"
    python3 "${SCRIPT_DIR}/${script}"
}

run_r() {
    local num="$1" script="$2"
    [[ "${num}" < "${FROM}" || "${num}" > "${TO}" ]] && return 0
    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "  [${num}] ${script}"
    echo "  CMD: Rscript ${SCRIPT_DIR}/${script}"
    echo "════════════════════════════════════════════════════════"
    Rscript "${SCRIPT_DIR}/${script}"
}

# ── Pipeline ──────────────────────────────────────────────────────────────────

# ── Phase 0: Preprocessing ────────────────────────────────────────────────────
run_r  "001" "001_preprocessing.R"
run_py "002" "002_celltype_agg.py"
run_py "003" "003_celltype_build_celltype_features.py"

# ── Phase 1: Feature selection ────────────────────────────────────────────────
run_py "004" "004_xgboost_celltype_feature_selection.py"

# ── Phase 2: Model training ───────────────────────────────────────────────────
run_py "005" "005_abmil_cox.py"
run_py "006" "006_transformer_cox.py"
run_py "007" "007_maxpool_cox.py"
run_py "008" "008_xgboost_cox_celltype.py"
run_py "009" "009_xgboost_celltype_ablation_topk.py"
run_py "010" "010_xgboost_cox_celltype_ablation_topk.py"
run_py "011" "011_xgboost_celltype_model_training.py"

# ── Phase 3: Evaluation ───────────────────────────────────────────────────────
run_py "012" "012_confusion_matrices.py"
run_py "013" "013_time_dependent_auroc.py"
run_py "014" "014_xgboost_cox_celltype_predictions.py"
run_py "015" "015_xgboost_celltype_final_predictions.py"

# ── Phase 4: Export ───────────────────────────────────────────────────────────
run_py "016" "016_xgboost_cox_celltype_export_model_data.py"
run_py "017" "017_xgboost_celltype_export_final_model_data.py"

# ── Phase 5: Downstream analysis ─────────────────────────────────────────────
run_py "018" "018_bootstrap_ci.py"
run_py "019" "019_survival_analysis.py"
run_py "020" "020_xgboost_sensitivity_analysis.py"
run_py "021" "021_xgboost_cox_sensitivity_analysis.py"
run_py "022" "022_xgboost_celltype_SHAP_extraction.py"
run_py "023" "023_xgboost_SHAP_extraction.py"

# ── Phase 6: Post-hoc R analysis ─────────────────────────────────────────────
run_r  "024" "024_celltypes_in_SSL.R"
run_py "025" "025_cindex_table.py"
run_py "026" "026_model_comparison.py"
run_py "027" "027_decision_curve_analysis.py"
run_py "028" "028_cindex_by_horizon.py"

# ── Phase 7: Genomics and downstream R analyses ───────────────────────────────
run_r  "029" "029_genomics.R"
run_r  "030" "030_balloon_plot_downstream_analyses.R"
run_r  "031" "031_KM_curve.R"
run_r  "032" "032_performance.R"
run_r  "033" "033_performance_comparison.R"
run_r  "034" "034_decision_curve_analysis.R"
run_r  "035" "035_Age_subgroup.R"
run_r  "036" "036_model_calibration.R"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  Pipeline complete (${FROM}–${TO})."
echo "════════════════════════════════════════════════════════"
