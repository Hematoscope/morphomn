#!/usr/bin/env bash
# =============================================================================
# setup_conda_env.sh
# Creates the "preleukemia" conda environment with all required dependencies.
#
# Usage:
#   bash setup_conda_env.sh
#
# After creation, activate with:
#   conda activate preleukemia
#
# Tested on Ubuntu 22 / Ubuntu 24 (x86_64) with Python 3.10.
# All models run on CPU only — no CUDA required.
# =============================================================================

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r;
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main;

set -euo pipefail

ENV_NAME="preleukemia"
PYTHON_VERSION="3.10"

echo "======================================================"
echo "Creating conda environment: $ENV_NAME (Python $PYTHON_VERSION)"
echo "======================================================"

# ── Create base environment ───────────────────────────────────────────────
conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"

# ── Activate (works in scripts via conda run) ─────────────────────────────
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

conda install conda-libmamba-solver -y;
conda config --set solver libmamba;

echo ""
echo "Installing packages via conda..."

# ── Core numerical / data ─────────────────────────────────────────────────
conda install -y -c conda-forge numpy pandas pyarrow scipy scikit-learn matplotlib seaborn statsmodels openpyxl shap polars py-xgboost psutil
conda install -y -c pytorch pytorch torchvision cpuonly
conda install -y -c conda-forge "blas=*=openblas" nomkl

# ── Plot annotation / label de-overlap (pip-only) ─────────────────────────
pip install statannotations adjustText

echo ""
echo "======================================================"
echo "Environment '$ENV_NAME' ready."
echo ""
echo "Verify with:"
echo "  conda activate $ENV_NAME"
echo "  python -c \"import torch, xgboost, pyarrow; print('All good')\""
echo "======================================================"
