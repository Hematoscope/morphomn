"""
Sample-level morphological comparison: preleukemia vs. control.

For each cell type (basophils, eosinophils, neutrophils, monocytes,
lymphocytes), this script compares per-sample summary morphology features
between preleukemia and control patients using two-sided Mann-Whitney U
tests. P-values are adjusted across features within a cell type using
Benjamini-Hochberg FDR.

The script produces, per cell type:
  * Per-feature boxplots with significance annotation (saved only when the
    raw p-value is below 0.01).
  * A scatter plot of signed -log10 adjusted p-values, where the sign of
    the effect indicates whether the preleukemia median exceeds the control
    median.

Input
-----
``../clinical_and_image_data_clean.csv`` containing one row per sample with
a ``group`` column (``control`` / ``preleukemia``) and the cell-type-specific
summary features listed below.

Outputs
-------
PNG figures saved under ``sample_level_preleukemia_vs_control/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from scipy.stats import mannwhitneyu
from statannotations.Annotator import Annotator
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_CSV = "../clinical_and_image_data_clean.csv"
OUTPUT_DIR = Path("sample_level_preleukemia_vs_control")

# Per-cell-type feature sets. Neutrophils additionally include
# segmentation/granulation indicator columns; the "normal" categories are
# intentionally omitted as reference levels.
FEATURE_SETS: dict[str, list[str]] = {
    "Basophils": [
        "Basophils_nucleus_area_median",
        "Basophils_nucleus_solidity_median",
        "Basophils_entire_area_median",
        "Basophils_entire_solidity_median",
        "Basophils_entire_N:C-ratio_median",
        "Basophils-vacuolated",
    ],
    "Eosinophils": [
        "Eosinophils_nucleus_area_median",
        "Eosinophils_nucleus_solidity_median",
        "Eosinophils_entire_area_median",
        "Eosinophils_entire_solidity_median",
        "Eosinophils_entire_N:C-ratio_median",
        "Eosinophils-vacuolated",
    ],
    "Neutrophils": [
        "Segmented_neutrophils_nucleus_area_median",
        "Segmented_neutrophils_nucleus_solidity_median",
        "Segmented_neutrophils_entire_area_median",
        "Segmented_neutrophils_entire_solidity_median",
        "Segmented_neutrophils_entire_N:C-ratio_median",
        "Segmented_neutrophils-vacuolated",
        "Segmented_neutrophils-neut_gran_hypo",
        "Segmented_neutrophils-neut_gran_hyper",
        "Segmented_neutrophils-neut_segm_hypo",
        "Segmented_neutrophils-neut_segm_hyper",
    ],
    "Monocytes": [
        "Monocytes_nucleus_area_median",
        "Monocytes_nucleus_solidity_median",
        "Monocytes_entire_area_median",
        "Monocytes_entire_solidity_median",
        "Monocytes_entire_N:C-ratio_median",
        "Monocytes-vacuolated",
    ],
    "Lymphocytes": [
        "Lymphocytes_nucleus_area_median",
        "Lymphocytes_nucleus_solidity_median",
        "Lymphocytes_entire_area_median",
        "Lymphocytes_entire_solidity_median",
        "Lymphocytes_entire_N:C-ratio_median",
        "Lymphocytes-vacuolated",
    ],
}

# Statistical and plotting parameters.
ALPHA = 0.05
BOXPLOT_SAVE_THRESHOLD = 0.01  # save per-feature boxplots only when p < this.
SCATTER_FIGSIZE = (6, 10)
FONT_SIZE = 15
FEATURE_FONT_SIZE = 12

# Colours for the scatter plot.
COLOR_POSITIVE = "#80cdc1"  # preleukemia median > control median
COLOR_NEGATIVE = "#018571"  # control median > preleukemia median


# ---------------------------------------------------------------------------
# Per-feature boxplot
# ---------------------------------------------------------------------------

def save_feature_boxplot(
    cell_stats: pd.DataFrame,
    col: str,
    celltype_name: str,
    output_dir: Path,
) -> None:
    """Save a control-vs-preleukemia boxplot for a single feature.

    Significance is annotated via ``statannotations`` using a Mann-Whitney U
    test with star formatting.
    """
    fig, ax = plt.subplots(figsize=(4, 5))
    sns.boxplot(data=cell_stats, x="group", y=col, ax=ax)

    annotator = Annotator(ax, [("control", "preleukemia")], data=cell_stats, x="group", y=col)
    annotator.configure(test="Mann-Whitney", text_format="star", loc="inside")
    annotator.apply_and_annotate()
    sns.despine(ax=ax)

    path = output_dir / celltype_name
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / f"{col}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-cell-type comparison + scatter
# ---------------------------------------------------------------------------

def plot_scatter(
    features: list[str],
    ctr_data: pd.DataFrame,
    preleukemia_data: pd.DataFrame,
    celltype_name: str,
    cell_stats: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """Run per-feature Mann-Whitney tests and plot a signed -log10 scatter.

    For each feature, the U-statistic-based Cliff's delta is recorded, the
    direction of the effect (sign of median difference) is computed, and a
    boxplot is saved when the raw p-value is below ``BOXPLOT_SAVE_THRESHOLD``.

    P-values are adjusted within the cell type using Benjamini-Hochberg FDR.
    A small jitter is added to x-positions to disambiguate overlapping
    points; significant features are labelled with non-overlapping text.

    Notes
    -----
    To avoid breaking the signed -log10 transform when the medians are equal
    (sign of zero), such features have their p-adj set to 1 and their
    direction set to +1.
    """
    comparison_df = pd.DataFrame(
        index=features,
        columns=[
            "Control_median",
            "Preleukemia_median",
            "larger",
            "p_value",
            "effect_size",
            "n_control",
            "n_preleukemia",
        ],
    )

    for col in features:
        x = ctr_data[col].dropna()
        y = preleukemia_data[col].dropna()

        stat, p = mannwhitneyu(x, y, alternative="two-sided")
        effect_size = (2 * stat) / (len(x) * len(y)) - 1
        larger = "Control" if x.median() > y.median() else "Preleukemia"

        comparison_df.loc[col, "Control_median"] = ctr_data[col].median()
        comparison_df.loc[col, "Preleukemia_median"] = preleukemia_data[col].median()
        comparison_df.loc[col, "larger"] = larger
        comparison_df.loc[col, "p_value"] = p
        comparison_df.loc[col, "effect_size"] = effect_size
        comparison_df.loc[col, "n_control"] = len(x)
        comparison_df.loc[col, "n_preleukemia"] = len(y)

        if p < BOXPLOT_SAVE_THRESHOLD:
            save_feature_boxplot(cell_stats, col, celltype_name, output_dir)

    # Benjamini-Hochberg adjustment across the feature set.
    comparison_df["p_adj"] = multipletests(comparison_df["p_value"], method="fdr_bh")[1]

    # Signed -log10(p_adj): sign carries the direction of the median shift.
    comparison_df["direction"] = np.sign(
        comparison_df["Preleukemia_median"] - comparison_df["Control_median"]
    )
    # Guard against zero-direction features that would zero out signed_log_p.
    comparison_df.loc[comparison_df["direction"] == 0, "p_adj"] = 1
    comparison_df["direction"] = comparison_df["direction"].replace(0, 1)
    comparison_df["p_adj"] = pd.to_numeric(comparison_df["p_adj"], errors="coerce")
    comparison_df["signed_log_p"] = (
        -np.log10(comparison_df["p_adj"]) * comparison_df["direction"]
    )

    # Horizontal position + small jitter for visual separation.
    comparison_df["x"] = np.arange(len(comparison_df))
    comparison_df["x_jitter"] = comparison_df["x"] + np.random.normal(
        0, 0.002, len(comparison_df)
    )

    fig = plt.figure(figsize=SCATTER_FIGSIZE)

    sig = comparison_df["p_adj"] < ALPHA
    pos = comparison_df["signed_log_p"] > 0
    neg = comparison_df["signed_log_p"] < 0

    plt.scatter(
        comparison_df.loc[~sig, "x_jitter"],
        comparison_df.loc[~sig, "signed_log_p"],
        color="lightgray",
        s=40,
        label="Not significant",
    )
    plt.scatter(
        comparison_df.loc[sig & pos, "x_jitter"],
        comparison_df.loc[sig & pos, "signed_log_p"],
        color=COLOR_POSITIVE,
        s=100,
        label="Group1 > Group2",
    )
    plt.scatter(
        comparison_df.loc[sig & neg, "x_jitter"],
        comparison_df.loc[sig & neg, "signed_log_p"],
        color=COLOR_NEGATIVE,
        s=100,
        label="Group2 > Group1",
    )

    threshold = -np.log10(ALPHA)
    plt.axhline(threshold, linestyle="--", color="black", linewidth=1, alpha=0.3)
    plt.axhline(-threshold, linestyle="--", color="black", linewidth=1, alpha=0.3)

    texts = [
        plt.text(row["x_jitter"], row["signed_log_p"], str(idx), fontsize=FEATURE_FONT_SIZE)
        for idx, row in comparison_df.iterrows()
        if row["p_adj"] < ALPHA
    ]
    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    plt.ylabel("Signed -log10(adjP)", fontsize=FONT_SIZE)
    plt.xlabel(celltype_name, fontsize=FONT_SIZE)
    plt.xticks([])
    plt.yticks(fontsize=FONT_SIZE)
    plt.tight_layout()
    fig.savefig(output_dir / f"{celltype_name}_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return comparison_df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cell_stats = pd.read_csv(INPUT_CSV)
    cell_stats["group"] = pd.Categorical(
        cell_stats["group"],
        categories=["control", "preleukemia"],
        ordered=True,
    )

    ctr = cell_stats[cell_stats["group"] == "control"].reset_index(drop=True)
    preleukemia = cell_stats[cell_stats["group"] == "preleukemia"].reset_index(drop=True)

    for celltype_name, features in FEATURE_SETS.items():
        plot_scatter(
            features=features,
            ctr_data=ctr,
            preleukemia_data=preleukemia,
            celltype_name=celltype_name,
            cell_stats=cell_stats,
            output_dir=OUTPUT_DIR,
        )


if __name__ == "__main__":
    main()
