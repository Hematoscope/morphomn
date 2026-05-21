"""
Cell-level explainability for top SHAP-ranked SSL features.

For each top-ranked self-supervised (SSL) feature identified by SHAP on the
XGBoost classifier, this script tests how the feature partitions cells into
"high" vs. "low" sub-populations and which morphological properties differ
between those sub-populations.

For every feature in ``feature_colors``:
  1. Cells of the relevant cell type are loaded from the parquet store.
  2. Cells are split into a high group and a low group. The split point is
     the 5th percentile for ``*_p05`` features, the 95th percentile for
     ``*_p95`` features, and the median otherwise.
  3. For each morphological feature, a two-sided Mann-Whitney U test is
     computed and converted to Cliff's delta. P-values are adjusted across
     features using Benjamini-Hochberg FDR.
  4. A diverging Cliff's-delta plot is saved, together with per-feature
     boxplots (continuous features) or proportion bar plots (binary
     features) for every morphology with non-negligible effect size.

Inputs
------
- Top-25 SHAP feature list CSV with a ``variable`` column.
- Per-sample parquet files containing cell-level features.

Outputs
-------
PNG figures saved under ``cell_level_SSL_explainability/``.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TOP25_SHAP_CSV = (
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost/top_25_shap.csv"
)
PARQUET_DIR = Path("../../../../../processed_data/Preleukemia_mgg/mgg_data/parquet/")
OUTPUT_DIR = Path("cell_level_SSL_explainability")

# Columns kept from each parquet file alongside the SSL feature being analysed.
CELL_FEATS = [
    "year",
    "album_id",
    "imagepath",
    "celltype",
    "vacuoli",
    "segmentation",
    "granulation",
    "cell_area",
    "nuc_area",
    "cyt_area",
    "cell_solidity",
    "nuc_solidity",
]

# SSL features to explain, mapped to the colour used for their "informative"
# direction in the SHAP analysis ('red' or 'blue'). The colour controls only
# which side of the diverging plot is rendered in which palette colour.
FEATURE_COLORS: dict[str, str] = {
    "X17_MONOCYTE_mean": "blue",
    "X29_SEGMENTED_NEUTROPHIL_p95": "red",
    "X138_MONOCYTE_mean": "blue",
    "X295_SEGMENTED_NEUTROPHIL_p95": "red",
    "X138_MONOCYTE_p95": "blue",
    "X101_LYMPHOCYTE_p05": "red",
    "X372_EOSINOPHIL_mean": "blue",
    "X347_SEGMENTED_NEUTROPHIL_p05": "red",
    "X139_SEGMENTED_NEUTROPHIL_p95": "red",
    "X87_MONOCYTE_p05": "red",
}

# Cell type to explain. The script processes the SSL features whose names
# contain this token.
CELLTYPE = "EOSINOPHIL"

# Morphological features tested against the high/low SSL feature split.
MORPHOLOGY_FEATURES = [
    "vacuoli",
    "Hypersegmented",
    "Hyposegmented",
    "Hypergranulated",
    "Hypogranulated",
    "cell_area",
    "nuc_area",
    "cyt_area",
    "N:C ratio",
    "cell_solidity",
    "nuc_solidity",
]

# Statistical and plotting parameters.
DELTA_THRESH = 0.1
FONT_SIZE = 15


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_cell_data(
    parquet_dir: Path,
    celltype: str,
    ssl_col: str,
) -> pd.DataFrame:
    """Load cell-level features for ``celltype`` from all parquet files.

    Each file is filtered to the target cell type and to the union of the
    SSL column being analysed and the standard cell-morphology columns. The
    ``year`` column is normalised to strip an erroneous ``"_Cella..."``
    suffix when present.
    """
    chunks: list[pd.DataFrame] = []
    for i, f in enumerate(glob.glob(str(parquet_dir / "*.parquet"))):
        df = pq.read_table(f).to_pandas()
        mask = df["year"].str.contains("Cella", na=False)
        df.loc[mask, "year"] = df.loc[mask, "year"].str.split("_").str[0]

        df = df[df["celltype"] == celltype].reset_index(drop=True)
        df = df[[ssl_col] + CELL_FEATS]
        df["sample_id"] = df["album_id"] + "_" + df["year"]
        print(f"[{i}] {len(df)} cells")
        chunks.append(df)
    return pd.concat(chunks, ignore_index=True)


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode segmentation/granulation and compute the N:C ratio.

    The granulation categories arrive mislabeled from upstream and are
    renamed to ``Hypergranulated`` / ``Hypogranulated``.
    """
    seg_feats = pd.get_dummies(data["segmentation"]).astype(int)
    data = pd.concat([data, seg_feats], axis=1)

    gran_feats = pd.get_dummies(data["granulation"]).astype(int)
    gran_feats = gran_feats.rename(
        columns={
            "Hypersegmented": "Hypergranulated",
            "Hyposegmented": "Hypogranulated",
        }
    )
    data = pd.concat([data, gran_feats], axis=1)

    data["N:C ratio"] = data["nuc_area"] / data["cyt_area"]
    return data


# ---------------------------------------------------------------------------
# High/low split
# ---------------------------------------------------------------------------

def split_high_low(
    data: pd.DataFrame, ssl_col: str, feature_name: str
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Split cells into high/low groups based on a percentile threshold.

    Suffix-driven split rules:
      * ``*_p05`` — bottom 5% vs. top 95% (threshold = 5th percentile).
      * ``*_p95`` — top 5% vs. bottom 95% (threshold = 95th percentile).
      * otherwise — top 50% vs. bottom 50% (threshold = median).

    Returns ``(high_group, low_group, red_label, blue_label)`` where the
    labels describe the comparison shown in the diverging plot.
    """
    if feature_name.endswith("p05"):
        threshold = data[ssl_col].quantile(0.05)
        red_label = f"{feature_name} top 95% median > bottom 5% median"
        blue_label = f"{feature_name} bottom 5% median > top 95% median"
    elif feature_name.endswith("p95"):
        threshold = data[ssl_col].quantile(0.95)
        red_label = f"{feature_name} top 5% median > bottom 95% median"
        blue_label = f"{feature_name} bottom 95% median > top 5% median"
    else:
        threshold = data[ssl_col].median()
        red_label = f"{feature_name} top 50% median > bottom 50% median"
        blue_label = f"{feature_name} bottom 50% median > top 50% median"

    high_group = data[data[ssl_col] > threshold].reset_index(drop=True)
    low_group = data[data[ssl_col] <= threshold].reset_index(drop=True)
    high_group["feat_group"] = "High"
    low_group["feat_group"] = "Low"
    return high_group, low_group, red_label, blue_label


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_comparison(
    high: pd.DataFrame, low: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """Mann-Whitney U + Cliff's delta per morphological feature.

    Effect size is ``2U / (n_high * n_low) - 1``. P-values are adjusted with
    Benjamini-Hochberg FDR; ``-log10`` p-values are computed on a clipped
    version of the adjusted p-values to avoid overflow.
    """
    comparison_df = pd.DataFrame(index=features)
    for col in features:
        high_values = high[col].dropna()
        low_values = low[col].dropna()

        comparison_df.loc[col, "High_median"] = high_values.median()
        comparison_df.loc[col, "Low_median"] = low_values.median()

        if len(high_values) < 2 or len(low_values) < 2:
            continue

        stat, p = mannwhitneyu(high_values, low_values, alternative="two-sided")
        delta = (2 * stat) / (len(high_values) * len(low_values)) - 1

        comparison_df.loc[col, "effect_size"] = delta
        comparison_df.loc[col, "p_value"] = p
        comparison_df.loc[col, "n_control"] = len(high_values)
        comparison_df.loc[col, "n_preleukemia"] = len(low_values)

    comparison_df["p_adj"] = multipletests(comparison_df["p_value"], method="fdr_bh")[1]
    comparison_df["p_adj_clipped"] = comparison_df["p_adj"].clip(lower=1e-300)
    comparison_df["neg_log10_padj"] = -np.log10(comparison_df["p_adj_clipped"])
    return comparison_df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_diverging(
    df: pd.DataFrame,
    feature_name: str,
    pos_color: str,
    neg_color: str,
    red_label: str,
    blue_label: str,
    output_path: Path,
) -> None:
    """Diverging Cliff's-delta plot for one SSL feature's morphology comparison."""
    df = df.sort_values("effect_size")
    y = np.arange(len(df))

    df_pos = df[df["effect_size"] > 0]
    df_neg = df[df["effect_size"] <= 0]

    fig = plt.figure(figsize=(10, 8))

    plt.scatter(
        df_pos["effect_size"],
        [df.index.get_loc(i) for i in df_pos.index],
        color=pos_color,
        s=200,
        alpha=0.9,
        label=red_label,
    )
    plt.scatter(
        df_neg["effect_size"],
        [df.index.get_loc(i) for i in df_neg.index],
        color=neg_color,
        s=200,
        alpha=0.9,
        label=blue_label,
    )
    plt.axvspan(-DELTA_THRESH, DELTA_THRESH, color="lightgray", alpha=0.3, zorder=0)
    plt.axvline(0, color="black", linewidth=1)
    plt.yticks(y, df.index)
    plt.xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE)
    plt.yticks(fontsize=FONT_SIZE)
    plt.legend()
    plt.title(feature_name, fontsize=FONT_SIZE)

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_continuous_boxplot(
    high: pd.DataFrame,
    low: pd.DataFrame,
    col: str,
    feature_name: str,
    effect_size: float,
    pos_color: str,
    neg_color: str,
    output_path: Path,
) -> None:
    """Boxplot of a continuous morphological feature, high vs. low."""
    df_plot = pd.DataFrame(
        {
            col: pd.concat([high[col], low[col]], ignore_index=True),
            "group": ["High"] * len(high) + ["Low"] * len(low),
        }
    )

    fig, ax = plt.subplots(figsize=(4, 5))
    sns.boxplot(
        data=df_plot,
        x="group",
        y=col,
        palette=[pos_color, neg_color],
        boxprops=dict(alpha=0.9),
        ax=ax,
        showfliers=False,
    )
    ax.set_xlabel(f"{feature_name}\nCliff's delta: {effect_size}", fontsize=FONT_SIZE)
    ax.set_ylabel(col, fontsize=FONT_SIZE)
    sns.despine(ax=ax)
    plt.yticks(fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_binary_proportion(
    high: pd.DataFrame,
    low: pd.DataFrame,
    col: str,
    feature_name: str,
    effect_size: float,
    pos_color: str,
    neg_color: str,
    output_path: Path,
) -> None:
    """Bar plot of the high/low proportions of a binary morphological feature."""
    proportions = pd.Series({"High": high[col].mean(), "Low": low[col].mean()})

    fig, ax = plt.subplots(figsize=(4, 5))
    proportions.plot(kind="bar", color=[pos_color, neg_color], alpha=0.8, ax=ax)
    ax.set_xticklabels(proportions.index, rotation=0)
    ax.set_xlabel(f"{feature_name}\nCliff's delta: {effect_size}", fontsize=FONT_SIZE)
    ax.set_ylabel(f"Proportion of {col}", fontsize=FONT_SIZE)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    sns.despine(ax=ax)
    plt.yticks(fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-feature pipeline
# ---------------------------------------------------------------------------

def explain_feature(feature_name: str, feat_color: str, output_dir: Path) -> None:
    """Run the full explainability pipeline for one SSL feature.

    The colour assigned in ``FEATURE_COLORS`` determines which direction of
    the diverging plot is rendered in red vs. blue, so the visual encoding
    stays consistent with the upstream SHAP analysis.
    """
    if feat_color == "red":
        pos_color, neg_color = "#d62728", "#1f77b4"
    else:
        pos_color, neg_color = "#1f77b4", "#d62728"

    print(feature_name)
    # SSL columns are named "X<id>_<celltype>_<stat>"; the raw embedding
    # column inside the parquet files is just the "X<id>" prefix.
    abbr = feature_name.split("_", 1)[0]

    data = load_cell_data(PARQUET_DIR, CELLTYPE, abbr)
    data = add_engineered_features(data)

    high, low, red_label, blue_label = split_high_low(data, abbr, feature_name)
    cell_stats = pd.concat([high, low])
    cell_stats["feat_group"] = pd.Categorical(
        cell_stats["feat_group"], categories=["Low", "High"], ordered=True
    )

    comparison_df = compute_comparison(high, low, MORPHOLOGY_FEATURES)

    plot_diverging(
        df=comparison_df,
        feature_name=feature_name,
        pos_color=pos_color,
        neg_color=neg_color,
        red_label=red_label,
        blue_label=blue_label,
        output_path=output_dir / f"{feature_name}.png",
    )

    boxplot_dir = output_dir / f"{feature_name}_boxplots"
    os.makedirs(boxplot_dir, exist_ok=True)

    df_sorted = comparison_df.sort_values("effect_size")
    for col in df_sorted[abs(df_sorted["effect_size"]) > DELTA_THRESH].index:
        effect_size = round(df_sorted.loc[col, "effect_size"], 2)
        output_path = boxplot_dir / f"{feature_name}_{col}.png"

        if len(high[col].unique()) > 2:
            print("continuous")
            plot_continuous_boxplot(
                high, low, col, feature_name, effect_size, pos_color, neg_color, output_path
            )
        else:
            print("binary")
            plot_binary_proportion(
                high, low, col, feature_name, effect_size, pos_color, neg_color, output_path
            )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Optional: reconcile FEATURE_COLORS against the latest top-25 SHAP list.
    top25 = pd.read_csv(TOP25_SHAP_CSV)["variable"].tolist()
    print(f"Top-25 SHAP features loaded: {len(top25)}")

    feature_list = [name for name in FEATURE_COLORS if CELLTYPE in name]
    print(f"Features matching cell type {CELLTYPE!r}: {feature_list}")

    for feature_name in feature_list:
        explain_feature(feature_name, FEATURE_COLORS[feature_name], OUTPUT_DIR)


if __name__ == "__main__":
    main()
