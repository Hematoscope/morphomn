"""
Cell-level SSL feature explainability analysis.
Compares morphological features between high- and low-feature-value sample
groups (split at the training-set median) using Mann-Whitney U tests,
Cliff's delta diverging plots, and continuous/binary distribution plots.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu
import seaborn as sns
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAMPLE_DATA_PATH = Path(
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost_cox/xgb_cox_celltype_all_data.parquet"
)
PARQUET_DIR = Path("../../../../../processed_data/Preleukemia_mgg/mgg_data/parquet_6_11/")
OUTPUT_DIR = Path("cell_level_SSL_explainability")

TARGET_CELLTYPE = "Eosinophils"
TARGET_CELLNAME = "EOSINOPHIL"

CELL_LABEL_MAP = {
    0: "Artefacts",
    1: "Band_neutrophils",
    2: "Basophils",
    3: "Blasts",
    4: "Eosinophils",
    5: "Erythroblasts",
    6: "Giant_platelets",
    7: "Lymphocytes",
    8: "Metamyelocytes",
    9: "Monocytes",
    10: "Myelocytes",
    11: "Plasma_cells",
    12: "Platelet_aggregations",
    13: "Segmented_neutrophils",
    14: "Background",  # RBCs + other detector hallucinations
}

CELL_FEATS = [
    "year",
    "album_id",
    "image_name",
    "class_label",
    "vacuolated",
    "neut_segm_hypo",
    "neut_segm_hyper",
    "neut_gran_hypo",
    "neut_gran_hyper",
    "entire_area",
    "nucleus_area",
    "cytoplasm_area",
    "entire_solidity",
    "nucleus_solidity",
]

MORPHOLOGY_FEATURES = [
    "vacuolated",
    "hypersegmented",
    "hyposegmented",
    "hypergranulated",
    "hypogranulated",
    "entire_area",
    "nucleus_area",
    "cytoplasm_area",
    "N:C ratio",
    "entire_solidity",
    "nucleus_solidity",
]

FEATURE_COLORS = {
    "X15_SEGMENTED_NEUTROPHIL_mean": "blue",
    "X29_SEGMENTED_NEUTROPHIL_mean": "blue",
    "X15_SEGMENTED_NEUTROPHIL_p95": "blue",
    "X326_LYMPHOCYTE_mean": "blue",
    "X71_SEGMENTED_NEUTROPHIL_p95": "blue",
    "X192_EOSINOPHIL_p95": "blue",
    "X42_LYMPHOCYTE_mean": "blue",
    "X87_MONOCYTE_p95": "blue",
    "X78_LYMPHOCYTE_mean": "red",
}

DELTA_THRESH = 0.1
FONT_SIZE = 15


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_train_sample_data(path: Path) -> pd.DataFrame:
    """Load sample-level dataset restricted to the training split."""
    df = pq.read_table(path).to_pandas()
    df["sample_id"] = df["album_id"] + "_" + df["year"]
    return df[df["split"] == "train"].copy()


def load_cell_data_for_feature(
    parquet_dir: Path,
    celltype: str,
    feature_abbr: str,
) -> pd.DataFrame:
    """Load cell-level parquet files filtered to a single cell type and SSL feature."""
    parquet_files = sorted(parquet_dir.glob("*.parquet"))
    dfs = []

    for i, file_path in enumerate(parquet_files):
        df = pq.read_table(file_path).to_pandas()
        df["class_label"] = df["class_label"].map(CELL_LABEL_MAP)

        df = df.rename(columns={"mgg_database": "year"})
        for token in ("Cella", "Thailand"):
            mask = df["year"].str.contains(token, na=False)
            df.loc[mask, "year"] = df.loc[mask, "year"].str.split("_").str[0]

        df = df[df["class_label"] == celltype].reset_index(drop=True)
        df = df[[feature_abbr] + CELL_FEATS].copy()
        df["sample_id"] = df["album_id"] + "_" + df["year"]

        print(f"[{i}] {file_path.name} -> {len(df)} {celltype}")
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)
    data["N:C ratio"] = data["nucleus_area"] / data["cytoplasm_area"]
    data = data.rename(
        columns={
            "neut_segm_hypo": "hyposegmented",
            "neut_segm_hyper": "hypersegmented",
            "neut_gran_hypo": "hypogranulated",
            "neut_gran_hyper": "hypergranulated",
        }
    )
    return data


# ---------------------------------------------------------------------------
# Analysis and plotting
# ---------------------------------------------------------------------------
def compute_cliffs_delta(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Run Mann-Whitney U tests and compute Cliff's delta for each feature."""
    comparison_df = pd.DataFrame(index=features)

    for col in features:
        high_values = high_df[col].dropna().astype(np.float64)
        low_values = low_df[col].dropna().astype(np.float64)

        comparison_df.loc[col, "High_median"] = high_values.median()
        comparison_df.loc[col, "Low_median"] = low_values.median()

        if len(high_values) < 2 or len(low_values) < 2:
            continue

        stat, p = mannwhitneyu(high_values, low_values, alternative="two-sided")
        delta = (2 * stat) / (len(high_values) * len(low_values)) - 1

        comparison_df.loc[col, "effect_size"] = delta
        comparison_df.loc[col, "p_value"] = p
        comparison_df.loc[col, "n_high"] = len(high_values)
        comparison_df.loc[col, "n_low"] = len(low_values)

    comparison_df["p_adj"] = multipletests(comparison_df["p_value"], method="fdr_bh")[1]
    comparison_df["p_adj_clipped"] = comparison_df["p_adj"].clip(lower=1e-300)
    comparison_df["neg_log10_padj"] = -np.log10(comparison_df["p_adj_clipped"])
    return comparison_df


def plot_diverging_cliffs_delta(
    comparison_df: pd.DataFrame,
    feature_name: str,
    pos_color: str,
    neg_color: str,
    output_path: Path,
    delta_thresh: float = DELTA_THRESH,
) -> None:
    """Save diverging Cliff's delta plot comparing High vs Low feature groups."""
    df = comparison_df.sort_values("effect_size")
    y_positions = np.arange(len(df))
    pos_mask = df["effect_size"] > 0
    neg_mask = ~pos_mask

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        df.loc[pos_mask, "effect_size"],
        y_positions[pos_mask],
        color=pos_color,
        s=200,
        alpha=0.9,
        label="Samples with high feature value > samples with low feature value",
    )
    ax.scatter(
        df.loc[neg_mask, "effect_size"],
        y_positions[neg_mask],
        color=neg_color,
        s=200,
        alpha=0.9,
        label="Samples with low feature value > samples with high feature value",
    )

    ax.axvspan(-delta_thresh, delta_thresh, color="lightgray", alpha=0.3, zorder=0)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(df.index, fontsize=FONT_SIZE)
    ax.set_xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    ax.tick_params(axis="x", labelsize=FONT_SIZE)
    ax.set_title(feature_name, fontsize=FONT_SIZE)
    ax.legend()
    sns.despine(ax=ax)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    feature_name: str,
    pos_color: str,
    neg_color: str,
    output_dir: Path,
    delta_thresh: float = DELTA_THRESH,
) -> None:
    """Save boxplots (continuous) or bar plots (binary) for features above |delta_thresh|."""
    output_dir.mkdir(parents=True, exist_ok=True)
    significant_cols = comparison_df[comparison_df["effect_size"].abs() > delta_thresh].index

    for col in significant_cols:
        effect_size = round(comparison_df.loc[col, "effect_size"], 2)
        fig, ax = plt.subplots(figsize=(4, 5))

        if high_df[col].nunique() > 2:
            df_plot = pd.DataFrame(
                {
                    col: pd.concat([high_df[col], low_df[col]], ignore_index=True),
                    "group": ["High"] * len(high_df) + ["Low"] * len(low_df),
                }
            )
            sns.boxplot(
                data=df_plot,
                x="group",
                y=col,
                hue="group",
                palette=[pos_color, neg_color],
                boxprops=dict(alpha=0.9),
                showfliers=False,
                legend=False,
                ax=ax,
            )
            ax.set_ylabel(col, fontsize=FONT_SIZE)
        else:
            proportions = pd.Series(
                {
                    "High": high_df[col].mean(),
                    "Low": low_df[col].mean(),
                }
            )
            proportions.plot(kind="bar", color=[pos_color, neg_color], alpha=0.8, ax=ax)
            ax.set_xticklabels(proportions.index, rotation=0)
            ax.set_ylabel(f"Proportion of {col}", fontsize=FONT_SIZE)
            ax.yaxis.set_major_formatter(PercentFormatter(1))

        ax.set_xlabel(f"{feature_name}\nCliff's delta: {effect_size}", fontsize=FONT_SIZE)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        sns.despine(ax=ax)

        fig.tight_layout()
        fig.savefig(output_dir / f"{feature_name}_{col}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_data = load_train_sample_data(SAMPLE_DATA_PATH)
    feature_list = [feat for feat in FEATURE_COLORS if TARGET_CELLNAME in feat]

    for feature in feature_list:
        print(f"\n=== {feature} ===")
        if FEATURE_COLORS[feature] == "red":
            pos_color, neg_color = "#d62728", "#1f77b4"
        else:
            pos_color, neg_color = "#1f77b4", "#d62728"

        abbr = feature.split("_", 1)[0]
        med = sample_data[feature].median()
        low_ids = sample_data.loc[sample_data[feature] <= med, "sample_id"].tolist()
        high_ids = sample_data.loc[sample_data[feature] > med, "sample_id"].tolist()

        data = load_cell_data_for_feature(PARQUET_DIR, TARGET_CELLTYPE, abbr)
        high_group = data[data["sample_id"].isin(high_ids)].reset_index(drop=True)
        low_group = data[data["sample_id"].isin(low_ids)].reset_index(drop=True)

        print(f"High group has {len(high_group) / 1000:.2f}k {TARGET_CELLTYPE}")
        print(f"Low group has {len(low_group) / 1000:.2f}k {TARGET_CELLTYPE}")

        comparison_df = compute_cliffs_delta(high_group, low_group, MORPHOLOGY_FEATURES)
        plot_diverging_cliffs_delta(
            comparison_df=comparison_df,
            feature_name=feature,
            pos_color=pos_color,
            neg_color=neg_color,
            output_path=OUTPUT_DIR / f"{feature}.png",
        )
        plot_feature_distributions(
            high_df=high_group,
            low_df=low_group,
            comparison_df=comparison_df,
            feature_name=feature,
            pos_color=pos_color,
            neg_color=neg_color,
            output_dir=OUTPUT_DIR / f"{feature}_boxplots",
        )


if __name__ == "__main__":
    main()
