"""
Cell-level morphological comparison: predicted preleukemia vs. predicted control.

This script performs a cell-type-stratified comparison of morphological features
between samples that an XGBoost classifier predicted as preleukemia and those
predicted as control. For each (cell type, feature) pair, a two-sided
Mann-Whitney U test is computed and converted to Cliff's delta as a
non-parametric effect size. P-values are adjusted across features within a
cell type using Benjamini-Hochberg FDR.

The script produces:
  * Per-cell-type volcano plots (Cliff's delta vs. -log10 adjusted p-value).
  * A combined volcano plot pooling all (cell type, feature) comparisons.
  * A diverging dot plot of significant features ranked by effect size.
  * A diverging dot plot comparing predicted-label effect sizes against the
    corresponding observed-label effect sizes loaded from a reference CSV.

Inputs
------
- XGBoost test-set predictions CSV with columns ``split``, ``pred``, ``year``,
  ``album_id``.
- Per-sample parquet files containing cell-level features.
- A reference CSV of effect sizes computed on observed (true) labels, used
  only for the final overlay plot.

Outputs
-------
PNG figures saved under ``cell_level_pred_preleukemia_vs_pred_control/``.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from adjustText import adjust_text
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PREDICTIONS_CSV = (
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost/xgb_celltype_all_predictions.csv"
)
PARQUET_DIR = Path("../../../../../processed_data/Preleukemia_mgg/mgg_data/parquet/")
OBSERVED_COMPARISON_CSV = "cell_level_preleukemia_vs_control/comparison_df.csv"
OUTPUT_DIR = Path("cell_level_pred_preleukemia_vs_pred_control")

# Cell types retained for analysis.
CELLTYPES = [
    "MONOCYTE",
    "BASOPHIL",
    "EOSINOPHIL",
    "SEGMENTED_NEUTROPHIL",
    "LYMPHOCYTE",
    "GIANT_PLATELET",
]

# Columns read from each parquet file.
CELL_STATS_COLS = [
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

# Features tested in the volcano plots. For lymphocytes and giant platelets,
# only the morphological subsets defined below are used because the
# segmentation/granulation categories do not apply.
FEATURES_DEFAULT = [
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
FEATURES_LYMPHOCYTE = [
    "vacuoli",
    "cell_area",
    "nuc_area",
    "cyt_area",
    "N:C ratio",
    "cell_solidity",
    "nuc_solidity",
]
FEATURES_GIANT_PLATELET = ["vacuoli", "cell_area", "cell_solidity"]

# Pretty display names for cell types in plot indices.
CELLTYPE_DISPLAY = {
    "SEGMENTED_NEUTROPHIL": "Neutrophil",
    "BASOPHIL": "Basophil",
    "EOSINOPHIL": "Eosinophil",
    "MONOCYTE": "Monocyte",
    "LYMPHOCYTE": "Lymphocyte",
    "GIANT_PLATELET": "Giant platelet",
}

# Statistical thresholds.
ALPHA = 0.05
DELTA_THRESH = 0.1  # Cliff's delta threshold for "non-negligible" effect.

# Plot styling.
FONT_SIZE = 15


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_predicted_sample_ids(predictions_csv: str) -> tuple[list[str], list[str]]:
    """Return ``(pred_preleukemia_ids, pred_control_ids)`` from the test split.

    Sample IDs are formed as ``"{year}_{album_id}"`` to match the convention
    used in the parquet files.
    """
    predictions = pd.read_csv(predictions_csv)
    predictions = predictions[predictions["split"] == "test"].copy()
    predictions["sample_id"] = predictions["year"] + "_" + predictions["album_id"]

    pred_preleukemia_ids = predictions.loc[predictions["pred"] == 1, "sample_id"].tolist()
    pred_control_ids = predictions.loc[predictions["pred"] == 0, "sample_id"].tolist()
    return pred_preleukemia_ids, pred_control_ids


def load_cell_features(
    parquet_dir: Path,
    pred_preleukemia_ids: Iterable[str],
    pred_control_ids: Iterable[str],
) -> pd.DataFrame:
    """Load cell-level features from parquet files and label by predicted class.

    Each parquet file is filtered to the cell types of interest, restricted to
    the requested feature columns, and split into predicted-preleukemia and
    predicted-control subsets by sample ID. The two subsets are concatenated
    into a single DataFrame with a ``pred_label`` column.

    A small data-cleaning step normalises ``year`` values that erroneously
    contain an underscore-suffixed token (e.g. ``"2020_Cella..."``) by
    keeping only the first underscore-separated segment.
    """
    pred_preleukemia_ids = set(pred_preleukemia_ids)
    pred_control_ids = set(pred_control_ids)

    preleu_chunks: list[pd.DataFrame] = []
    ctrl_chunks: list[pd.DataFrame] = []

    for i, fpath in enumerate(glob.glob(str(parquet_dir / "*.parquet"))):
        table = pq.read_table(fpath)
        df = table.to_pandas()

        # Normalise malformed year values.
        mask = df["year"].str.contains("Cella", na=False)
        df.loc[mask, "year"] = df.loc[mask, "year"].str.split("_").str[0]

        df = df[df["celltype"].isin(CELLTYPES)].reset_index(drop=True)
        df = df[CELL_STATS_COLS]
        df["sample_id"] = df["year"] + "_" + df["album_id"]

        preleu_df = df[df["sample_id"].isin(pred_preleukemia_ids)]
        ctrl_df = df[df["sample_id"].isin(pred_control_ids)]
        print(f"[{i}] preleukemia cells: {len(preleu_df)} | control cells: {len(ctrl_df)}")

        preleu_chunks.append(preleu_df)
        ctrl_chunks.append(ctrl_df)
        del table, df, preleu_df, ctrl_df

    preleu_data = pd.concat(preleu_chunks, ignore_index=True)
    ctrl_data = pd.concat(ctrl_chunks, ignore_index=True)
    preleu_data["pred_label"] = "pred preleukemia"
    ctrl_data["pred_label"] = "pred control"

    return pd.concat([preleu_data, ctrl_data], ignore_index=True)


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode segmentation/granulation and add the N:C ratio.

    The granulation categories ``Hypersegmented``/``Hyposegmented`` come
    mislabeled from upstream and are renamed to ``Hypergranulated`` and
    ``Hypogranulated`` respectively. The redundant ``Normal`` dummy column is
    dropped together with the original categorical columns.
    """
    segmentation_feats = pd.get_dummies(data["segmentation"]).astype(int)
    data = pd.concat([data, segmentation_feats], axis=1)

    granulation_feats = pd.get_dummies(data["granulation"]).astype(int)
    granulation_feats = granulation_feats.rename(
        columns={
            "Hypersegmented": "Hypergranulated",
            "Hyposegmented": "Hypogranulated",
        }
    )
    data = pd.concat([data, granulation_feats], axis=1)

    data["N:C ratio"] = data["nuc_area"] / data["cyt_area"]
    data = data.drop(columns=["segmentation", "granulation", "Normal"])

    data["pred_label"] = pd.Categorical(
        data["pred_label"],
        categories=["pred control", "pred preleukemia"],
        ordered=True,
    )
    return data


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_comparison(
    cell_type: str,
    features: list[str],
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Mann-Whitney U + Cliff's delta per feature for one cell type.

    Cliff's delta is derived from the U statistic as
    ``delta = 2U / (n1 * n2) - 1``. The returned value is negated so that
    positive values correspond to "higher in predicted preleukemia",
    matching the volcano-plot convention used downstream.

    P-values are adjusted across features using Benjamini-Hochberg FDR and
    clipped at ``1e-300`` before the ``-log10`` transform to avoid overflow
    when displayed.
    """
    celltype_df = data[data["celltype"] == cell_type]
    comparison_df = pd.DataFrame(index=features)

    for col in features:
        ctr = celltype_df.loc[celltype_df["pred_label"] == "pred control", col].dropna()
        pre = celltype_df.loc[celltype_df["pred_label"] == "pred preleukemia", col].dropna()

        comparison_df.loc[col, "Control_median"] = ctr.median()
        comparison_df.loc[col, "Preleukemia_median"] = pre.median()

        if len(ctr) < 2 or len(pre) < 2:
            continue

        stat, p = mannwhitneyu(ctr, pre, alternative="two-sided")
        delta = (2 * stat) / (len(ctr) * len(pre)) - 1

        comparison_df.loc[col, "effect_size"] = -delta
        comparison_df.loc[col, "p_value"] = p
        comparison_df.loc[col, "n_control"] = len(ctr)
        comparison_df.loc[col, "n_preleukemia"] = len(pre)

    comparison_df["p_adj"] = multipletests(comparison_df["p_value"], method="fdr_bh")[1]
    comparison_df["p_adj_clipped"] = comparison_df["p_adj"].clip(lower=1e-300)
    comparison_df["neg_log10_padj"] = -np.log10(comparison_df["p_adj_clipped"])
    return comparison_df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_volcano(
    comparison_df: pd.DataFrame,
    title: str,
    output_path: Path,
    figsize: tuple[float, float] = (8, 8),
) -> None:
    """Save a volcano plot for one comparison DataFrame.

    Points are coloured red when ``effect_size > delta_thresh`` and the
    adjusted p-value is below ``alpha`` (higher in predicted preleukemia),
    blue when the effect is in the opposite direction, and light gray
    otherwise. Significant points are labelled with non-overlapping text via
    ``adjustText``.
    """
    sig = (comparison_df["p_adj"] < ALPHA) & (
        np.abs(comparison_df["effect_size"]) > DELTA_THRESH
    )

    fig = plt.figure(figsize=figsize)

    plt.scatter(
        comparison_df.loc[~sig, "effect_size"],
        comparison_df.loc[~sig, "neg_log10_padj"],
        color="lightgray",
        s=30,
        alpha=0.6,
    )
    plt.scatter(
        comparison_df.loc[sig & (comparison_df["effect_size"] > 0), "effect_size"],
        comparison_df.loc[sig & (comparison_df["effect_size"] > 0), "neg_log10_padj"],
        color="red",
        s=100,
        alpha=0.8,
        label="Higher in preleukemia",
    )
    plt.scatter(
        comparison_df.loc[sig & (comparison_df["effect_size"] < 0), "effect_size"],
        comparison_df.loc[sig & (comparison_df["effect_size"] < 0), "neg_log10_padj"],
        color="blue",
        s=100,
        alpha=0.8,
        label="Higher in control",
    )

    plt.axhline(-np.log10(ALPHA), linestyle="--", color="black", alpha=0.5)
    plt.axvline(DELTA_THRESH, linestyle="--", color="black", alpha=0.5)
    plt.axvline(-DELTA_THRESH, linestyle="--", color="black", alpha=0.5)

    texts = [
        plt.text(row["effect_size"], row["neg_log10_padj"], idx, fontsize=FONT_SIZE)
        for idx, row in comparison_df[sig].iterrows()
    ]
    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    plt.xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    plt.ylabel("-log10(adjP)", fontsize=FONT_SIZE)
    plt.yticks(fontsize=FONT_SIZE)
    plt.title(title, fontsize=FONT_SIZE)
    plt.legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_combined_volcano(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Volcano plot pooling all (cell type, feature) comparisons.

    A small random vertical jitter is applied to label positions so that
    densely overlapping significant features remain readable.
    """
    sig = (comparison_df["p_adj"] < ALPHA) & (
        np.abs(comparison_df["effect_size"]) > DELTA_THRESH
    )

    fig = plt.figure(figsize=(10, 10))

    plt.scatter(
        comparison_df.loc[~sig, "effect_size"],
        comparison_df.loc[~sig, "neg_log10_padj"],
        color="lightgray",
        s=30,
        alpha=0.6,
    )
    plt.scatter(
        comparison_df.loc[sig & (comparison_df["effect_size"] > 0), "effect_size"],
        comparison_df.loc[sig & (comparison_df["effect_size"] > 0), "neg_log10_padj"],
        color="red",
        s=100,
        alpha=0.8,
        label="Higher in preleukemia",
    )
    plt.scatter(
        comparison_df.loc[sig & (comparison_df["effect_size"] < 0), "effect_size"],
        comparison_df.loc[sig & (comparison_df["effect_size"] < 0), "neg_log10_padj"],
        color="blue",
        s=100,
        alpha=0.8,
        label="Higher in control",
    )

    plt.axhline(-np.log10(ALPHA), linestyle="--", color="black", alpha=0.5)
    plt.axvline(DELTA_THRESH, linestyle="--", color="black", alpha=0.5)
    plt.axvline(-DELTA_THRESH, linestyle="--", color="black", alpha=0.5)

    texts = [
        plt.text(
            row["effect_size"],
            row["neg_log10_padj"] + np.random.uniform(0.05, 0.2),
            idx,
            fontsize=FONT_SIZE,
        )
        for idx, row in comparison_df[sig].iterrows()
    ]
    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    plt.xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    plt.ylabel("-log10(adjP)", fontsize=FONT_SIZE)
    plt.yticks(fontsize=FONT_SIZE)
    plt.ylim((-20, 350))
    plt.legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diverging(
    df: pd.DataFrame,
    output_path: Path,
    include_nonsignificant: bool = False,
    figsize: tuple[float, float] = (8, 8),
) -> None:
    """Diverging dot plot of Cliff's delta ranked by effect size.

    When ``include_nonsignificant`` is ``False``, features with absolute
    effect size at or below ``DELTA_THRESH`` are dropped before sorting.
    Otherwise they are kept and rendered as small gray dots in the shaded
    region around zero.
    """
    if not include_nonsignificant:
        df = df[np.abs(df["effect_size"]) > DELTA_THRESH].copy()

    df = df.sort_values("effect_size")
    y = np.arange(len(df))

    df_pos = df[df["effect_size"] > DELTA_THRESH]
    df_neg = df[df["effect_size"] <= -DELTA_THRESH]
    df_ns = df[(df["effect_size"] <= DELTA_THRESH) & (df["effect_size"] >= -DELTA_THRESH)]

    fig = plt.figure(figsize=figsize)

    plt.scatter(
        df_pos["effect_size"],
        [df.index.get_loc(i) for i in df_pos.index],
        color="red",
        s=200,
        alpha=0.7,
        label="Pred preleukemia > pred ctrl",
    )
    plt.scatter(
        df_neg["effect_size"],
        [df.index.get_loc(i) for i in df_neg.index],
        color="blue",
        s=200,
        alpha=0.7,
        label="Pred ctrl > pred preleukemia",
    )
    if include_nonsignificant and len(df_ns) > 0:
        plt.scatter(
            df_ns["effect_size"],
            [df.index.get_loc(i) for i in df_ns.index],
            color="gray",
            s=20,
            alpha=0.6,
            label="Non-significant",
        )

    plt.axvspan(-DELTA_THRESH, DELTA_THRESH, color="lightgray", alpha=0.3, zorder=0)
    plt.axvline(0, color="black", linewidth=1)
    plt.yticks(y, df.index)
    plt.xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE)
    plt.yticks(fontsize=FONT_SIZE)
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diverging_with_observed(
    df: pd.DataFrame,
    df_observed: pd.DataFrame,
    output_path: Path,
    ycolors: list[str] | None = None,
    figsize: tuple[float, float] = (8, 18),
) -> None:
    """Diverging plot comparing predicted-label and observed-label effects.

    Predicted-label effect sizes are shown as circles and observed-label
    effect sizes (re-indexed to align with the predicted-label ordering) are
    overlaid as diamonds. When ``ycolors`` is provided, individual y-tick
    label colours are set to highlight features of interest.
    """
    df = df.sort_values("effect_size")
    df_observed = df_observed.reindex(df.index)

    df_pos = df[df["effect_size"] > DELTA_THRESH]
    df_neg = df[df["effect_size"] <= -DELTA_THRESH]
    df_ns = df[(df["effect_size"] <= DELTA_THRESH) & (df["effect_size"] >= -DELTA_THRESH)]

    df2_pos = df_observed[df_observed["effect_size"] > DELTA_THRESH]
    df2_neg = df_observed[df_observed["effect_size"] <= -DELTA_THRESH]
    df2_ns = df_observed[
        (df_observed["effect_size"] <= DELTA_THRESH)
        & (df_observed["effect_size"] >= -DELTA_THRESH)
    ]

    fig = plt.figure(figsize=figsize)

    # Predicted-label points (circles).
    plt.scatter(
        df_pos["effect_size"],
        [df.index.get_loc(i) for i in df_pos.index],
        color="red",
        s=100,
        alpha=0.7,
        label="Pred Pre-MN > Pred Control",
    )
    plt.scatter(
        df_neg["effect_size"],
        [df.index.get_loc(i) for i in df_neg.index],
        color="blue",
        s=100,
        alpha=0.7,
        label="Pred Control > Pred Pre-MN",
    )
    plt.scatter(
        df_ns["effect_size"],
        [df.index.get_loc(i) for i in df_ns.index],
        color="gray",
        s=20,
        alpha=0.6,
        label="Non-significant",
    )

    # Observed-label points (diamonds).
    plt.scatter(
        df_observed.loc[df2_pos.index, "effect_size"],
        [df.index.get_loc(i) for i in df2_pos.index],
        color="red",
        marker="D",
        s=100,
        alpha=0.5,
        label="Pre-MN > Control",
    )
    plt.scatter(
        df_observed.loc[df2_neg.index, "effect_size"],
        [df.index.get_loc(i) for i in df2_neg.index],
        color="blue",
        marker="D",
        s=100,
        alpha=0.5,
        label="Control > Pre-MN",
    )
    plt.scatter(
        df_observed.loc[df2_ns.index, "effect_size"],
        [df.index.get_loc(i) for i in df2_ns.index],
        color="gray",
        marker="D",
        s=20,
        alpha=0.5,
        label="Non-significant",
    )

    plt.axvspan(-DELTA_THRESH, DELTA_THRESH, color="lightgray", alpha=0.3, zorder=0)
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE)
    plt.legend()

    ax = plt.gca()
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index)
    if ycolors is not None:
        for tick, color in zip(ax.get_yticklabels(), reversed(ycolors)):
            tick.set_color(color)
    else:
        plt.yticks(fontsize=12)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_highlight_colors(n: int) -> list[str]:
    """Return per-feature label colours used to emphasise features of interest.

    Positions hard-coded here mirror the manual highlighting used in the
    original analysis; black labels mark features singled out for emphasis
    on top of the default gray.
    """
    ycolors = ["gray"] * n
    ycolors[:7] = ["k"] * 7
    ycolors[8] = "k"
    ycolors[26] = "k"
    ycolors[28] = "k"
    ycolors[-5:] = ["k"] * 5
    ycolors[-7] = "k"
    ycolors[-8] = "k"
    return ycolors


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pred_preleukemia_ids, pred_control_ids = load_predicted_sample_ids(PREDICTIONS_CSV)
    print(f"Predicted preleukemia samples: {len(pred_preleukemia_ids)}")
    print(f"Predicted control samples:    {len(pred_control_ids)}")

    data = load_cell_features(PARQUET_DIR, pred_preleukemia_ids, pred_control_ids)
    data = add_engineered_features(data)

    # Per-cell-type comparisons.
    cell_type_specs: list[tuple[str, list[str]]] = [
        ("SEGMENTED_NEUTROPHIL", FEATURES_DEFAULT),
        ("EOSINOPHIL", FEATURES_DEFAULT),
        ("BASOPHIL", FEATURES_DEFAULT),
        ("MONOCYTE", FEATURES_DEFAULT),
        ("LYMPHOCYTE", FEATURES_LYMPHOCYTE),
        ("GIANT_PLATELET", FEATURES_GIANT_PLATELET),
    ]

    per_celltype_results: dict[str, pd.DataFrame] = {}
    for cell_type, feats in cell_type_specs:
        display_name = CELLTYPE_DISPLAY[cell_type]
        comparison_df = compute_comparison(cell_type, feats, data)
        plot_volcano(
            comparison_df,
            title=cell_type,
            output_path=OUTPUT_DIR / f"{display_name}s_volcano.png",
        )
        # Prefix feature names with the cell type for the pooled plots.
        comparison_df.index = [
            f"{display_name} {name.replace('_', ' ')}" for name in comparison_df.index
        ]
        per_celltype_results[cell_type] = comparison_df

    comparison_df = pd.concat(per_celltype_results.values())

    # Pooled volcano plot.
    plot_combined_volcano(comparison_df, OUTPUT_DIR / "volcano_plot.png")

    # Diverging plot restricted to features with non-negligible effect.
    plot_diverging(
        comparison_df.copy(),
        output_path=OUTPUT_DIR / "diverging_plot_cliffs_delta.png",
        include_nonsignificant=False,
        figsize=(8, 8),
    )

    # Diverging plot including all features.
    plot_diverging(
        comparison_df.copy(),
        output_path=OUTPUT_DIR / "diverging_plot_cliffs_delta_all.png",
        include_nonsignificant=True,
        figsize=(8, 16),
    )

    # Overlay against observed-label effect sizes.
    df_observed = pd.read_csv(OBSERVED_COMPARISON_CSV)
    df_observed = df_observed.set_index(df_observed.iloc[:, 0])

    df_sorted = comparison_df.sort_values("effect_size")
    plot_diverging_with_observed(
        df_sorted.copy(),
        df_observed,
        output_path=OUTPUT_DIR / "diverging_plot_cliffs_delta_with_observed.png",
        ycolors=None,
        figsize=(8, 16),
    )

    ycolors = build_highlight_colors(len(df_sorted))
    plot_diverging_with_observed(
        df_sorted.copy(),
        df_observed,
        output_path=OUTPUT_DIR / "diverging_plot_cliffs_delta_with_observed_final.png",
        ycolors=ycolors,
        figsize=(8, 18),
    )


if __name__ == "__main__":
    main()
