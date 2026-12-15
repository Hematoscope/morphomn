"""
Cell-type proportion comparisons across disease groups.

This script produces two families of plots from sample-level cell-type
proportions and clinical metadata:

  1. Boxplots of each cell-type proportion across the four disease groups
     (control, preleukemia, MDS, AML), with Mann-Whitney pairwise
     comparisons annotated. To control for age and sex confounding, controls
     are matched to preleukemia samples via k-nearest-neighbour matching on
     scaled (age, gender) features before plotting.
  2. Line plots of each cell-type proportion against age group, comparing
     preleukemia ("Pre-MN") to control.

Input
-----
``../clinical_and_image_data_clean.csv`` containing one row per sample with
``group``, ``age``, ``gender``, and the cell-type proportion columns listed
in ``PROPORTION_FEATURES``.

Outputs
-------
PNG figures saved under ``cell_proportions_per_group/`` (boxplots) and
``cell_proportions_by_age_group/`` (line plots by age bin).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statannotations.Annotator import Annotator


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_CSV = "../clinical_and_image_data_clean.csv"
BOXPLOT_DIR = Path("cell_proportions_per_group")
AGE_LINEPLOT_DIR = Path("cell_proportions_by_age_group")

PROPORTION_FEATURES = [
    "Living_cells-Neutrophils_proportion",
    "Living_cells-Eosinophils_proportion",
    "Living_cells-Basophils_proportion",
    "Living_cells-Monocytes_proportion",
    "Living_cells-Lymphocytes_proportion",
]
PROPORTION_NAMES = ["Neutrophils", "Eosinophils", "Basophils", "Monocytes", "Lymphocytes"]

# Decimal precision used on the y-axis percentage labels for each feature.
# Rare cell types (basophils, monocytes) keep an extra decimal place because
# their proportions are small.
Y_TICK_DECIMALS = {
    "Neutrophils": 0,
    "Eosinophils": 0,
    "Basophils": 1,
    "Monocytes": 0,
    "Lymphocytes": 0,
}

PALETTE_GROUPS = {
    "aml": "#a6611a",
    "mds": "#dfc27d",
    "preleukemia": "#80cdc1",
    "control": "#018571",
}
PALETTE_PRE_VS_CONTROL = {
    "Pre-MN": "#80cdc1",
    "Control": "#018571",
}

# Matching parameters: each preleukemia case is matched to ``K_MATCHES``
# nearest controls on (age, gender), and the union of matched control
# indices is used for plotting.
K_MATCHES = 10

# Age binning for the line plots.
AGE_BIN_SIZE = 20

FONT_SIZE = 15


# ---------------------------------------------------------------------------
# Age/sex matched controls
# ---------------------------------------------------------------------------

def match_controls_to_preleukemia(df: pd.DataFrame, k: int = K_MATCHES) -> pd.DataFrame:
    """Return a DataFrame with all non-control rows plus age/sex-matched controls.

    Matching is performed by ``k``-nearest-neighbours on standardised
    (age, gender) features. Genders are encoded ``male=0`` / ``female=1``
    prior to scaling. The union of indices selected across all preleukemia
    cases (deduplicated) is taken to form the matched control set.
    """
    target = df[df["group"] == "preleukemia"].copy()
    control = df[df["group"] == "control"].copy()

    gender_map = {"male": 0, "female": 1}
    target["gender_num"] = target["gender"].map(gender_map)
    control["gender_num"] = control["gender"].map(gender_map)

    features = ["age", "gender_num"]
    scaler = StandardScaler()
    X_control = scaler.fit_transform(control[features])
    X_target = scaler.transform(target[features])

    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_control)
    _, indices = nn.kneighbors(X_target)
    matched_idx = pd.unique(indices.flatten())
    matched_control = control.iloc[matched_idx]

    print(f"preleukemia: {len(target)}")
    print(f"matched controls: {len(matched_control)}")
    print(f"ratio: {len(matched_control) / len(target):.2f}")

    plot_df = pd.concat([df[df["group"] != "control"], matched_control])
    return plot_df.drop(columns="gender_num", errors="ignore")


# ---------------------------------------------------------------------------
# Boxplot: all four groups
# ---------------------------------------------------------------------------

def plot_group_boxplot(
    cell_stats_match: pd.DataFrame,
    col: str,
    proportion_name: str,
    output_dir: Path,
    decimals: int = 0,
) -> None:
    """Boxplot of one cell-type proportion across control/Pre-MN/MDS/AML.

    Pairwise Mann-Whitney comparisons (control vs. preleukemia,
    preleukemia vs. MDS, preleukemia vs. AML) are annotated with star
    significance markers. Y-axis ticks are formatted as percentages with the
    decimal precision given by ``decimals``.
    """
    fig, ax = plt.subplots(figsize=(4, 5))
    sns.boxplot(
        data=cell_stats_match,
        showfliers=False,
        x="group",
        y=col,
        ax=ax,
        palette=PALETTE_GROUPS,
    )

    pairs = [
        ("control", "preleukemia"),
        ("preleukemia", "mds"),
        ("preleukemia", "aml"),
    ]
    annotator = Annotator(ax, pairs, data=cell_stats_match, x="group", y=col)
    annotator.configure(test="Mann-Whitney", text_format="star", loc="outside")
    annotator.apply_and_annotate()

    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ticks = ax.get_yticks()
    ax.set_yticklabels([f"{t * 100:.{decimals}f}%" for t in ticks])
    ax.set_xlabel(f"{proportion_name} (%)", fontsize=FONT_SIZE)
    ax.set_ylabel("Proportion", fontsize=FONT_SIZE)
    ax.set_xticklabels(["Control", "Pre-MN", "MDS", "AML"])
    plt.yticks(fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE, rotation=45)
    sns.despine(ax=ax)

    fig.savefig(output_dir / f"{proportion_name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Line plot by age group: Pre-MN vs. control
# ---------------------------------------------------------------------------

def plot_proportion_by_age(
    cell_stats: pd.DataFrame,
    feat: str,
    proportion_name: str,
    output_dir: Path,
    decimals: int = 0,
    bin_size: int = AGE_BIN_SIZE,
) -> None:
    """Line plot of one cell-type proportion vs. age group for Pre-MN vs. control.

    Subjects are binned into ``bin_size``-year age groups; the line shows
    the mean proportion per bin with a 95% confidence interval.
    """
    df = cell_stats[["group", "age", feat]].copy()
    df = df[df["group"].isin(["preleukemia", "control"])]
    df["group"] = df["group"].cat.remove_unused_categories()
    df["group"] = df["group"].cat.rename_categories(
        {"preleukemia": "Pre-MN", "control": "Control"}
    )

    bins = range(0, 101, bin_size)
    labels = [f"{i}-{i + bin_size}" for i in bins[:-1]]
    df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.lineplot(
        data=df,
        x="age_group",
        y=feat,
        hue="group",
        marker="o",
        palette=PALETTE_PRE_VS_CONTROL,
        ax=ax,
        linewidth=3,
        markersize=10,
        errorbar=("ci", 95),
    )

    ax.set_xlabel(f"{proportion_name} (%)", fontsize=FONT_SIZE)
    ax.set_ylabel("Proportion", fontsize=FONT_SIZE)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ticks = ax.get_yticks()
    ax.set_yticklabels([f"{t * 100:.{decimals}f}%" for t in ticks])
    plt.yticks(fontsize=FONT_SIZE)
    plt.xticks(fontsize=FONT_SIZE)
    sns.despine(ax=ax)

    fig.savefig(output_dir / f"{proportion_name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    BOXPLOT_DIR.mkdir(parents=True, exist_ok=True)
    AGE_LINEPLOT_DIR.mkdir(parents=True, exist_ok=True)

    cell_stats = pd.read_csv(INPUT_CSV)
    cell_stats["group"] = pd.Categorical(
        cell_stats["group"],
        categories=["control", "preleukemia", "mds", "aml"],
        ordered=True,
    )

    # 1) Age/sex-matched boxplots across all four groups.
    cell_stats_match = match_controls_to_preleukemia(cell_stats, k=K_MATCHES)
    for col, name in zip(PROPORTION_FEATURES, PROPORTION_NAMES):
        plot_group_boxplot(
            cell_stats_match=cell_stats_match,
            col=col,
            proportion_name=name,
            output_dir=BOXPLOT_DIR,
            decimals=Y_TICK_DECIMALS[name],
        )

    # 2) Pre-MN vs. control line plots, binned by age.
    for col, name in zip(PROPORTION_FEATURES, PROPORTION_NAMES):
        plot_proportion_by_age(
            cell_stats=cell_stats,
            feat=col,
            proportion_name=name,
            output_dir=AGE_LINEPLOT_DIR,
            decimals=Y_TICK_DECIMALS[name],
        )


if __name__ == "__main__":
    main()
