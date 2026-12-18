"""
Age- and sex-matched control selection and cell proportion comparison
across clinical groups (Control, Pre-MN, MDS / MDS/MPN, AML).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statannotations.Annotator import Annotator


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path("../clinical_and_image_data_clean.csv")
OUTPUT_DIR = Path("cell_proportions_per_group")

GROUP_ORDER = ["control", "preleukemia", "mds", "aml"]
GROUP_LABELS = ["Control", "Pre-MN", "MDS / MDS/MPN", "AML"]

PALETTE = {
    "aml": "#a6611a",
    "mds": "#dfc27d",
    "preleukemia": "#80cdc1",
    "control": "#018571",
}

PROPORTION_FEATURES = [
    "Living_cells.Neutrophils_proportion",
    "Living_cells.Eosinophils_proportion",
    "Living_cells.Basophils_proportion",
    "Living_cells.Monocytes_proportion",
    "Living_cells.Lymphocytes_proportion",
]

PROPORTION_NAMES = [
    "Neutrophils",
    "Eosinophils",
    "Basophils",
    "Monocytes",
    "Lymphocytes",
]

# Y-axis percentage decimal precision per cell type (matches notebook plots)
Y_DECIMALS = {
    "Neutrophils": 0,
    "Eosinophils": 0,
    "Basophils": 1,
    "Monocytes": 0,
    "Lymphocytes": 0,
}

STAT_PAIRS = [
    ("control", "preleukemia"),
    ("preleukemia", "mds"),
    ("preleukemia", "aml"),
]

N_NEIGHBORS = 10
FONT_SIZE = 15


# ---------------------------------------------------------------------------
# Data loading and matching
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Load clinical/image dataset and enforce ordered group categories."""
    df = pd.read_csv(path, low_memory=False)
    df["group"] = pd.Categorical(
        df["group"],
        categories=GROUP_ORDER,
        ordered=True,
    )
    return df


def match_controls_by_age_sex(df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """
    Match control samples to preleukemia samples using k-nearest neighbors
    on standardized age and encoded gender.
    """
    gender_map = {"male": 0, "female": 1}
    match_features = ["age", "gender_num"]

    target = df[df["group"] == "preleukemia"].copy()
    control = df[df["group"] == "control"].copy()

    target["gender_num"] = target["gender"].map(gender_map)
    control["gender_num"] = control["gender"].map(gender_map)

    scaler = StandardScaler()
    x_control = scaler.fit_transform(control[match_features])
    x_target = scaler.transform(target[match_features])

    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(x_control)
    _, indices = nn.kneighbors(x_target)

    matched_idx = pd.unique(indices.flatten())
    matched_control = control.iloc[matched_idx]

    print(f"Preleukemia: {len(target)}")
    print(f"Matched controls: {len(matched_control)}")
    print(f"Ratio: {len(matched_control) / len(target):.2f}")
    print(f"Preleukemia median age: {target['age'].median():.2f}")
    print(f"Matched control median age: {matched_control['age'].median():.2f}")

    plot_df = pd.concat([df[df["group"] != "control"], matched_control])
    return plot_df.drop(columns="gender_num", errors="ignore")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_cell_proportions(
    df_matched: pd.DataFrame,
    df_all: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Generate and save annotated boxplots for each cell proportion."""
    output_dir.mkdir(parents=True, exist_ok=True)

    preleukemia_all = df_all[df_all["group"] == "preleukemia"]
    control_all = df_all[df_all["group"] == "control"]

    for col, name in zip(PROPORTION_FEATURES, PROPORTION_NAMES):
        print(f"\n--- {name} ---")
        print(f"Preleukemia median (all) = {preleukemia_all[col].median():.4f}")
        print(f"Control median (all) = {control_all[col].median():.4f}")

        fig, ax = plt.subplots(figsize=(4, 5))

        sns.boxplot(
            data=df_matched,
            x="group",
            y=col,
            hue="group",
            palette=PALETTE,
            showfliers=False,
            legend=False,
            ax=ax,
        )

        annotator = Annotator(
            ax,
            STAT_PAIRS,
            data=df_matched,
            x="group",
            y=col,
        )
        annotator.configure(
            test="Mann-Whitney",
            text_format="star",
            loc="outside",
        )
        annotator.apply_and_annotate()

        decimals = Y_DECIMALS.get(name, 0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=decimals))
        ax.set_xlabel(f"{name} (%)", fontsize=FONT_SIZE)
        ax.set_ylabel("Proportion", fontsize=FONT_SIZE)
        ax.tick_params(axis="y", labelsize=FONT_SIZE)
        ax.set_xticks(range(len(GROUP_LABELS)))
        ax.set_xticklabels(GROUP_LABELS, fontsize=FONT_SIZE, rotation=45)
        sns.despine(ax=ax)

        fig.savefig(
            output_dir / f"{name}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    cell_stats = load_data(DATA_PATH)
    cell_stats_matched = match_controls_by_age_sex(cell_stats, k=N_NEIGHBORS)
    plot_cell_proportions(cell_stats_matched, cell_stats, OUTPUT_DIR)


if __name__ == "__main__":
    main()
