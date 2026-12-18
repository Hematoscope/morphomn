"""
Cell-level morphological comparison between predicted preleukemia (Pre-MN)
and predicted control samples, including volcano plots and diverging
Cliff's delta plots (standalone and overlaid with observed values).
"""

from pathlib import Path

from adjustText import adjust_text
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PREDICTIONS_PATH = Path(
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost_cox/xgb_cox_celltype_predictions.csv"
)
PARQUET_DIR = Path("../../../../../processed_data/Preleukemia_mgg/mgg_data/parquet_6_11/")
OBSERVED_COMPARISON_PATH = Path("cell_level_preleukemia_vs_control/comparison_df.csv")
OUTPUT_DIR = Path("cell_level_pred_preleukemia_vs_pred_control")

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

CELL_STATS_COLS = [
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

GRANULOCYTE_MONO_FEATURES = [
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

LYMPHOCYTE_FEATURES = [
    "vacuolated",
    "entire_area",
    "nucleus_area",
    "cytoplasm_area",
    "N:C ratio",
    "entire_solidity",
    "nucleus_solidity",
]

GIANT_PLATELET_FEATURES = [
    "vacuolated",
    "entire_area",
    "entire_solidity",
]

# (class_label, display_filename, label_prefix, feature_list)
CELLTYPE_CONFIGS = [
    ("Segmented_neutrophils", "Neutrophils", "Neutrophil", GRANULOCYTE_MONO_FEATURES),
    ("Eosinophils", "Eosinophils", "Eosinophil", GRANULOCYTE_MONO_FEATURES),
    ("Basophils", "Basophils", "Basophil", GRANULOCYTE_MONO_FEATURES),
    ("Monocytes", "Monocytes", "Monocyte", GRANULOCYTE_MONO_FEATURES),
    ("Lymphocytes", "Lymphocytes", "Lymphocyte", LYMPHOCYTE_FEATURES),
    ("Giant_platelets", "Giant platelets", "Giant platelet", GIANT_PLATELET_FEATURES),
]

ALPHA = 0.05
DELTA_THRESH = 0.1
FONT_SIZE = 15
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_test_predictions(path: Path) -> tuple[list[str], list[str]]:
    """Load test-split predictions and return predicted preleukemia/control IDs."""
    predictions = pd.read_csv(path)
    predictions["sample_id"] = predictions["year"] + "_" + predictions["album_id"]
    predictions = predictions[predictions["split"] == "test"]

    pred_preleukemia_ids = predictions.loc[predictions["pred_all"] == 1, "sample_id"].tolist()
    pred_control_ids = predictions.loc[predictions["pred_all"] == 0, "sample_id"].tolist()
    return pred_preleukemia_ids, pred_control_ids


def load_cell_data(
    parquet_dir: Path,
    pred_preleukemia_ids: list[str],
    pred_control_ids: list[str],
) -> pd.DataFrame:
    """Read cell-level parquet files and filter to target cell types and test samples."""
    celltypes = [cfg[0] for cfg in CELLTYPE_CONFIGS]
    parquet_files = sorted(parquet_dir.glob("*.parquet"))

    preleu_dfs = []
    ctrl_dfs = []

    for i, file_path in enumerate(parquet_files):
        df = pq.read_table(file_path).to_pandas()
        df["class_label"] = df["class_label"].map(CELL_LABEL_MAP)

        df = df.rename(columns={"mgg_database": "year"})
        for token in ("Cella", "Thailand"):
            mask = df["year"].str.contains(token, na=False)
            df.loc[mask, "year"] = df.loc[mask, "year"].str.split("_").str[0]

        df = df[df["class_label"].isin(celltypes)].reset_index(drop=True)
        df = df[CELL_STATS_COLS].copy()
        df["sample_id"] = df["year"] + "_" + df["album_id"]

        preleu_df = df[df["sample_id"].isin(pred_preleukemia_ids)]
        ctrl_df = df[df["sample_id"].isin(pred_control_ids)]
        print(f"[{i}] {file_path.name} -> Preleu: {len(preleu_df)}, Ctrl: {len(ctrl_df)}")

        preleu_dfs.append(preleu_df)
        ctrl_dfs.append(ctrl_df)

    preleu_data = pd.concat(preleu_dfs, ignore_index=True)
    ctrl_data = pd.concat(ctrl_dfs, ignore_index=True)

    print(
        f"Matched preleukemia samples: {preleu_data['sample_id'].nunique()} / {len(pred_preleukemia_ids)}"
    )
    print(
        f"Matched control samples: {ctrl_data['sample_id'].nunique()} / {len(pred_control_ids)}"
    )

    preleu_data["pred_label"] = "pred preleukemia"
    ctrl_data["pred_label"] = "pred control"

    data = pd.concat([preleu_data, ctrl_data], ignore_index=True)
    data = data.rename(
        columns={
            "neut_segm_hypo": "hyposegmented",
            "neut_segm_hyper": "hypersegmented",
            "neut_gran_hypo": "hypogranulated",
            "neut_gran_hyper": "hypergranulated",
        }
    )
    data["N:C ratio"] = data["nucleus_area"] / data["cytoplasm_area"]
    data["pred_label"] = pd.Categorical(
        data["pred_label"],
        categories=["pred control", "pred preleukemia"],
        ordered=True,
    )
    return data


# ---------------------------------------------------------------------------
# Statistical analysis and plotting
# ---------------------------------------------------------------------------
def compute_and_plot_volcano(
    cell_type: str,
    cell_name: str,
    features: list[str],
    cell_stats: pd.DataFrame,
    output_dir: Path,
    alpha: float = ALPHA,
    delta_thresh: float = DELTA_THRESH,
) -> pd.DataFrame:
    """Compute Mann-Whitney U + Cliff's delta for a cell type and save a volcano plot."""
    celltype_df = cell_stats[cell_stats["class_label"] == cell_type]
    comparison_df = pd.DataFrame(index=features)
    print(f"
=== {cell_type} (n={len(celltype_df)}) ===")

    for col in features:
        ctr = celltype_df.loc[celltype_df["pred_label"] == "pred control", col].dropna().astype(np.float64)
        pre = celltype_df.loc[celltype_df["pred_label"] == "pred preleukemia", col].dropna().astype(np.float64)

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

    sig = (comparison_df["p_adj"] < alpha) & (np.abs(comparison_df["effect_size"]) > delta_thresh)

    fig, ax = plt.subplots(figsize=(8, 8))
    _scatter_volcano(ax, comparison_df, sig, alpha, delta_thresh, title=cell_type)
    fig.tight_layout()
    fig.savefig(output_dir / f"{cell_name}_volcano.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return comparison_df


def _scatter_volcano(
    ax: plt.Axes,
    df: pd.DataFrame,
    sig: pd.Series,
    alpha: float,
    delta_thresh: float,
    title: str | None = None,
    ylim: tuple[float, float] | None = None,
    jitter_texts: bool = False,
) -> None:
    """Shared volcano scatter plotting helper."""
    ax.scatter(
        df.loc[~sig, "effect_size"],
        df.loc[~sig, "neg_log10_padj"],
        color="lightgray",
        s=30,
        alpha=0.6,
    )
    ax.scatter(
        df.loc[sig & (df["effect_size"] > 0), "effect_size"],
        df.loc[sig & (df["effect_size"] > 0), "neg_log10_padj"],
        color="red",
        s=100,
        alpha=0.8,
        label="Higher in preleukemia",
    )
    ax.scatter(
        df.loc[sig & (df["effect_size"] < 0), "effect_size"],
        df.loc[sig & (df["effect_size"] < 0), "neg_log10_padj"],
        color="blue",
        s=100,
        alpha=0.8,
        label="Higher in control",
    )

    ax.axhline(-np.log10(alpha), linestyle="--", color="black", alpha=0.5)
    ax.axvline(delta_thresh, linestyle="--", color="black", alpha=0.5)
    ax.axvline(-delta_thresh, linestyle="--", color="black", alpha=0.5)

    rng = np.random.default_rng(RANDOM_SEED)
    texts = []
    for idx, row in df[sig].iterrows():
        y_offset = rng.uniform(0.05, 0.2) if jitter_texts else 0.0
        texts.append(
            ax.text(
                row["effect_size"],
                row["neg_log10_padj"] + y_offset,
                idx,
                fontsize=FONT_SIZE,
            )
        )

    if texts:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    ax.set_xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    ax.set_ylabel("-log10(adjP)", fontsize=FONT_SIZE)
    ax.tick_params(axis="both", labelsize=FONT_SIZE)
    if ylim is not None:
        ax.set_ylim(ylim)
    if title:
        ax.set_title(title, fontsize=FONT_SIZE)
    ax.legend(loc="lower left")


def plot_combined_volcano(
    comparison_df: pd.DataFrame,
    output_dir: Path,
    alpha: float = ALPHA,
    delta_thresh: float = DELTA_THRESH,
) -> None:
    """Save combined volcano plot across all cell types."""
    sig = (comparison_df["p_adj"] < alpha) & (np.abs(comparison_df["effect_size"]) > delta_thresh)
    fig, ax = plt.subplots(figsize=(10, 10))
    _scatter_volcano(ax, comparison_df, sig, alpha, delta_thresh, ylim=(-20, 350), jitter_texts=True)
    fig.tight_layout()
    fig.savefig(output_dir / "volcano_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diverging_cliffs_delta(
    comparison_df: pd.DataFrame,
    output_dir: Path,
    delta_thresh: float = DELTA_THRESH,
) -> None:
    """Save diverging Cliff's delta plot for features exceeding |delta_thresh|."""
    df = comparison_df[
        (comparison_df["effect_size"] > delta_thresh)
        | (comparison_df["effect_size"] < -delta_thresh)
    ].sort_values("effect_size")

    pos_mask = df["effect_size"] > 0
    neg_mask = ~pos_mask
    y_positions = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        df.loc[pos_mask, "effect_size"],
        y_positions[pos_mask],
        color="red",
        s=200,
        alpha=0.7,
        label="Pred preleukemia > pred ctrl",
    )
    ax.scatter(
        df.loc[neg_mask, "effect_size"],
        y_positions[neg_mask],
        color="blue",
        s=200,
        alpha=0.7,
        label="Pred ctrl > pred preleukemia",
    )

    ax.axvspan(-delta_thresh, delta_thresh, color="lightgray", alpha=0.3, zorder=0)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(df.index, fontsize=FONT_SIZE)
    ax.set_xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    ax.tick_params(axis="x", labelsize=FONT_SIZE)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "diverging_plot_cliffs_delta.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diverging_with_observed(
    comparison_df: pd.DataFrame,
    observed_path: Path,
    output_dir: Path,
    delta_thresh: float = DELTA_THRESH,
) -> None:
    """Overlay predicted vs. observed Cliff's delta values across all features."""
    df = comparison_df.sort_values("effect_size")
    df_obs = pd.read_csv(observed_path)
    df_obs = df_obs.set_index(df_obs.iloc[:, 0]).reindex(df.index)

    idx_map = {name: i for i, name in enumerate(df.index)}

    fig, ax = plt.subplots(figsize=(8, 18))

    series_specs = [
        (df, "o", 0.7, "Pred Pre-MN > Pred Control", "Pred Control > Pred Pre-MN"),
        (df_obs, "D", 0.5, "Pre-MN > Control", "Control > Pre-MN"),
    ]
    for data_frame, marker, alpha_val, pos_label, neg_label in series_specs:
        pos = data_frame[data_frame["effect_size"] > delta_thresh]
        neg = data_frame[data_frame["effect_size"] <= -delta_thresh]
        ns = data_frame[
            (data_frame["effect_size"] <= delta_thresh)
            & (data_frame["effect_size"] >= -delta_thresh)
        ]

        ax.scatter(
            pos["effect_size"],
            [idx_map[i] for i in pos.index],
            color="red",
            marker=marker,
            s=100,
            alpha=alpha_val,
            label=pos_label,
        )
        ax.scatter(
            neg["effect_size"],
            [idx_map[i] for i in neg.index],
            color="blue",
            marker=marker,
            s=100,
            alpha=alpha_val,
            label=neg_label,
        )
        ax.scatter(
            ns["effect_size"],
            [idx_map[i] for i in ns.index],
            color="gray",
            marker=marker,
            s=20,
            alpha=min(alpha_val, 0.6),
            label="Non-significant",
        )

    ax.axvspan(-delta_thresh, delta_thresh, color="lightgray", alpha=0.3, zorder=0)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Cliff's delta (effect size)", fontsize=FONT_SIZE)
    ax.tick_params(axis="x", labelsize=FONT_SIZE)

    y_positions = np.arange(len(df.index))
    ax.set_yticks(y_positions)
    ax.set_yticklabels(df.index, fontsize=12)

    # Color y-axis labels based on significance of observed vs predicted comparison
    ycolors = ["gray"] * len(df.index)
    if len(ycolors) >= 12:
        ycolors[:8] = ["k"] * 8
        ycolors[-12:] = ["k"] * 12
    for pos in (20, 22, 32):
        if pos < len(ycolors):
            ycolors[pos] = "k"

    for tick, color in zip(ax.get_yticklabels(), reversed(ycolors)):
        tick.set_color(color)

    ax.legend()
    fig.tight_layout()
    fig.savefig(
        output_dir / "diverging_plot_cliffs_delta_with_observed_final.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pred_preleukemia_ids, pred_control_ids = load_test_predictions(PREDICTIONS_PATH)
    cell_data = load_cell_data(PARQUET_DIR, pred_preleukemia_ids, pred_control_ids)

    all_comparisons = []
    for cell_type, cell_name, label_prefix, features in CELLTYPE_CONFIGS:
        comp_df = compute_and_plot_volcano(
            cell_type=cell_type,
            cell_name=cell_name,
            features=features,
            cell_stats=cell_data,
            output_dir=OUTPUT_DIR,
        )
        comp_df.index = [f"{label_prefix} {name.replace('_', ' ')}" for name in comp_df.index]
        all_comparisons.append(comp_df)

    comparison_df = pd.concat(all_comparisons)
    comparison_df.to_csv(OUTPUT_DIR / "comparison_df.csv")

    plot_combined_volcano(comparison_df, OUTPUT_DIR)
    plot_diverging_cliffs_delta(comparison_df, OUTPUT_DIR)

    if OBSERVED_COMPARISON_PATH.exists():
        plot_diverging_with_observed(comparison_df, OBSERVED_COMPARISON_PATH, OUTPUT_DIR)
    else:
        print(f"Skipping observed overlay plot: {OBSERVED_COMPARISON_PATH} not found.")


if __name__ == "__main__":
    main()
