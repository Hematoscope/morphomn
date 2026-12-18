"""
Analysis and visualization of top SHAP features
stratified by TET2 and SRSF2 mutation status in pre-AML patients.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import seaborn as sns
from statannotations.Annotator import Annotator


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CLINICAL_CSV = Path("../clinical_and_image_data_clean.csv")
PARQUET_PATH = Path(
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost_cox/xgb_all_data.parquet"
).expanduser()
TOP25_SHAP_CSV = Path(
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost_cox/top_25_shap.csv"
).expanduser()
MUTATIONS_CSV = Path(
    "../../../../../processed_data/Preleukemia_mgg/preleukemia_mutations.csv"
)
OUTPUT_DIR = Path("figures")

# Mapping from raw variable names to publication-ready display labels
FEATURE_LABELS = {
    "age": "Age (years)",
    "plt": "Platelet (E9/L)",
    "rdw": "RDW (%)",
    "frac_segmented_neutrophil": "Segm. neutrophil (%, image)",
    "mch": "MCH (pg)",
    "mcv": "MCV (fL)",
    "X15_SEGMENTED_NEUTROPHIL_p95": "X15_SEGMENTED_NEUTROPHIL_p95",
    "wbc": "WBC (E9/L)",
    "ne": "Neutrophil (%)",
    "hct": "HCT (E12/L)",
    "hb": "HB (g/L)",
    "mo": "Monocyte (%)",
    "frac_monocyte": "Monocyte (%, image)",
    "X71_SEGMENTED_NEUTROPHIL_p95": "X71_SEGMENTED_NEUTROPHIL_p95",
    "X347_SEGMENTED_NEUTROPHIL_p95": "X347_SEGMENTED_NEUTROPHIL_p95",
    "mchc": "MCHC (g/L)",
    "X326_LYMPHOCYTE_mean": "X326_LYMPHOCYTE_mean",
    "frac_giant_platelet": "Giant platelet (%, image)",
    "X87_MONOCYTE_p95": "X87_MONOCYTE_p95",
    "myelo": "Myelocyte (%)",
    "X78_LYMPHOCYTE_mean": "X78_LYMPHOCYTE_mean",
    "X42_LYMPHOCYTE_mean": "X42_LYMPHOCYTE_mean",
    "eo": "Eosinophil (%)",
    "X139_EOSINOPHIL_p95": "X139_EOSINOPHIL_p95",
    "X295_SEGMENTED_NEUTROPHIL_mean": "X295_SEGMENTED_NEUTROPHIL_mean",
}

PALETTE = {"NEG": "#4C72B0", "POS": "#DD8452"}
ORDER = ["NEG", "POS"]


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def set_publication_style() -> None:
    """Configure Matplotlib and Seaborn for publication-quality figures."""
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


# ---------------------------------------------------------------------------
# Data Loading & Preparation
# ---------------------------------------------------------------------------
def load_preleukemia_data() -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Load clinical data, XGBoost feature table, top 25 SHAP features, and mutations."""
    cell_stats = pd.read_csv(CLINICAL_CSV, low_memory=False)
    preleu_pts = cell_stats.loc[
        cell_stats["group"] == "preleukemia", "sample_id"
    ].tolist()

    data = pq.read_table(PARQUET_PATH).to_pandas()
    if "disease" in data.columns:
        data = data.drop(columns=["disease"])

    data["sample_id"] = data["album_id"].astype(str) + "_" + data["year"].astype(str)
    data = data[data["sample_id"].isin(preleu_pts)].copy()

    # Merge disease labels
    disease_map = cell_stats[["sample_id", "disease"]].drop_duplicates("sample_id")
    data = data.merge(disease_map, on="sample_id", how="left")

    # Load top 25 SHAP features
    top25_vars = pd.read_csv(TOP25_SHAP_CSV)["variable"].tolist()

    # Load and deduplicate mutations
    mutations = pd.read_csv(MUTATIONS_CSV)
    mutations["sample_id"] = (
        mutations["album_id"].astype(str) + "_" + mutations["year"].astype(str)
    )
    mutations = mutations.drop_duplicates(subset="henkilotunnus", keep="last")

    return data, top25_vars, mutations


def prepare_cohort_df(
    data: pd.DataFrame,
    top25_vars: list[str],
    mutations: pd.DataFrame,
    disease: str = "AML",
    genes: tuple[str, ...] = ("TET2", "SRSF2"),
) -> tuple[pd.DataFrame, list[str]]:
    """Filter cohort by disease, rename features, and annotate mutation status."""
    cohort_pts = data.loc[data["disease"] == disease, "sample_id"].tolist()

    df = data.loc[data["sample_id"].isin(cohort_pts), top25_vars + ["sample_id"]].copy()
    rename_map = {col: FEATURE_LABELS.get(col, col) for col in top25_vars}
    df = df.rename(columns=rename_map)
    display_cols = [rename_map[col] for col in top25_vars]

    cohort_mut = mutations[mutations["sample_id"].isin(cohort_pts)]
    for gene in genes:
        pos_ids = cohort_mut.loc[cohort_mut[gene] == "POS", "sample_id"].tolist()
        df[gene] = df["sample_id"].isin(pos_ids).map({True: "POS", False: "NEG"})

    return df.reset_index(drop=True), display_cols


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_mutation_boxplots(
    df: pd.DataFrame,
    features: list[str],
    gene: str,
    cohort_label: str = "Pre-AML",
    ncols: int = 5,
    output_prefix: Path | None = None,
) -> plt.Figure:
    """Create a multi-panel grid of boxplots with jittered points and Mann-Whitney U tests."""
    n_features = len(features)
    nrows = int(np.ceil(n_features / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(ncols * 3.1, nrows * 3.0),
        constrained_layout=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    # Format x-tick labels with sample sizes
    counts = df[gene].value_counts()
    xtick_labels = [f"{grp}\n(n={counts.get(grp, 0)})" for grp in ORDER]

    for ax, feat in zip(axes_flat, features):
        plot_df = df[[gene, feat]].dropna()

        if plot_df.empty or plot_df[gene].nunique() < 2:
            ax.set_title(feat, fontsize=9)
            ax.text(
                0.5, 0.5, "Insufficient data",
                ha="center", va="center", transform=ax.transAxes, fontsize=8, color="gray"
            )
            sns.despine(ax=ax)
            continue

        sns.boxplot(
            data=plot_df,
            x=gene,
            y=feat,
            order=ORDER,
            palette=PALETTE,
            width=0.55,
            fliersize=0,
            linewidth=0.9,
            ax=ax,
        )
        sns.stripplot(
            data=plot_df,
            x=gene,
            y=feat,
            order=ORDER,
            color="#222222",
            size=2.8,
            alpha=0.55,
            jitter=True,
            ax=ax,
        )

        # Statistical annotation (Mann-Whitney U test)
        annotator = Annotator(
            ax,
            pairs=[("NEG", "POS")],
            data=plot_df,
            x=gene,
            y=feat,
            order=ORDER,
        )
        annotator.configure(
            test="Mann-Whitney",
            text_format="star",
            loc="inside",
            verbose=False,
            fontsize=8.5,
        )
        annotator.apply_and_annotate()

        ax.set_title(feat, pad=6)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(xtick_labels)
        sns.despine(ax=ax)

    # Hide unused subplot panels
    for ax in axes_flat[n_features:]:
        ax.set_visible(False)

    fig.suptitle(
        f"{cohort_label}: Top 25 SHAP Features by {gene} Mutation Status",
        fontsize=13,
        fontweight="bold",
    )

    if output_prefix is not None:
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
        fig.savefig(f"{output_prefix}.png", bbox_inches="tight", dpi=300)
        print(f"Saved {output_prefix}.pdf and {output_prefix}.png")

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    set_publication_style()

    data, top25_vars, mutations = load_preleukemia_data()
    pre_aml_df, feature_cols = prepare_cohort_df(
        data, top25_vars, mutations, disease="AML", genes=("TET2", "SRSF2")
    )

    print("Pre-AML cohort mutation counts:")
    for gene in ("TET2", "SRSF2"):
        print(pre_aml_df[gene].value_counts().to_string(), "\n")

    for gene in ("TET2", "SRSF2"):
        plot_mutation_boxplots(
            pre_aml_df,
            features=feature_cols,
            gene=gene,
            cohort_label="Pre-AML",
            ncols=5,
            output_prefix=OUTPUT_DIR / f"pre_aml_{gene.lower()}_boxplots",
        )

    plt.show()


if __name__ == "__main__":
    main()
