"""
Hierarchical clustering heatmap script for Pre-AML and Pre-MDS
cohorts using the top SHAP features from an XGBoost-Cox survival model.

Generates clustered heatmaps with median imputation,
z-score standardization, and Ward linkage over Euclidean distances.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CLINICAL_DATA_PATH = Path("../clinical_and_image_data_clean.csv")
RESULTS_DIR = Path(
    "~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/"
    "model_training/results/xgboost_cox"
).expanduser()

MODELLING_DATA_PATH = RESULTS_DIR / "xgb_cox_celltype_all_data.parquet"
PREDICTIONS_PATH = RESULTS_DIR / "xgb_cox_celltype_predictions.csv"
TOP_FEATURES_PATH = RESULTS_DIR / "top_25_shap.csv"
OUTPUT_DIR = Path("./figures")

TIME_THRESHOLD_DAYS = 365
TOP_N_FEATURES = 12
HEATMAP_VMIN = -3.0
HEATMAP_VMAX = 3.0
FIGURE_DPI = 600

# Publication-ready display names matching the order in `top_25_shap.csv`
FEATURE_DISPLAY_NAMES = {
    "age": "Age (years)",
    "plt": "Platelet (E9/L)",
    "rdw": "RDW (%)",
    "frac_segmented_neutrophil": "Segm. neutrophil (%, image)",
    "mch": "MCH (pg)",
    "mcv": "MCV (fL)",
    "wbc": "WBC (E9/L)",
    "ne": "Neutrophil (%)",
    "hct": "HCT (E12/L)",
    "hb": "HB (g/L)",
    "mo": "Monocyte (%)",
    "frac_monocyte": "Monocyte (%, image)",
    "band": "Band neutrophils (%)",
    "mchc": "MCHC",
    "frac_giant_platelet": "Giant platelet (%, image)",
    "frac_band_neutrophil": "Band neutrophils (%, image)",
}


def set_publication_style() -> None:
    """Configure matplotlib/seaborn defaults for publication-quality figures."""
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 7,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "pdf.fonttype": 42,  # Editable text in Illustrator/Inkscape
            "ps.fonttype": 42,
        }
    )


def load_and_prepare_data(
    clinical_path: Path,
    modelling_path: Path,
    predictions_path: Path,
    top_features_path: Path,
    time_threshold: int = TIME_THRESHOLD_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], List[str]]:
    """
    Load clinical, modelling, prediction, and SHAP feature tables, then filter
    to preleukemia samples within the specified time-to-event threshold.

    Returns
    -------
    df_features : pd.DataFrame
        Feature matrix containing top SHAP features (renamed for display) and `sample_id`.
    predictions : pd.DataFrame
        Model predictions filtered to the preleukemia cohort.
    aml_ids : list of str
        Sample IDs progressing to AML.
    mds_ids : list of str
        Sample IDs progressing to MDS.
    top_features : list of str
        Ordered list of display feature names.
    """
    # 1. Clinical metadata & preleukemia cohort selection
    cell_stats = pd.read_csv(clinical_path, low_memory=False)
    preleu = cell_stats.loc[cell_stats["group"] == "preleukemia"].copy()
    preleukemia_ids = (
        preleu.loc[preleu["time_to_event"] <= time_threshold, "sample_id"]
        .dropna()
        .unique()
        .tolist()
    )
    print(
        f"Selected {len(preleukemia_ids)} preleukemia samples "
        f"(<= {time_threshold} days) out of {len(preleu)} total preleukemia rows."
    )

    # 2. Modelling feature matrix
    data = pq.read_table(modelling_path).to_pandas()
    data["sample_id"] = data["album_id"].astype(str) + "_" + data["year"].astype(str)
    data = data.loc[data["sample_id"].isin(preleukemia_ids)].copy()

    # Merge disease subtype (AML / MDS)
    disease_map = cell_stats[["sample_id", "disease"]].drop_duplicates("sample_id")
    data = data.merge(disease_map, on="sample_id", how="left")

    print("Disease distribution in filtered cohort:")
    print(data["disease"].value_counts(dropna=False).to_string())

    aml_ids = data.loc[data["disease"] == "AML", "sample_id"].tolist()
    mds_ids = data.loc[data["disease"] == "MDS", "sample_id"].tolist()

    # 3. Predictions
    predictions = pd.read_csv(predictions_path)
    predictions["sample_id"] = (
        predictions["album_id"].astype(str) + "_" + predictions["year"].astype(str)
    )
    predictions = predictions.loc[predictions["sample_id"].isin(preleukemia_ids)].copy()

    # 4. Top SHAP features
    top25_raw = pd.read_csv(top_features_path)["variable"].tolist()
    df_features = data[top25_raw + ["sample_id"]].reset_index(drop=True)

    rename_map = {
        col: FEATURE_DISPLAY_NAMES.get(col, col) for col in top25_raw
    }
    df_features = df_features.rename(columns=rename_map)
    top_features_display = [rename_map[col] for col in top25_raw]

    return df_features, predictions, aml_ids, mds_ids, top_features_display


def check_duplicates(df: pd.DataFrame, label: str) -> None:
    """Warn if duplicate `sample_id` entries exist in a subset."""
    dups = df.loc[df.duplicated("sample_id", keep=False), "sample_id"].unique()
    if len(dups) > 0:
        print(f"Warning: {len(dups)} duplicate sample_id(s) found in {label}: {dups}")


def preprocess_for_heatmap(df_subset: pd.DataFrame) -> pd.DataFrame:
    """
    Index by `sample_id`, apply median imputation, and z-score standardize
    each feature across samples in the subset.
    """
    indexed = df_subset.set_index("sample_id")
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(indexed)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)

    return pd.DataFrame(scaled, index=indexed.index, columns=indexed.columns)


def plot_cohort_clustermap(
    df_subset: pd.DataFrame,
    cohort_label: str,
    output_dir: Path,
    top_n: int = TOP_N_FEATURES,
    vmin: float = HEATMAP_VMIN,
    vmax: float = HEATMAP_VMAX,
    dpi: int = FIGURE_DPI,
    show_yticklabels: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
) -> List[str]:
    """
    Generate and save a publication-ready hierarchically clustered heatmap
    (Ward linkage, Euclidean distance) for the top `top_n` features.

    Returns the sample IDs in their clustered row order.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    x_df = preprocess_for_heatmap(df_subset)
    plot_data = x_df.iloc[:, :top_n]

    if figsize is None:
        # Scale figure height gracefully with sample count
        fig_height = max(6.0, min(22.0, 0.28 * len(plot_data) + 2.5))
        figsize = (8.5, fig_height)

    cg = sns.clustermap(
        plot_data,
        method="ward",
        metric="euclidean",
        cmap="vlag",
        center=0,
        vmin=vmin,
        vmax=vmax,
        figsize=figsize,
        xticklabels=True,
        yticklabels=show_yticklabels,
        linewidths=0.15,
        linecolor="#f0f0f0",
        dendrogram_ratio=(0.15, 0.12),
        cbar_kws={"label": "Z-score"},
        cbar_pos=(0.02, 0.82, 0.025, 0.14),
    )

    # Clean axis formatting
    cg.ax_heatmap.set_xlabel("")
    cg.ax_heatmap.set_ylabel("Sample ID" if show_yticklabels else "")
    plt.setp(cg.ax_heatmap.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(cg.ax_heatmap.get_yticklabels(), rotation=0)

    cg.fig.suptitle(
        f"{cohort_label}: Top {top_n} SHAP Features (n = {len(plot_data)})",
        y=0.995,
    )

    # Save both raster (PNG) and vector (PDF) formats
    safe_name = cohort_label.lower().replace(" ", "_").replace("-", "_")
    png_path = output_dir / f"{safe_name}_top{top_n}_features.png"
    pdf_path = output_dir / f"{safe_name}_top{top_n}_features.pdf"

    cg.savefig(png_path, dpi=dpi, bbox_inches="tight")
    cg.savefig(pdf_path, bbox_inches="tight")
    plt.close(cg.fig)

    print(f"Saved: {png_path} and {pdf_path}")

    row_order = cg.dendrogram_row.reordered_ind
    return plot_data.index[row_order].tolist()


def main() -> None:
    set_publication_style()

    df_features, predictions, aml_ids, mds_ids, _ = load_and_prepare_data(
        clinical_path=CLINICAL_DATA_PATH,
        modelling_path=MODELLING_DATA_PATH,
        predictions_path=PREDICTIONS_PATH,
        top_features_path=TOP_FEATURES_PATH,
        time_threshold=TIME_THRESHOLD_DAYS,
    )

    pre_aml_data = df_features.loc[df_features["sample_id"].isin(aml_ids)].copy()
    pre_mds_data = df_features.loc[df_features["sample_id"].isin(mds_ids)].copy()

    check_duplicates(pre_aml_data, "Pre-AML")
    check_duplicates(pre_mds_data, "Pre-MDS")

    # Merge predictions for downstream analysis if needed
    aml_with_preds = pre_aml_data.merge(
        predictions[["sample_id", "true_label", "pred_all", "split"]],
        on="sample_id",
        how="left",
    )
    print(f"Pre-AML samples with predictions merged: {len(aml_with_preds)}")

    # Generate publication-ready heatmaps
    aml_order = plot_cohort_clustermap(
        df_subset=pre_aml_data,
        cohort_label="Pre-AML",
        output_dir=OUTPUT_DIR,
        top_n=TOP_N_FEATURES,
        show_yticklabels=True,
    )
    mds_order = plot_cohort_clustermap(
        df_subset=pre_mds_data,
        cohort_label="Pre-MDS",
        output_dir=OUTPUT_DIR,
        top_n=TOP_N_FEATURES,
        show_yticklabels=False,
    )

    # Optionally persist ordered sample IDs for reproducibility
    pd.Series(aml_order, name="sample_id").to_csv(
        OUTPUT_DIR / "pre_aml_clustered_order.csv", index=False
    )
    pd.Series(mds_order, name="sample_id").to_csv(
        OUTPUT_DIR / "pre_mds_clustered_order.csv", index=False
    )


if __name__ == "__main__":
    main()
