"""Analyze XGBoost-Cox predictions on the pre-MDS test split by IPSS-R class.

This script reproduces the IPSS-R stratified evaluation for:
  1. All samples with valid IPSS-R scores.
  2. Samples restricted to subtype == 'MDS'.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# Configuration (update paths and column names to match your local setup)
# ---------------------------------------------------------------------------
PREDICTIONS_PATH = Path("predictions.csv")
DATA_PATH = Path("data.csv")
OUTPUT_DIR = Path("outputs")

IPSSR_ORDER = ["Very Low", "Low", "Intermediate", "High", "Very High"]
DEDUPLICATE_BY_PATIENT = False  # Set True to keep one sample per patient (henkilotunnus)
PATIENT_ID_COL = "henkilotunnus"
SAMPLE_ID_COL = "sample_id"
IPSSR_COL = "IPSSR"
SUBTYPE_COL = "subtype"
CORRECT_COL = "correct"  # Binary/boolean column indicating prediction correctness


def load_and_prepare_data(
    predictions_path: Path,
    data_path: Path,
    preleukemia_pts: set | None = None,
    deduplicate_by_patient: bool = DEDUPLICATE_BY_PATIENT,
) -> pd.DataFrame:
    """Load predictions and metadata, audit duplicates, and merge."""
    predictions = pd.read_csv(predictions_path)
    data = pd.read_csv(data_path)

    if preleukemia_pts is not None and PATIENT_ID_COL in predictions.columns:
        predictions = predictions[predictions[PATIENT_ID_COL].isin(preleukemia_pts)].copy()

    # Audit duplicate sample_ids before merging
    for name, df in [("predictions", predictions), ("data", data)]:
        if SAMPLE_ID_COL in df.columns:
            dup_count = df.duplicated(subset=SAMPLE_ID_COL).sum()
            if dup_count > 0:
                print(f"[WARNING] {name} contains {dup_count} duplicate '{SAMPLE_ID_COL}' rows.")
                df.drop_duplicates(subset=SAMPLE_ID_COL, inplace=True)

    # Merge predictions with clinical metadata
    merge_cols = [c for c in [SAMPLE_ID_COL, PATIENT_ID_COL] if c in predictions.columns and c in data.columns]
    if not merge_cols:
        raise ValueError(
            f"No common merge keys found between predictions and data "
            f"(checked: {SAMPLE_ID_COL}, {PATIENT_ID_COL})."
        )

    merged = predictions.merge(data, on=merge_cols[0], how="inner", suffixes=("", "_meta"))

    # Optional: keep one sample per patient to prevent longitudinal over-weighting
    if deduplicate_by_patient and PATIENT_ID_COL in merged.columns:
        before = len(merged)
        merged = merged.drop_duplicates(subset=PATIENT_ID_COL).copy()
        print(f"[INFO] Deduplicated by '{PATIENT_ID_COL}': {before} -> {len(merged)} rows.")

    # Retain rows with valid IPSS-R labels
    merged = merged.dropna(subset=[IPSSR_COL]).copy()
    return merged


def summarize_by_ipssr(df: pd.DataFrame, order: list[str] = IPSSR_ORDER) -> pd.DataFrame:
    """Compute sample count and mean accuracy per IPSS-R category."""
    summary = (
        df.groupby(IPSSR_COL, observed=False)[CORRECT_COL]
        .agg(n="count", accuracy="mean")
        .reindex(order)
        .reset_index()
    )
    summary["n"] = summary["n"].fillna(0).astype(int)
    return summary


def plot_ipssr_accuracy(
    summary: pd.DataFrame,
    title: str,
    output_path: Path,
    order: list[str] = IPSSR_ORDER,
) -> None:
    """Generate a bar plot of accuracy by IPSS-R class with sample-size annotations."""
    fig, ax = plt.subplots(figsize=(8, 5))

    # Pass hue=IPSSR_COL and legend=False to avoid Seaborn FutureWarning
    sns.barplot(
        data=summary,
        x=IPSSR_COL,
        y="accuracy",
        hue=IPSSR_COL,
        order=order,
        palette="coolwarm",
        legend=False,
        ax=ax,
    )

    # Annotate bars safely, skipping any class with 0 samples
    for i, ipssr in enumerate(order):
        subset = summary[summary[IPSSR_COL] == ipssr]
        if subset.empty or subset["n"].iloc[0] == 0:
            continue
        acc = subset["accuracy"].iloc[0]
        n = subset["n"].iloc[0]
        ax.text(
            i,
            acc + 0.02,
            f"{acc:.2f}\n(n={n})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylim(0, 1.15)
    ax.set_xlabel("IPSS-R Risk Group")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    sns.despine(ax=ax)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved plot to {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_all = load_and_prepare_data(
        predictions_path=PREDICTIONS_PATH,
        data_path=DATA_PATH,
        deduplicate_by_patient=DEDUPLICATE_BY_PATIENT,
    )

    # 1. All samples with IPSS-R scores
    summary_all = summarize_by_ipssr(df_all)
    print("\n=== Summary: All Samples with IPSS-R ===")
    print(summary_all.to_string(index=False))
    plot_ipssr_accuracy(
        summary_all,
        title="XGBoost-Cox Accuracy by IPSS-R (All Samples)",
        output_path=OUTPUT_DIR / "ipssr_accuracy_all.png",
    )

    # 2. Restricted to subtype == 'MDS'
    if SUBTYPE_COL in df_all.columns:
        df_mds = df_all[df_all[SUBTYPE_COL] == "MDS"].copy()
        summary_mds = summarize_by_ipssr(df_mds)
        print("\n=== Summary: MDS Subtype Only ===")
        print(summary_mds.to_string(index=False))
        plot_ipssr_accuracy(
            summary_mds,
            title="XGBoost-Cox Accuracy by IPSS-R (MDS Only)",
            output_path=OUTPUT_DIR / "ipssr_accuracy_mds.png",
        )
    else:
        print(f"[WARNING] Column '{SUBTYPE_COL}' not found; skipping MDS-only plot.")


if __name__ == "__main__":
    main()
